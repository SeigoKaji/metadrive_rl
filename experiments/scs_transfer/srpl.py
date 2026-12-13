"""Steps-to-cost (S2C) observations for the static-participant PPO experiment.

Mani et al., https://arxiv.org/html/2502.20341v1, §3.3 and Appendix A.3.
This experiment retains every completed episode in a run. The paper uses
a bounded FIFO. PPO never receives labels, gradients or a modified reward.
"""

from __future__ import annotations

from pathlib import Path

from gymnasium import spaces
import numpy as np
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper
import torch
from torch import nn
from torch.nn import functional as F

from .safety_cost import COST_COMPONENTS, safety_cost


HORIZON = 40
BIN_WIDTH = 4
N_BINS = HORIZON // BIN_WIDTH
LR = 1e-5
BATCH_SIZE = 512
UPDATE_INTERVAL = 100


def describe() -> dict:
    return {
        "horizon_steps": HORIZON, "bin_width_steps": BIN_WIDTH, "n_bins": N_BINS,
        "last_bin": "37 or more steps, or no later violation in this episode",
        "cost_flags": list(COST_COMPONENTS), "hidden_layers": [64, 64], "activation": "Tanh",
        "optimizer": "Adam", "learning_rate": LR, "loss": "cross_entropy", "device": "cpu",
        "replay": "all completed episodes, uniform sampling with replacement",
        "batch_size": BATCH_SIZE, "update_interval_transitions": UPDATE_INTERVAL,
        "warmup": "skip scheduled updates until replay contains a full batch",
        "initial_policy": "copy base policy and zero the new input columns",
    }


def episode_labels(violations: list[bool]) -> list[int]:
    """Class for each pre-action state, counting the violating action itself."""
    distance = HORIZON
    labels = [0] * len(violations)
    for i in reversed(range(len(labels))):
        distance = 1 if violations[i] else min(distance + 1, HORIZON)
        labels[i] = (distance - 1) // BIN_WIDTH
    return labels


class S2CPredictor:
    """One online CPU classifier and replay per run, shared by all workers."""

    def __init__(self, obs_dim: int = 310, seed: int = 0):
        self.obs_dim, self.seed = obs_dim, seed
        # Do not advance the NumPy or Torch generators used for PPO sampling.
        self._rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed + 1)
            self.model = nn.Sequential(
                nn.Linear(obs_dim, 64), nn.Tanh(),
                nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, N_BINS),
            )
        self._optimizer = torch.optim.Adam(self.model.parameters(), lr=LR)
        self._states: list[np.ndarray] = []
        self._labels: list[int] = []
        self._counts = np.zeros(N_BINS, dtype=np.int64)
        self.transitions = self.episodes = self.unsafe_steps = 0
        self.updates = self.skipped_updates = self.discarded_steps = 0
        self.last_loss = None
        self._saved_stats = None

    @torch.no_grad()
    def augment(self, obs: np.ndarray) -> np.ndarray:
        """Append a probability vector to one raw state or a batch of states."""
        x = np.asarray(obs, dtype=np.float32)
        if x.ndim not in (1, 2) or x.shape[-1] != self.obs_dim:
            raise ValueError(f"expected flat observations of size {self.obs_dim}, got {x.shape}")
        probabilities = self.model(torch.from_numpy(x)).softmax(dim=-1)
        return np.concatenate((x, probabilities.numpy()), axis=-1)

    def _finish_episode(self, states: list[np.ndarray], violations: list[bool]) -> None:
        labels = episode_labels(violations)
        self._states.extend(states)
        self._labels.extend(labels)
        self._counts += np.bincount(labels, minlength=N_BINS)
        self.episodes += 1

    def _advance(self, n: int) -> None:
        """Count individual transitions, carrying the remainder across vec steps."""
        previous = self.transitions
        self.transitions += n
        for _ in range(previous // UPDATE_INTERVAL, self.transitions // UPDATE_INTERVAL):
            if len(self._states) < BATCH_SIZE:
                self.skipped_updates += 1
                continue
            indices = self._rng.integers(len(self._states), size=BATCH_SIZE)
            batch = torch.from_numpy(np.stack([self._states[i] for i in indices]))
            targets = torch.tensor([self._labels[i] for i in indices], dtype=torch.long)
            loss = F.cross_entropy(self.model(batch), targets)
            self._optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self._optimizer.step()
            self.last_loss = loss.item()
            self.updates += 1

    def stats(self) -> dict:
        if self._saved_stats is not None:
            return dict(self._saved_stats)
        return {
            "seed": self.seed, "obs_dim": self.obs_dim, "transitions": self.transitions,
            "completed_episodes": self.episodes, "unsafe_steps": self.unsafe_steps,
            "replay_size": len(self._states), "label_counts": self._counts.tolist(),
            "discarded_by_reset": self.discarded_steps,
            "unfinished_steps": self.transitions - len(self._states) - self.discarded_steps,
            "updates": self.updates, "skipped_updates": self.skipped_updates,
            "remainder_transitions": self.transitions % UPDATE_INTERVAL, "last_loss": self.last_loss,
        }

    def save(self, path: Path | str) -> None:
        """Inference checkpoint only. Replay and optimizer state stay in memory."""
        torch.save({"model": self.model.state_dict(), "stats": self.stats()}, path)

    @classmethod
    def load(cls, path: Path | str) -> S2CPredictor:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        stats = checkpoint["stats"]
        predictor = cls(obs_dim=stats["obs_dim"], seed=stats["seed"])
        predictor.model.load_state_dict(checkpoint["model"])
        predictor.model.eval().requires_grad_(False)
        predictor._saved_stats = stats
        return predictor


class SRPLVecEnv(VecEnvWrapper):
    """Keep separate episode prefixes despite SB3's per-worker automatic resets."""

    def __init__(self, venv: VecEnv, seed: int = 0):
        space = venv.observation_space
        if not isinstance(space, spaces.Box) or len(space.shape) != 1 or space.dtype != np.float32:
            raise ValueError("SRPL requires a flat float32 Box")
        super().__init__(venv, observation_space=spaces.Box(
            low=np.concatenate((space.low, np.zeros(N_BINS, np.float32))),
            high=np.concatenate((space.high, np.ones(N_BINS, np.float32))),
            dtype=np.float32,
        ))
        self.predictor = S2CPredictor(space.shape[0], seed)
        self._states = [[] for _ in range(self.num_envs)]
        self._violations = [[] for _ in range(self.num_envs)]

    def reset(self) -> np.ndarray:
        # A manual reset discards incomplete trajectories, never labels them safe.
        for states, violations in zip(self._states, self._violations, strict=True):
            self.predictor.discarded_steps += len(states)
            states.clear()
            violations.clear()
        self._previous = self.venv.reset().copy()
        self.reset_infos = self.venv.reset_infos
        return self.predictor.augment(self._previous)

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.reset_infos = self.venv.reset_infos
        for i, info in enumerate(infos):
            cost, _ = safety_cost(info)
            self.predictor.unsafe_steps += int(cost)
            self._states[i].append(self._previous[i])
            self._violations[i].append(bool(cost))
            if dones[i]:
                # Bootstrap timeouts with the terminal state, using the model
                # before it can train on labels from this completed trajectory.
                if "terminal_observation" in info:
                    info["terminal_observation"] = self.predictor.augment(info["terminal_observation"])
                self.predictor._finish_episode(self._states[i], self._violations[i])
                self._states[i].clear()
                self._violations[i].clear()
        self.predictor._advance(self.num_envs)
        # On done, obs[i] already belongs to the next episode.
        self._previous = obs.copy()
        return self.predictor.augment(obs), rewards, dones, infos


def initialize_augmented_policy(base_policy: nn.Module, augmented_policy: nn.Module) -> None:
    """Match a fresh SB3 MlpPolicy, initially ignoring the extra features."""
    source = base_policy.state_dict()
    for branch in ("policy_net", "value_net"):
        key = f"mlp_extractor.{branch}.0.weight"
        source[key] = F.pad(source[key], (0, N_BINS))
    augmented_policy.load_state_dict(source, strict=True)
