"""Safety-first Lexicographic PPO for a single static MetaDrive scene.

Mayoral-Macau et al., Safety embedding (2025), sections 2.1 and 4, step 1.
Skalse et al., https://www.ijcai.org/proceedings/2022/0476.pdf, section 3.2.
We minimize losses (negative surrogates), so a *larger* safety loss increases
the multiplier. Each objective uses PPO clipping in place of the KL penalty.
"""

from __future__ import annotations

from collections import deque
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.utils import clip_grad_norm_, parameters_to_vector


GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP = 0.2
PASSES = 10
BATCH_SIZE = 125
ACTOR_LR = 3e-4
CRITIC_LR = 1e-3
MAX_GRAD_NORM = 0.5
BETA_SAFETY = 2.0
BETA_TASK = 1.0
DUAL_LR = 2.5
LOSS_WINDOW = 50
INITIAL_TAU = 0.005


def describe() -> dict:
    return {
        "algorithm": "Lexicographic PPO", "stage": "Safety Embedding reference policy",
        "objectives": ["safety", "task"], "beta": [BETA_SAFETY, BETA_TASK],
        "coefficients": ["beta_safety + lambda_safety * beta_task", "beta_task"],
        "dual_lr": DUAL_LR, "initial_lambda_safety": 0.0,
        "dual_update": "project to >=0 after each minibatch using safety loss - past mean - tau",
        "loss_window_minibatches": LOSS_WINDOW, "initial_tau": INITIAL_TAU,
        "tau_schedule": "linear to zero by total_timesteps, measured at rollout end",
        "gamma": GAMMA, "gae_lambda": GAE_LAMBDA, "clip_ratio": CLIP,
        "advantage": "standardized per objective over the rollout, RMS scaling for one sample",
        "actor_loss": "weighted sum of separately clipped negative PPO surrogates",
        "actor": "diagonal Gaussian, learned log_std initially zero, clamp controls only",
        "critics": "two independent networks, MSE against unnormalized GAE targets",
        "networks": "64x64 tanh, orthogonal, linear outputs (actor gain 0.01, critics 1)",
        "observation": "running sample mean/std (floor 0.01), clip +/-5, frozen at evaluation",
        "optimizer": "Adam", "actor_lr": ACTOR_LR, "critic_lr": CRITIC_LR,
        "max_grad_norm_per_network": MAX_GRAD_NORM, "entropy_coef": 0.0,
        "batch_size": BATCH_SIZE, "passes": PASSES, "device": "cpu", "num_envs": 1,
    }


def _mlp(dim, outputs, gain):
    layers = []
    for width in (64, 64, outputs):
        layer = nn.Linear(dim, width)
        nn.init.orthogonal_(layer.weight, gain if width == outputs else math.sqrt(2))
        nn.init.zeros_(layer.bias)
        layers.extend((layer, nn.Tanh()))
        dim = width
    return nn.Sequential(*layers[:-1])


class _Actor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mean = _mlp(dim, 2, 0.01)
        self.log_std = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        return Normal(self.mean(x), self.log_std.exp())


def _digest(model):
    return sha256(parameters_to_vector(model.parameters()).detach().numpy().tobytes()).hexdigest()


def _gae(rewards, values, bootstrap, dones):
    """Arrays are (time, safety/task). End both traces at every episode boundary."""
    following = np.roll(values, -1, axis=0)
    following[-1] = bootstrap[-1]
    following[dones] = bootstrap[dones]  # Zero on termination, V(final obs) on timeout.
    delta = rewards + GAMMA * following - values
    advantages = np.empty_like(delta)
    carry = np.zeros(2, np.float64)
    for t in reversed(range(len(delta))):
        carry = delta[t] if dones[t] else delta[t] + GAMMA * GAE_LAMBDA * carry
        advantages[t] = carry
    targets = values + advantages
    if len(advantages) > 1:
        advantages -= advantages.mean(axis=0)
        advantages /= advantages.std(axis=0) + 1e-8
    else:
        # A one-step remainder has no sample variance. Keep the sign and avoid
        # sending an unscaled terminal penalty to the rolling dual update.
        advantages /= np.abs(advantages) + 1e-8
    return advantages, targets


def _losses(ratio, advantages):
    """Clip each surrogate before weighting, even if their signs disagree."""
    ratio = ratio[:, None]
    return -torch.minimum(ratio * advantages, ratio.clamp(1 - CLIP, 1 + CLIP) * advantages).mean(0)


class LPPO:
    """Fresh CPU learner. Each training call collects at most one rollout."""

    def __init__(self, seed, obs_dim, rollout_steps=2000, total_timesteps=600_000):
        if min(obs_dim, rollout_steps, total_timesteps) < 1:
            raise ValueError("Observation size, rollout length and step budget must be positive")
        self.seed, self.obs_dim = seed, obs_dim
        self.rollout_steps, self.total_timesteps = rollout_steps, total_timesteps
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.actor = _Actor(obs_dim)
            self.critics = nn.ModuleList(_mlp(obs_dim, 1, 1.0) for _ in range(2))
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=ACTOR_LR)
        self.critic_optimizers = [torch.optim.Adam(c.parameters(), lr=CRITIC_LR) for c in self.critics]
        self._rng = torch.Generator().manual_seed(seed)
        self._mean = np.zeros(obs_dim, np.float64)
        self._m2 = np.zeros(obs_dim, np.float64)
        self._history = deque(maxlen=LOSS_WINDOW)
        self.lambda_safety = 0.0
        self.num_timesteps = self.epochs_completed = self.actor_updates = self.critic_updates = 0
        self.completed_episodes = 0
        self.reset_rollout()

    def _config(self):
        return {
            "seed": self.seed, "obs_dim": self.obs_dim, "rollout_steps": self.rollout_steps,
            "total_timesteps": self.total_timesteps,
        }

    def describe(self) -> dict:
        return {**describe(), **self._config()}

    @property
    def c_safety(self):
        return BETA_SAFETY + self.lambda_safety * BETA_TASK

    @property
    def tau(self):
        return INITIAL_TAU * max(0.0, 1 - self.num_timesteps / self.total_timesteps)

    def _update_dual(self, safety_loss):
        # Only *past* safety losses define the constraint. The task has no multiplier.
        if self._history:
            reference = sum(self._history) / len(self._history)
            self.lambda_safety = max(0.0, self.lambda_safety + DUAL_LR * (safety_loss - reference - self.tau))
        self._history.append(safety_loss)

    def _features(self, raw, *, update=False):
        x = np.asarray(raw, dtype=np.float32)
        if x.ndim not in (1, 2) or x.shape[-1] != self.obs_dim:
            raise ValueError(f"Expected observations of size {self.obs_dim}, got {x.shape}")
        if update:
            # Exactly one statistics update per training action.
            delta = x - self._mean
            self._mean += delta / (self.num_timesteps + 1)
            self._m2 += delta * (x - self._mean)
        n = self.num_timesteps + int(update)
        if n:
            std = np.maximum(np.sqrt(self._m2 / max(1, n - 1)), 0.01)
            x = np.clip((x - self._mean) / std, -5, 5).astype(np.float32)
        return torch.from_numpy(x)

    @torch.no_grad()
    def predict(self, observation, deterministic=True):
        action = self.actor.mean(self._features(observation))
        if not deterministic:
            action += torch.randn(action.shape, generator=self._rng) * self.actor.log_std.exp()
        return action.clamp(-1, 1).numpy(), None

    def reset_rollout(self):
        """Discard the cached observation if an external evaluation reuses this env."""
        self._env = self._obs = None

    def _values(self, observations):
        return torch.cat([critic(observations) for critic in self.critics], dim=-1).numpy()

    @torch.no_grad()
    def _rollout(self, env, steps):
        if env is not self._env:
            self._env, self._obs = env, None
        obs = torch.empty(steps, self.obs_dim)
        means = torch.empty(steps, 2)
        actions = torch.randn(steps, 2, generator=self._rng) * self.actor.log_std.exp()
        rewards = np.empty((steps, 2), np.float32)
        dones = np.empty(steps, bool)
        bootstrap = np.zeros_like(rewards)
        for t in range(steps):
            if self._obs is None:
                self._obs, _ = env.reset()
            obs[t] = self._features(self._obs, update=True)
            means[t] = self.actor.mean(obs[t])
            actions[t] += means[t]
            # Preserve the original Gaussian draw for the PPO probability ratio.
            self._obs, _, terminated, truncated, info = env.step(actions[t].clamp(-1, 1).numpy())
            self.num_timesteps += 1
            rewards[t] = info["safety_reward"], info["task_reward"]
            dones[t] = terminated or truncated
            if not terminated and (truncated or t == steps - 1):
                bootstrap[t] = self._values(self._features(self._obs))
            if dones[t]:
                self._obs = None
                self.completed_episodes += 1
        logp = Normal(means, self.actor.log_std.exp()).log_prob(actions).sum(-1)
        advantages, targets = _gae(rewards, self._values(obs), bootstrap, dones)
        metrics = {
            "epoch_steps": steps, "epoch_episodes": int(dones.sum()),
            "epoch_safety_reward_sum": float(rewards[:, 0].sum(dtype=np.float64)),
            "epoch_task_reward_sum": float(rewards[:, 1].sum(dtype=np.float64)),
        }
        return obs, actions, logp, torch.from_numpy(advantages), torch.from_numpy(targets), metrics

    def train_epoch(self, env, steps=None) -> dict:
        remaining = self.total_timesteps - self.num_timesteps
        if steps is None:
            steps = min(self.rollout_steps, remaining)
        if not 0 < steps <= min(self.rollout_steps, remaining):
            raise ValueError("Requested steps exceed the rollout or remaining budget, or are zero")
        obs, actions, logp, advantages, targets, metrics = self._rollout(env, steps)
        sums = np.zeros(8, np.float64)
        for _ in range(PASSES):
            for idx in torch.randperm(steps, generator=self._rng).split(BATCH_SIZE):
                x = obs[idx]
                log_ratio = self.actor(x).log_prob(actions[idx]).sum(-1) - logp[idx]
                ratio = log_ratio.exp()
                safety, task = _losses(ratio, advantages[idx])
                weight = self.c_safety
                actor_loss = weight * safety + BETA_TASK * task
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                clip_grad_norm_(self.actor.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
                self.actor_optimizer.step()
                self.actor_updates += 1
                self._update_dual(safety.item())

                critic_losses = []
                for i, (critic, optimizer) in enumerate(zip(self.critics, self.critic_optimizers, strict=True)):
                    loss = nn.functional.mse_loss(critic(x).squeeze(-1), targets[idx, i])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    clip_grad_norm_(critic.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
                    optimizer.step()
                    critic_losses.append(loss.item())
                self.critic_updates += 1
                with torch.no_grad():
                    sums += len(idx) * np.array([
                        safety.item(), task.item(), actor_loss.item(), weight, *critic_losses,
                        ((ratio - 1) - log_ratio).mean().item(), ((ratio - 1).abs() > CLIP).float().mean().item(),
                    ])
        self.epochs_completed += 1
        names = ("safety_loss", "task_loss", "actor_loss", "mean_c_safety", "safety_critic_loss",
                 "task_critic_loss", "approx_kl", "clip_fraction")
        metrics.update(zip(names, (sums / (steps * PASSES)).tolist(), strict=True))
        return {**self.stats(), **metrics}

    def stats(self) -> dict:
        return {
            **self._config(), "num_timesteps": self.num_timesteps, "epochs_completed": self.epochs_completed,
            "completed_episodes": self.completed_episodes, "normalizer_count": self.num_timesteps,
            "actor_updates": self.actor_updates, "critic_updates": self.critic_updates,
            "actor_optimizer_state_entries": len(self.actor_optimizer.state),
            "critic_optimizer_state_entries": [len(opt.state) for opt in self.critic_optimizers],
            "actor_sha256": _digest(self.actor), "critic_sha256": [_digest(c) for c in self.critics],
            "actor_std": self.actor.log_std.detach().exp().tolist(),
            "lambda_safety": self.lambda_safety, "c_safety": self.c_safety, "c_task": BETA_TASK,
            "loss_history_size": len(self._history), "tau": self.tau,
        }

    def save(self, path: Path | str):
        """Save learner state. A reloaded learner always starts a new episode."""
        torch.save({
            "config": self._config(), "stats": self.stats(), "actor": self.actor.state_dict(),
            "critics": self.critics.state_dict(), "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizers": [opt.state_dict() for opt in self.critic_optimizers],
            "mean": torch.from_numpy(self._mean), "m2": torch.from_numpy(self._m2),
            "history": list(self._history), "rng": self._rng.get_state(),
        }, path)

    @classmethod
    def load(cls, path: Path | str) -> LPPO:
        data = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**data["config"])
        model.actor.load_state_dict(data["actor"])
        model.critics.load_state_dict(data["critics"])
        model.actor_optimizer.load_state_dict(data["actor_optimizer"])
        for optimizer, state in zip(model.critic_optimizers, data["critic_optimizers"], strict=True):
            optimizer.load_state_dict(state)
        model._mean, model._m2 = data["mean"].numpy(), data["m2"].numpy()
        model._history.extend(data["history"])
        model._rng.set_state(data["rng"])
        for name in ("num_timesteps", "epochs_completed", "actor_updates", "critic_updates",
                     "completed_episodes", "lambda_safety"):
            setattr(model, name, data["stats"][name])
        return model
