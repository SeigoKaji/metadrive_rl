"""SR-CRPO on SafeMetaDrive. Each instance starts from untrained networks.

Mani et al., https://arxiv.org/html/2502.20341v1 (sections 3.3, A.2–3).
The optimization follows PKU-Alignment/omnisafe's OnCRPO.yaml, primal/crpo.py,
base/trpo.py and base/natural_pg.py. No PPO optimizer or demonstration data.
"""

from __future__ import annotations

from collections import deque
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal, kl_divergence
from torch.nn.utils import clip_grad_norm_, parameters_to_vector

from . import srpl


STEPS_PER_EPOCH = 20_000
TARGET_KL = 0.0005
COST_LIMIT = 1.0
DISTANCE = 2.0
WINDOW = 100
GAMMA = 0.99
LAMBDA = 0.95
CG_ITERS = 15
DAMPING = 0.1
SEARCH_STEPS = 15
DECAY = 0.8
CRITIC_LR = 0.001
CRITIC_ITERS = 10
CRITIC_BATCH = 128
CRITIC_L2 = 0.001
MAX_GRAD_NORM = 40.0
FIFO_SIZE = 100_000  # A.2.1 specifies a bounded FIFO but gives no capacity.


def describe() -> dict:
    return {
        "algorithm": "SR-CRPO", "base": "OmniSafe OnCRPO (TRPO)",
        "steps_per_epoch": STEPS_PER_EPOCH, "cost_limit": COST_LIMIT, "distance": DISTANCE,
        "cost_window_episodes": WINDOW, "reward_update_if_mean_cost_at_most": COST_LIMIT + DISTANCE,
        "target_kl": TARGET_KL, "kl_reduction": "mean over states and action coordinates",
        "cg_iterations": CG_ITERS, "cg_damping": DAMPING, "line_search_steps": SEARCH_STEPS,
        "line_search_decay": DECAY, "gamma": GAMMA, "cost_gamma": GAMMA,
        "gae_lambda": LAMBDA, "cost_gae_lambda": LAMBDA,
        "reward_advantage": "standardized", "cost_advantage": "centered",
        "networks": "64x64 tanh, linear output, kaiming_uniform",
        "actor": "diagonal Gaussian with learned log_std starting at zero",
        "critic_optimizer": "Adam", "critic_lr": CRITIC_LR, "critic_iters": CRITIC_ITERS,
        "critic_batch": CRITIC_BATCH, "critic_l2": CRITIC_L2, "max_grad_norm": MAX_GRAD_NORM,
        "obs_normalize": True, "obs_clip": 5.0, "reward_normalize": False, "cost_normalize": False,
        "epoch_boundary": "reset, bootstrap incomplete paths for GAE, omit them from S2C",
        "s2c": {
            "input": "raw observation", "output": "append softmax to normalized policy and critic inputs",
            "cost": "info.cost > 0", "horizon": srpl.HORIZON, "bin_width": srpl.BIN_WIDTH,
            "n_bins": srpl.N_BINS, "fifo_capacity": FIFO_SIZE, "learning_rate": srpl.LR,
            "loss": "cross_entropy", "optimizer": "Adam", "hidden_sizes": [64, 64],
            "batch_size": srpl.BATCH_SIZE, "update_interval": srpl.UPDATE_INTERVAL,
            "sample": "uniform with replacement after at least one batch of completed episodes",
        },
    }


class _FIFO(srpl.S2CPredictor):
    """Only completed trajectories supply labels. Counts cover the entire run."""

    def _finish_episode(self, states, violations) -> None:
        super()._finish_episode(states, violations)
        excess = len(self._states) - FIFO_SIZE
        if excess > 0:
            del self._states[:excess]
            del self._labels[:excess]


class _Normalizer(nn.Module):
    """Batch updates of running sample variance, with fixed statistics at test time."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("sumsq", torch.zeros(dim))
        self.register_buffer("count", torch.tensor(0))

    def forward(self, x):
        if self.training:
            n = len(x)
            center = x.mean(0)
            delta = center - self.mean
            total = self.count + n
            self.mean.add_(delta * n / total)
            self.sumsq.add_((x - center).square().sum(0) + delta.square() * self.count * n / total)
            self.count.copy_(total)
        if self.count <= 1:
            return x
        std = (self.sumsq / (self.count - 1)).sqrt().clamp_min(0.01)
        return ((x - self.mean) / std).clamp(-5, 5)


def _mlp(dim, outputs):
    layers = []
    for width in (64, 64, outputs):
        layer = nn.Linear(dim, width)
        nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
        layers.extend((layer, nn.Tanh()))
        dim = width
    return nn.Sequential(*layers[:-1])


class _Actor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mean = _mlp(dim, 2)
        self.log_std = nn.Parameter(torch.zeros(2))

    def forward(self, obs):
        return Normal(self.mean(obs), self.log_std.exp())


def _gae(signals, values, bootstrap, dones):
    """Separate the value after a timeout from the next episode's value.

    Arrays are (time, worker, reward/cost). At a true termination bootstrap
    is zero. A timeout has a terminal-pose value but also cuts the GAE trace.
    """
    next_values = np.roll(values, -1, axis=0)
    next_values[-1] = bootstrap[-1]
    next_values[dones] = bootstrap[dones]
    delta = signals + GAMMA * next_values - values
    advantages = np.empty_like(delta)
    carry = np.zeros_like(delta[0], dtype=np.float64)
    for t in reversed(range(len(delta))):
        carry = delta[t] + GAMMA * LAMBDA * carry * (~dones[t, :, None])
        advantages[t] = carry
    targets = advantages + values
    flat = advantages.reshape(-1, 2)
    flat -= flat.mean(axis=0)
    flat[:, 0] /= flat[:, 0].std() + 1e-8
    return flat, targets.reshape(-1, 2)


def _cg(product, gradient):
    """Solve the damped Fisher system without materializing the matrix."""
    x = torch.zeros_like(gradient)
    r = gradient.clone()
    p = r.clone()
    rr = r.dot(r)
    for _ in range(CG_ITERS):
        z = product(p)
        step = rr / (p.dot(z) + 1e-6)
        x += step * p
        r -= step * z
        new_rr = r.dot(r)
        if new_rr.sqrt() < 1e-10:
            break
        p = r + new_rr / (rr + 1e-6) * p
        rr = new_rr
    return x


def _trust_region_step(actor, obs, action, logp, advantage):
    """Maximize the unclipped importance-weighted objective subject to a KL bound."""
    params = tuple(actor.parameters())
    initial = parameters_to_vector(params).detach()
    with torch.no_grad():
        old = actor(obs)

    def objective(dist):
        return ((dist.log_prob(action).sum(-1) - logp).exp() * advantage).mean()

    def apply_weights(weights):
        # Keep the original tensor layout so reloading cannot change CPU rounding.
        parts = weights.split([p.numel() for p in params])
        for param, part in zip(params, parts, strict=True):
            param.copy_(part.view_as(param))

    before = objective(actor(obs))
    gradient = parameters_to_vector(torch.autograd.grad(before, params))
    kl = kl_divergence(old, actor(obs)).mean()
    first = parameters_to_vector(torch.autograd.grad(kl, params, create_graph=True))

    def product(vector):
        hv = torch.autograd.grad(first.dot(vector), params, retain_graph=True)
        return parameters_to_vector(hv) + DAMPING * vector

    x = _cg(product, gradient)
    curvature = x.dot(product(x))
    if not torch.isfinite(curvature) or curvature < 0:
        raise FloatingPointError("Invalid Fisher curvature")
    direction = x * torch.sqrt(2 * TARGET_KL / (curvature + 1e-8))
    with torch.no_grad():
        for i in range(SEARCH_STEPS):
            apply_weights(initial + DECAY**i * direction)
            proposed = actor(obs)
            gain = (objective(proposed) - before).item()
            divergence = kl_divergence(old, proposed).mean().item()
            if math.isfinite(gain) and gain >= 0 and divergence <= TARGET_KL:
                return {"line_search_step": i + 1, "kl": divergence, "surrogate_gain": gain}
        apply_weights(initial)
    return {"line_search_step": 0, "kl": 0.0, "surrogate_gain": 0.0}


def _digest(model):
    return sha256(parameters_to_vector(model.parameters()).detach().cpu().numpy().tobytes()).hexdigest()


class SRCRPO:
    """One fresh learner per scene. The saved state is for inference only."""

    def __init__(self, seed=0, device="cpu", obs_dim=259, epochs=500):
        self.seed, self.device, self.obs_dim, self.epochs = seed, device, obs_dim, epochs
        self.s2c = _FIFO(obs_dim, seed)
        self.normalizer = _Normalizer(obs_dim)
        dim = obs_dim + srpl.N_BINS
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.actor = _Actor(dim).to(device)
            self.critics = [_mlp(dim, 1).to(device) for _ in range(2)]
        self.optimizers = [torch.optim.Adam(net.parameters(), lr=CRITIC_LR) for net in self.critics]
        self._rng = torch.Generator(device=device).manual_seed(seed)
        self._costs = deque(maxlen=WINDOW)
        self.epochs_completed = self.actor_updates = self.critic_updates = 0
        self.cost_updates = self.reward_updates = 0
        self._saved_stats = None

    def _features(self, raw):
        x = torch.as_tensor(raw, dtype=torch.float32)
        return torch.cat((self.normalizer(x), self.s2c.model(x).softmax(-1)), dim=-1).to(self.device)

    def _values(self, features):
        return torch.cat([net(features) for net in self.critics], dim=-1).cpu().numpy()

    def _rollout(self, env):
        n = env.num_envs
        if STEPS_PER_EPOCH % n:
            raise ValueError("steps_per_epoch must be divisible by the number of workers")
        steps = STEPS_PER_EPOCH // n
        raw = env.reset()
        history = np.empty((steps, n, self.obs_dim), np.float32)
        obs = torch.empty(steps, n, self.obs_dim + srpl.N_BINS, device=self.device)
        actions = torch.empty(steps, n, 2, device=self.device)
        logp = torch.empty(steps, n, device=self.device)
        signals = np.empty((steps, n, 2), np.float32)
        dones = np.empty((steps, n), bool)
        bootstrap = np.zeros_like(signals)
        starts = [0] * n
        completed = []
        goals = cost_free_goals = 0
        example = None
        offset = self.s2c.transitions
        with torch.no_grad():
            current = self._features(raw)
        for t in range(steps):
            history[t] = raw
            with torch.no_grad():
                obs[t] = current
                dist = self.actor(current)
                noise = torch.randn(dist.mean.shape, generator=self._rng, device=self.device)
                actions[t] = dist.mean + noise * dist.stddev
                logp[t] = dist.log_prob(actions[t]).sum(-1)
            # The simulator receives bounded controls. TRPO uses the original Gaussian draw.
            raw, rewards, done, infos = env.step(actions[t].clamp(-1, 1).cpu().numpy())
            signals[t, :, 0] = rewards
            signals[t, :, 1] = [info["cost"] for info in infos]
            dones[t] = done
            self.s2c.unsafe_steps += int(np.count_nonzero(signals[t, :, 1] > 0))
            for j in np.flatnonzero(done):
                info = infos[j]
                with torch.no_grad():
                    terminal = self._features(info["terminal_observation"][None])
                    if info.get("TimeLimit.truncated", False):
                        bootstrap[t, j] = self._values(terminal)[0]
                path = slice(starts[j], t + 1)
                costs = signals[path, j, 1]
                self.s2c._finish_episode(history[path, j].copy(), costs > 0)
                self._costs.append(float(costs.sum()))
                completed.append((float(signals[path, j, 0].sum()), float(costs.sum()), len(costs)))
                if info.get("arrive_dest", False):
                    goals += 1
                    cost_free_goals += int(not costs.any())
                    if example is None and not costs.any():
                        # Inclusive global transition numbers, starting at 1, in worker order.
                        example = {
                            "start_step": offset + starts[j] * n + int(j) + 1,
                            "end_step": offset + t * n + int(j) + 1,
                            "worker": int(j), "stride": n,
                            "actions": actions[path, j].clamp(-1, 1).cpu().tolist(),
                        }
                starts[j] = t + 1
            self.s2c._advance(n)
            with torch.no_grad():
                current = self._features(raw)

        with torch.no_grad():
            bootstrap[-1, ~dones[-1]] = self._values(current)[~dones[-1]]
            values = self._values(obs)
        incomplete = int(sum(steps - start for start in starts))
        self.s2c.discarded_steps += incomplete
        advantages, targets = _gae(signals, values, bootstrap, dones)
        metrics = {
            "epoch_episodes": len(completed), "epoch_incomplete_steps": incomplete,
            "epoch_goal_reached": goals, "epoch_cost_free_goals": cost_free_goals,
            "example_cost_free_goal": example,
            "epoch_reward_sum": float(signals[:, :, 0].sum()), "epoch_cost_sum": float(signals[:, :, 1].sum()),
            "mean_episode_return": float(np.mean([x[0] for x in completed])) if completed else None,
            "mean_episode_cost": float(np.mean([x[1] for x in completed])) if completed else None,
            "mean_episode_length": float(np.mean([x[2] for x in completed])) if completed else None,
        }
        return (obs.flatten(0, 1), actions.flatten(0, 1), logp.flatten(),
                torch.as_tensor(advantages, device=self.device), torch.as_tensor(targets, device=self.device), metrics)

    def _fit_critics(self, obs, targets):
        losses = [0.0, 0.0]
        for _ in range(CRITIC_ITERS):
            order = torch.randperm(len(obs), device=self.device, generator=self._rng)
            for idx in order.split(CRITIC_BATCH):
                batch = obs[idx]
                for k, (net, optimizer) in enumerate(zip(self.critics, self.optimizers, strict=True)):
                    loss = nn.functional.mse_loss(net(batch).squeeze(-1), targets[idx, k])
                    loss = loss + CRITIC_L2 * sum(p.square().sum() for p in net.parameters())
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    clip_grad_norm_(net.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
                    optimizer.step()
                    losses[k] += loss.item()
                self.critic_updates += 1  # One update of each critic.
        count = CRITIC_ITERS * math.ceil(len(obs) / CRITIC_BATCH)
        return {"reward_critic_loss": losses[0] / count, "cost_critic_loss": losses[1] / count}

    def train_epoch(self, venv) -> dict:
        if self._saved_stats is not None or self.epochs_completed >= self.epochs:
            raise RuntimeError("Training is unavailable for this checkpoint or budget")
        obs, actions, logp, advantages, targets, metrics = self._rollout(venv)
        # OnCRPO uses the logger's rolling mean of completed episodes, not a per-step cost.
        mean_cost = float(np.mean(self._costs)) if self._costs else None
        reduce_cost = mean_cost is not None and mean_cost > COST_LIMIT + DISTANCE
        advantage = -advantages[:, 1] if reduce_cost else advantages[:, 0]
        step = _trust_region_step(self.actor, obs, actions, logp, advantage)
        self.actor_updates += int(step["line_search_step"] > 0)
        self.cost_updates += int(reduce_cost)
        self.reward_updates += int(not reduce_cost)
        losses = self._fit_critics(obs, targets)
        self.epochs_completed += 1
        return {
            **self.stats(), **metrics, **step, **losses,
            "cost_window_size": len(self._costs), "cost_window_mean": mean_cost,
            "switch_threshold": COST_LIMIT + DISTANCE, "objective": "cost" if reduce_cost else "reward",
        }

    def stats(self) -> dict:
        if self._saved_stats is not None:
            return dict(self._saved_stats)
        return {
            "seed": self.seed, "obs_dim": self.obs_dim, "epochs_completed": self.epochs_completed,
            "transitions": self.s2c.transitions, "completed_episodes": self.s2c.episodes,
            "actor_sha256": _digest(self.actor), "actor_updates": self.actor_updates,
            "actor_std": self.actor.log_std.detach().exp().tolist(), "actor_optimizer": None,
            "critic_updates": self.critic_updates, "critic_optimizer_state_entries": [len(o.state) for o in self.optimizers],
            "cost_updates": self.cost_updates, "reward_updates": self.reward_updates,
            "s2c_sha256": _digest(self.s2c.model), "s2c_updates": self.s2c.updates,
            "s2c_optimizer_state_entries": len(self.s2c._optimizer.state),
            "s2c_replay_size": len(self.s2c._states), "s2c_skipped_updates": self.s2c.skipped_updates,
            "s2c_remainder": self.s2c.transitions % srpl.UPDATE_INTERVAL,
            "s2c_label_counts": self.s2c._counts.tolist(), "s2c_incomplete_steps": self.s2c.discarded_steps,
            "s2c_unsafe_steps": self.s2c.unsafe_steps, "s2c_last_loss": self.s2c.last_loss,
            "normalizer_count": int(self.normalizer.count),
        }

    def save(self, path: str | Path) -> None:
        torch.save({"actor": self.actor.state_dict(), "s2c": self.s2c.model.state_dict(),
                    "normalizer": self.normalizer.state_dict(), "stats": self.stats()}, path)

    @classmethod
    def load(cls, path: str | Path) -> SRCRPO:
        data = torch.load(path, map_location="cpu", weights_only=True)
        policy = cls(seed=data["stats"]["seed"], obs_dim=data["stats"]["obs_dim"])
        policy._saved_stats = data["stats"]
        for name, model in (("actor", policy.actor), ("s2c", policy.s2c.model), ("normalizer", policy.normalizer)):
            model.load_state_dict(data[name])
            model.eval().requires_grad_(False)
        return policy

    @torch.no_grad()
    def predict(self, observation, *, deterministic=True):
        if not deterministic or self._saved_stats is None:
            raise ValueError("Use a reloaded SR-CRPO checkpoint for deterministic evaluation")
        x = self._features(np.asarray(observation, dtype=np.float32)[None])
        return self.actor.mean(x)[0].clamp(-1, 1).cpu().numpy(), None
