"""Lagrangian SAC (SAC-Lag) built on Stable-Baselines3 SAC.

This module depends only on Stable-Baselines3 2.9.0, PyTorch, NumPy and Gymnasium.
It can be copied to another project without the MetaDrive experiment code.

Each environment step must put a non-negative cost in ``info[cost_key]``.
The algorithm solves

    maximize E[sum_t gamma^t r_t]  subject to  E[sum_t c_t] <= cost_limit

with a Lagrange multiplier ``lagrange_multiplier`` (lambda):

* Cost critics: two Q networks and their target networks.  The target is
  ``c + gamma_c * (1 - done) * mean_i Q_c_targ_i(s', a')`` without an entropy term.
  ``a'`` is the same next action that SAC samples for the reward target.
* Actor loss: ``alpha * log pi(a|s) - min_i Q_r_i(s, a) + lambda * mean_i Q_c_i(s, a)``.
  ``lambda`` is a constant in this loss.
* Multiplier: every ``lagrange_update_interval`` transitions,
  ``lambda <- min(lambda_max, max(0, lambda + lr * (J_c - cost_limit)))``.
  ``J_c`` is the mean cost of the most recently completed ``cost_window_episodes``
  training episodes. With ``lagrange_pid=(Kp, Ki, Kd)``, update on each completed episode
  using PID and softplus instead. Both modes collect costs during warmup and defer multiplier updates.

With ``lagrange_fixed=True`` and ``lagrange_multiplier_init=0`` the policy, reward
critics and entropy coefficient follow SB3 SAC exactly: the cost critics use the
same replay batch and the same next actions, and they are initialized from a
separate random stream.  This holds for networks without random layers such as
Dropout.  A random layer in the cost critics draws from the global generator and
changes later samples.
"""

from __future__ import annotations

from math import exp, log1p
from typing import Any, NamedTuple

import numpy as np
import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.common.vec_env import VecNormalize
from torch.nn import functional as F


DEFAULT_COST_KEY = "safety_cost"
# Offset of the cost critic initialization seed from the SAC seed.
COST_CRITIC_SEED_OFFSET = 1_000_003


class CostReplayBufferSamples(NamedTuple):
    observations: th.Tensor
    actions: th.Tensor
    next_observations: th.Tensor
    dones: th.Tensor
    rewards: th.Tensor
    costs: th.Tensor


def read_costs(infos: list[dict[str, Any]], cost_key: str) -> np.ndarray:
    """Return one finite, non-negative cost per environment."""
    try:
        costs = np.asarray([float(info[cost_key]) for info in infos], dtype=np.float32)
    except KeyError as error:
        raise KeyError(f"Every step info must contain the cost key {cost_key!r}") from error
    if not np.all(np.isfinite(costs)) or np.any(costs < 0.0):
        raise ValueError(f"Costs must be finite and non-negative: {costs}")
    return costs


class CostReplayBuffer(ReplayBuffer):
    """Replay buffer that also stores ``info[cost_key]`` for each transition."""

    def __init__(self, *args, cost_key: str = DEFAULT_COST_KEY, **kwargs):
        super().__init__(*args, **kwargs)
        if self.optimize_memory_usage:
            raise ValueError("CostReplayBuffer does not support optimize_memory_usage")
        self.cost_key = cost_key
        self.costs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos) -> None:
        # Store the cost before the parent advances the write position.
        self.costs[self.pos] = read_costs(infos, self.cost_key)
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds: np.ndarray, env: VecNormalize | None = None) -> CostReplayBufferSamples:
        # Same random draws and arrays as SB3 ReplayBuffer._get_samples.
        env_indices = np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))
        data = (
            self._normalize_obs(self.observations[batch_inds, env_indices, :], env),
            self.actions[batch_inds, env_indices, :],
            self._normalize_obs(self.next_observations[batch_inds, env_indices, :], env),
            (self.dones[batch_inds, env_indices] * (1 - self.timeouts[batch_inds, env_indices])).reshape(-1, 1),
            self._normalize_reward(self.rewards[batch_inds, env_indices].reshape(-1, 1), env),
            self.costs[batch_inds, env_indices].reshape(-1, 1),
        )
        return CostReplayBufferSamples(*tuple(map(self.to_torch, data)))


def updated_multiplier(value: float, episode_cost: float, cost_limit: float, learning_rate: float,
                       maximum: float) -> float:
    """Projected gradient ascent on the Lagrange multiplier."""
    return float(min(maximum, max(0.0, value + learning_rate * (episode_cost - cost_limit))))


class SACLag(SAC):
    """SB3 SAC with cost critics and a Lagrange multiplier."""

    def __init__(
        self,
        policy,
        env,
        *,
        cost_limit: float = 0.1,
        cost_gamma: float | None = None,
        lagrange_multiplier_init: float = 0.0,
        lagrange_multiplier_max: float = 100.0,
        lagrange_learning_rate: float = 0.1,
        lagrange_update_interval: int = 2048,
        cost_window_episodes: int = 50,
        lagrange_fixed: bool = False,
        lagrange_pid: tuple[float, float, float] | None = None,
        normalize_actor_loss: bool = False,
        cost_key: str = DEFAULT_COST_KEY,
        **kwargs,
    ):
        if kwargs.get("replay_buffer_class") not in (None, CostReplayBuffer):
            raise ValueError("SACLag requires CostReplayBuffer")
        if kwargs.get("n_steps", 1) != 1:
            raise ValueError("SACLag supports one-step returns only")
        for name, value in (("cost_limit", cost_limit), ("lagrange_multiplier_init", lagrange_multiplier_init),
                            ("lagrange_learning_rate", lagrange_learning_rate)):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not 0.0 <= lagrange_multiplier_init <= lagrange_multiplier_max:
            raise ValueError("lagrange_multiplier_init must lie between 0 and lagrange_multiplier_max")
        if lagrange_update_interval <= 0 or cost_window_episodes <= 0:
            raise ValueError("lagrange_update_interval and cost_window_episodes must be positive")
        if lagrange_pid is not None and (
            len(lagrange_pid) != 3 or any(not np.isfinite(gain) or gain < 0.0 for gain in lagrange_pid)
        ):
            raise ValueError("lagrange_pid requires three finite non-negative gains (Kp, Ki, Kd)")
        kwargs["replay_buffer_class"] = CostReplayBuffer
        kwargs["replay_buffer_kwargs"] = {**(kwargs.get("replay_buffer_kwargs") or {}), "cost_key": cost_key}
        self.cost_limit = float(cost_limit)
        self.cost_gamma = cost_gamma
        self.lagrange_multiplier = float(lagrange_multiplier_init)
        self.lagrange_multiplier_max = float(lagrange_multiplier_max)
        self.lagrange_learning_rate = float(lagrange_learning_rate)
        self.lagrange_update_interval = int(lagrange_update_interval)
        self.cost_window_episodes = int(cost_window_episodes)
        self.lagrange_fixed = bool(lagrange_fixed)
        self.lagrange_pid = lagrange_pid
        self.normalize_actor_loss = normalize_actor_loss
        self.lagrange_pid_integral = 0.0
        self.lagrange_pid_error = 0.0
        self.cost_key = cost_key
        self.lagrange_updates = 0
        self.completed_episodes = 0
        self.recent_episode_costs: list[float] = []
        self._running_episode_costs: np.ndarray | None = None
        super().__init__(policy, env, **kwargs)

    # ----- model construction and persistence -----

    def _setup_model(self) -> None:
        super()._setup_model()
        if self.cost_gamma is None:
            self.cost_gamma = self.gamma
        if self.lagrange_pid is None and self.lagrange_update_interval % self.n_envs:
            raise ValueError("lagrange_update_interval must be a multiple of the number of environments")
        # Use a separate random stream so the SAC networks and samples stay unchanged.
        seed = (0 if self.seed is None else int(self.seed)) + COST_CRITIC_SEED_OFFSET
        # SB3 builds critics on the CPU and then moves them, so only the CPU generator draws the
        # initial weights. Seed that generator alone; th.manual_seed would also touch CUDA.
        with th.random.fork_rng(devices=[]):
            th.default_generator.manual_seed(seed)
            self.cost_critic = self.policy.make_critic(features_extractor=None)
            self.cost_critic_target = self.policy.make_critic(features_extractor=None)
        self.cost_critic_target.load_state_dict(self.cost_critic.state_dict())
        self.cost_critic_target.set_training_mode(False)
        self.cost_critic.optimizer = self.policy.optimizer_class(
            self.cost_critic.parameters(), lr=self.lr_schedule(1), **self.policy.optimizer_kwargs,
        )

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "cost_critic", "cost_critic_target", "_running_episode_costs"]

    def _get_torch_save_params(self) -> tuple[list[str], list[str]]:
        state_dicts, variables = super()._get_torch_save_params()
        return [*state_dicts, "cost_critic", "cost_critic_target", "cost_critic.optimizer"], variables

    # ----- episode costs and the multiplier -----

    def _setup_learn(self, total_timesteps, callback=None, reset_num_timesteps=True, tb_log_name="run",
                     progress_bar=False):
        # SB3 resets the environments under the same condition. Drop costs of unfinished episodes then.
        resets_environments = reset_num_timesteps or self._last_obs is None
        result = super()._setup_learn(total_timesteps, callback, reset_num_timesteps, tb_log_name, progress_bar)
        if resets_environments:
            self._running_episode_costs = None
        return result

    def _store_transition(self, replay_buffer, buffer_action, new_obs, reward, dones, infos) -> None:
        costs = read_costs(infos, self.cost_key)
        if self._running_episode_costs is None or self._running_episode_costs.shape != costs.shape:
            # A new or reloaded model starts every environment at a fresh episode.
            self._running_episode_costs = np.zeros_like(costs, dtype=np.float64)
        self._running_episode_costs += costs
        for index, done in enumerate(dones):
            if done:
                self.recent_episode_costs.append(float(self._running_episode_costs[index]))
                self._running_episode_costs[index] = 0.0
                self.completed_episodes += 1
                del self.recent_episode_costs[:-self.cost_window_episodes]
                if self.lagrange_pid is not None and self._can_update_multiplier():
                    self._update_pid_multiplier()
        super()._store_transition(replay_buffer, buffer_action, new_obs, reward, dones, infos)

    @property
    def recent_episode_cost(self) -> float | None:
        return float(np.mean(self.recent_episode_costs)) if self.recent_episode_costs else None

    def _can_update_multiplier(self) -> bool:
        return not self.lagrange_fixed and self.num_timesteps >= self.learning_starts

    def _update_pid_multiplier(self) -> None:
        kp, ki, kd = self.lagrange_pid
        error = self.recent_episode_cost - self.cost_limit
        self.lagrange_pid_integral += error
        derivative = error - self.lagrange_pid_error
        self.lagrange_pid_error = error
        output = -(kp * error + ki * self.lagrange_pid_integral + kd * derivative)
        output = min(300.0, max(-300.0, output))
        self.lagrange_multiplier = log1p(exp(-output))
        self.lagrange_updates += 1

    def _on_step(self) -> None:
        super()._on_step()
        if (self.lagrange_pid is not None or not self._can_update_multiplier()
                or self.num_timesteps % self.lagrange_update_interval):
            return
        episode_cost = self.recent_episode_cost
        if episode_cost is None:
            return
        self.lagrange_multiplier = updated_multiplier(
            self.lagrange_multiplier, episode_cost, self.cost_limit,
            self.lagrange_learning_rate, self.lagrange_multiplier_max,
        )
        self.lagrange_updates += 1

    # ----- gradient updates -----

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        """SB3 SAC.train with cost critics and the Lagrangian actor term."""
        self.policy.set_training_mode(True)
        self.cost_critic.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer, self.cost_critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        multiplier = self.lagrange_multiplier
        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses, cost_critic_losses, cost_q_values = [], [], [], []

        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)  # type: ignore[union-attr]
            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                assert isinstance(self.target_entropy, float)
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values
                # The cost target reuses the next actions and has no entropy term.
                next_cost_values = th.cat(
                    self.cost_critic_target(replay_data.next_observations, next_actions), dim=1,
                ).mean(dim=1, keepdim=True)
                target_cost_values = replay_data.costs + (1 - replay_data.dones) * self.cost_gamma * next_cost_values

            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)
            critic_losses.append(critic_loss.item())
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            current_cost_values = self.cost_critic(replay_data.observations, replay_data.actions)
            cost_critic_loss = 0.5 * sum(F.mse_loss(current, target_cost_values) for current in current_cost_values)
            assert isinstance(cost_critic_loss, th.Tensor)
            cost_critic_losses.append(cost_critic_loss.item())
            self.cost_critic.optimizer.zero_grad()
            cost_critic_loss.backward()
            self.cost_critic.optimizer.step()

            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            cost_q_pi = th.cat(self.cost_critic(replay_data.observations, actions_pi), dim=1).mean(dim=1, keepdim=True)
            cost_q_values.append(cost_q_pi.mean().item())
            actor_objective = ent_coef * log_prob - min_qf_pi
            if multiplier != 0.0:
                actor_objective = actor_objective + multiplier * cost_q_pi
            if self.normalize_actor_loss:
                actor_objective = actor_objective / (1.0 + multiplier)
            actor_loss = actor_objective.mean()
            actor_losses.append(actor_loss.item())
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)
                polyak_update(self.cost_critic.parameters(), self.cost_critic_target.parameters(), self.tau)

        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
        self.logger.record("train/cost_critic_loss", np.mean(cost_critic_losses))
        self.logger.record("train/cost_q_pi", np.mean(cost_q_values))
        self.logger.record("train/lagrange_multiplier", multiplier)
        self.logger.record("train/lagrange_updates", self.lagrange_updates)
        self.logger.record("train/completed_episodes", self.completed_episodes)
        episode_cost = self.recent_episode_cost
        self.logger.record("train/recent_episode_cost", float("nan") if episode_cost is None else episode_cost)
