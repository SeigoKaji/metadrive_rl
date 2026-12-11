"""Unit tests for the portable SAC-Lag implementation and the MetaDrive safety cost."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv

from experiments.scs_transfer.safety_cost import COST_COMPONENTS, safety_cost
from experiments.scs_transfer.sac_lag import CostReplayBuffer, SACLag, read_costs, updated_multiplier


class ConstantCost(gym.Wrapper):
    """Pendulum with a fixed per-step cost and a short episode."""

    def __init__(self, cost: float, horizon: int):
        super().__init__(gym.wrappers.TimeLimit(gym.make("Pendulum-v1").unwrapped, horizon))
        self.cost = cost

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        info["safety_cost"] = self.cost
        return observation, reward, terminated, truncated, info


def _vec_env(cost: float = 0.0, horizon: int = 200, n_envs: int = 2) -> DummyVecEnv:
    env = DummyVecEnv([lambda: ConstantCost(cost, horizon) for _ in range(n_envs)])
    env.seed(0)
    return env


SMALL = {"learning_starts": 40, "batch_size": 32, "buffer_size": 1_000, "seed": 0, "device": "cpu",
         "policy_kwargs": {"net_arch": [16, 16]}}


def _state(module: th.nn.Module) -> dict[str, th.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in module.state_dict().items()}


def _same(left: dict[str, th.Tensor], right: dict[str, th.Tensor]) -> bool:
    return left.keys() == right.keys() and all(th.equal(left[name], right[name]) for name in left)


def test_multiplier_moves_toward_the_constraint_and_stays_in_range():
    assert updated_multiplier(1.0, 0.5, 0.1, 0.1, 100.0) == pytest.approx(1.04)
    assert updated_multiplier(1.0, 0.0, 0.1, 0.1, 100.0) == pytest.approx(0.99)
    assert updated_multiplier(0.005, 0.0, 0.1, 0.1, 100.0) == 0.0
    assert updated_multiplier(99.99, 1.0, 0.1, 0.1, 100.0) == 100.0


def test_multiplier_waits_for_warmup_but_collects_episode_costs():
    env = _vec_env(cost=1.0, horizon=4)
    try:
        model = SACLag("MlpPolicy", env, lagrange_update_interval=8, **SMALL)
        model.learn(32)
        assert model.lagrange_multiplier == model.lagrange_updates == 0
        assert model.recent_episode_costs == [4.0] * 8
        model.learn(8, reset_num_timesteps=False)
        assert model.lagrange_updates == 1
        assert model.lagrange_multiplier == pytest.approx(0.39)
    finally:
        env.close()


def test_pid_updates_each_completed_episode_in_order_and_survives_reload(tmp_path):
    env = DummyVecEnv([lambda: ConstantCost(0, 2), lambda: ConstantCost(1, 2)])
    try:
        model = SACLag(
            "MlpPolicy", env, **{**SMALL, "learning_starts": 8},
            cost_limit=1.0, cost_window_episodes=5, lagrange_multiplier_init=1e-8,
            lagrange_pid=(5.0, 0.01, 0.1), normalize_actor_loss=True,
        )
        model.learn(4)
        assert model.recent_episode_costs == [0.0, 2.0]
        assert model.lagrange_multiplier == 1e-8
        assert model.lagrange_pid_integral == model.lagrange_pid_error == model.lagrange_updates == 0
        model.learn(4, reset_num_timesteps=False)
        assert model.recent_episode_costs == [0.0, 2.0, 0.0, 2.0]
        assert model.lagrange_updates == 2
        assert model.lagrange_pid_integral == pytest.approx(-1 / 3)
        assert model.lagrange_pid_error == 0
        assert model.lagrange_multiplier == pytest.approx(math.log1p(math.exp((0.1 - 0.01) / 3)))
        model.save(tmp_path / "pid.zip")
        restored = SACLag.load(tmp_path / "pid.zip", env=env)
        assert restored.lagrange_pid_integral == model.lagrange_pid_integral
        assert restored.lagrange_pid_error == model.lagrange_pid_error
        assert restored.lagrange_multiplier == model.lagrange_multiplier
        assert restored.lagrange_updates == model.lagrange_updates
        assert restored.recent_episode_costs == model.recent_episode_costs
        assert restored.normalize_actor_loss
        restored.learn(4, reset_num_timesteps=False)
        assert restored.lagrange_updates == 4
        assert restored.recent_episode_costs == [2.0, 0.0, 2.0, 0.0, 2.0]
        assert restored.lagrange_pid_error == pytest.approx(0.2)
    finally:
        env.close()


def test_read_costs_rejects_missing_negative_and_nonfinite_costs():
    assert read_costs([{"safety_cost": 1}, {"safety_cost": 0.0}], "safety_cost").tolist() == [1.0, 0.0]
    with pytest.raises(KeyError):
        read_costs([{"cost": 1.0}], "safety_cost")
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            read_costs([{"safety_cost": bad}], "safety_cost")


def test_safety_cost_counts_pedestrians_and_reports_components():
    flags = {name: False for name in COST_COMPONENTS}
    assert safety_cost(flags) == (0.0, flags)
    for name in COST_COMPONENTS:
        cost, components = safety_cost({**flags, name: True, "cost": 0.0})
        assert cost == 1.0 and components[name] is True
    with pytest.raises(KeyError):
        safety_cost({"cost": 1.0})


def test_cost_buffer_keeps_costs_aligned_with_rewards():
    space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
    buffer = CostReplayBuffer(16, space, space, device="cpu", n_envs=2)
    for step in range(8):
        value = np.asarray([step, 100 + step], dtype=np.float32)
        observation = np.zeros((2, 3), dtype=np.float32)
        buffer.add(observation, observation, observation, value, np.zeros(2),
                   [{"safety_cost": float(value[0])}, {"safety_cost": float(value[1])}])
    batch = buffer.sample(64)
    assert th.equal(batch.costs, batch.rewards)
    assert buffer.costs[:8].tolist() == [[step, 100 + step] for step in range(8)]


def test_fixed_zero_multiplier_reproduces_sb3_sac_exactly():
    # Each model seeds the global generators on construction. Train one before building the other.
    sac = SAC("MlpPolicy", _vec_env(cost=1.0), **SMALL)
    initial = _state(sac.policy)
    sac.learn(300)
    sac_lag = SACLag("MlpPolicy", _vec_env(cost=1.0), lagrange_fixed=True, lagrange_multiplier_init=0.0, **SMALL)
    assert _same(initial, _state(sac_lag.policy))
    sac_lag.learn(300)
    assert _same(_state(sac.policy), _state(sac_lag.policy))
    assert th.equal(sac.log_ent_coef, sac_lag.log_ent_coef)
    assert sac_lag.lagrange_multiplier == 0.0
    # The cost critics learned from costs of 1, while the policy was unaffected.
    assert sac_lag.logger.name_to_value["train/cost_q_pi"] > 0.0


def test_positive_multiplier_changes_the_actor_update():
    sac = SACLag("MlpPolicy", _vec_env(cost=1.0), lagrange_fixed=True, lagrange_multiplier_init=0.0, **SMALL)
    sac.learn(200)
    penalized = SACLag("MlpPolicy", _vec_env(cost=1.0), lagrange_fixed=True, lagrange_multiplier_init=5.0, **SMALL)
    penalized.learn(200)
    assert _same(_state(sac.critic), _state(penalized.critic)) is False
    assert _same(_state(sac.actor), _state(penalized.actor)) is False


def test_multiplier_rises_with_episode_cost_above_the_limit():
    # Ten-step episodes with cost 1 per step have episode cost 10.
    model = SACLag("MlpPolicy", _vec_env(cost=1.0, horizon=10), cost_limit=1.0, lagrange_learning_rate=0.01,
                   lagrange_update_interval=20, cost_window_episodes=4, **SMALL)
    model.learn(100)
    # Both environments finish an episode every 20 transitions, at steps 20, 40, ..., 100.
    assert model.completed_episodes == 10
    assert model.recent_episode_costs == [10.0] * 4
    assert model.lagrange_updates == 4  # The finish at step 20 is during warmup.
    assert model.lagrange_multiplier == pytest.approx(4 * 0.01 * (10.0 - 1.0))


def test_multiplier_falls_to_zero_without_cost():
    model = SACLag("MlpPolicy", _vec_env(cost=0.0, horizon=10), cost_limit=0.1, lagrange_multiplier_init=0.025,
                   lagrange_learning_rate=0.1, lagrange_update_interval=20, **SMALL)
    model.learn(80)
    assert model.lagrange_multiplier == 0.0


def test_environment_reset_drops_costs_of_unfinished_episodes():
    # Two-step episodes with cost 1 per step. learn() resets the environment by default.
    model = SACLag("MlpPolicy", _vec_env(cost=1.0, horizon=2, n_envs=1), lagrange_update_interval=1, **SMALL)
    model.learn(1)
    assert model.completed_episodes == 0
    model.learn(2)
    assert model.recent_episode_costs == [2.0]
    # Continuing without a reset keeps the unfinished episode.
    model.learn(1, reset_num_timesteps=False)
    model.learn(1, reset_num_timesteps=False)
    assert model.recent_episode_costs == [2.0, 2.0]


def test_save_and_load_restore_the_multiplier_and_cost_critics(tmp_path):
    model = SACLag("MlpPolicy", _vec_env(cost=1.0, horizon=10), cost_limit=1.0, lagrange_learning_rate=0.01,
                   lagrange_update_interval=20, cost_window_episodes=4, **SMALL)
    model.learn(100)
    path = tmp_path / "model.zip"
    model.save(path)
    loaded = SACLag.load(path, env=_vec_env(cost=1.0, horizon=10), device="cpu")
    assert loaded.lagrange_multiplier == model.lagrange_multiplier
    assert loaded.recent_episode_costs == model.recent_episode_costs
    assert (loaded.completed_episodes, loaded.lagrange_updates) == (model.completed_episodes, model.lagrange_updates)
    assert (loaded.cost_limit, loaded.cost_gamma) == (model.cost_limit, model.cost_gamma)
    assert _same(_state(loaded.cost_critic), _state(model.cost_critic))
    assert _same(_state(loaded.cost_critic_target), _state(model.cost_critic_target))
    assert _same(_state(loaded.policy), _state(model.policy))
    saved_optimizer = model.cost_critic.optimizer.state_dict()["state"]
    loaded_optimizer = loaded.cost_critic.optimizer.state_dict()["state"]
    assert saved_optimizer.keys() == loaded_optimizer.keys()
    assert all(th.equal(saved_optimizer[key]["exp_avg"], loaded_optimizer[key]["exp_avg"]) for key in saved_optimizer)
    assert isinstance(loaded.replay_buffer, CostReplayBuffer)
    # Training continues after loading with the restored multiplier.
    loaded.learn(20, reset_num_timesteps=False)
    assert loaded.lagrange_updates == model.lagrange_updates + 1


def test_rejects_unsupported_buffers_and_intervals():
    with pytest.raises(ValueError):
        SACLag("MlpPolicy", _vec_env(), replay_buffer_class=CostReplayBuffer.__mro__[1], **SMALL)
    with pytest.raises(ValueError):
        SACLag("MlpPolicy", _vec_env(n_envs=2), lagrange_update_interval=3, **SMALL)
