"""Numerical checks for the two-objective learner, independent of MetaDrive."""

import json

import gymnasium as gym
import numpy as np
import pytest
import torch

from experiments.scs_transfer import lppo


class _Track(gym.Env):
    observation_space = gym.spaces.Box(0, 1000, (4,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def __init__(self, length=7):
        self.length = length
        self.resets = 0
        self.actions = []

    def _obs(self):
        return np.array([self.t, self.t ** 2, self.t % 2, 1], np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.resets += 1
        return self._obs(), {}

    def step(self, action):
        assert self.action_space.contains(action)
        self.actions.append(action)
        self.t += 1
        assert self.t <= self.length
        end = self.t == self.length
        info = {"safety_reward": -2000 if end else 0, "task_reward": float(self.t)}
        # A decoy scalar catches accidental optimization of the Gym reward.
        return self._obs(), float("nan"), end, False, info


def test_per_objective_clipping_and_projected_safety_multiplier():
    ratio = torch.tensor([1.5, 0.5])
    advantage = torch.tensor([[1.0, -2.0], [-1.0, 2.0]])
    safety, task = lppo._losses(ratio, advantage)
    assert safety.item() == pytest.approx(-(1.2 - 0.8) / 2)
    assert task.item() == pytest.approx(-(-3 + 1) / 2)
    learner = lppo.LPPO(0, 4)
    learner._update_dual(0.2)
    assert learner.lambda_safety == 0
    learner._update_dual(0.2 + learner.tau / 2)
    assert learner.lambda_safety == 0
    learner._update_dual(0.3)
    expected = lppo.DUAL_LR * (0.3 - (0.2 + learner.tau / 4) - learner.tau)
    assert learner.lambda_safety == pytest.approx(expected)
    assert learner.c_safety == pytest.approx(2 + expected)
    learner._update_dual(0.22)
    assert 0 < learner.lambda_safety < expected
    learner._update_dual(-2.0)
    assert learner.lambda_safety == 0 and learner.stats()["c_task"] == 1


def test_gae_separates_termination_timeout_and_unfinished_rollout():
    rewards = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], np.float32)
    values = np.array([[1, 1], [2, 2], [3, 3], [4, 4]], np.float32)
    bootstrap = np.array([[0, 0], [0, 0], [8, 9], [10, 11]], np.float32)
    done = np.array([False, True, True, False])
    advantages, targets = lppo._gae(rewards, values, bootstrap, done)
    expected = np.array([
        [1 + 0.99 * 2 + 0.99 * 0.95, 2 + 0.99 * 2 + 0.99 * 0.95 * 2],
        [3, 4], [5 + 0.99 * 8, 6 + 0.99 * 9], [7 + 0.99 * 10, 8 + 0.99 * 11],
    ])
    np.testing.assert_allclose(targets, expected, atol=1e-6)
    raw = expected - values
    np.testing.assert_allclose(advantages, (raw - raw.mean(0)) / raw.std(0), atol=1e-6)
    one, _ = lppo._gae(np.array([[-2000.0, 0.0]]), values[:1], bootstrap[:1], done[1:2])
    np.testing.assert_allclose(one, [[-1, -1]])


def test_rollout_preserves_unclipped_log_probability_and_continues_between_calls():
    learner = lppo.LPPO(21, 4)
    env = _Track()
    obs, actions, logp, _, _, metrics = learner._rollout(env, 17)
    assert metrics["epoch_episodes"] == 2 and env.resets == 3
    assert metrics["epoch_safety_reward_sum"] == -4000
    assert metrics["epoch_task_reward_sum"] == 62
    assert torch.any(actions.abs() > 1)
    torch.testing.assert_close(logp, learner.actor(obs).log_prob(actions).sum(-1))
    np.testing.assert_array_equal(env.actions, actions.clamp(-1, 1).numpy())
    learner._rollout(env, 4)
    assert env.resets == 3 and learner.completed_episodes == 3
    learner._rollout(env, 1)
    learner.reset_rollout()
    learner._rollout(env, 1)
    assert env.resets == 5


def test_fresh_training_dynamic_coefficients_and_reload(tmp_path):
    rng = torch.random.get_rng_state()
    learner = lppo.LPPO(7, 4, rollout_steps=250, total_timesteps=501)
    initial = learner.stats()
    assert lppo.LPPO(7, 4, 250, 501).stats() == initial
    assert lppo.LPPO(8, 4).stats()["actor_sha256"] != initial["actor_sha256"]
    assert initial["num_timesteps"] == initial["actor_optimizer_state_entries"] == 0
    assert initial["critic_optimizer_state_entries"] == [0, 0]
    assert len(set(initial["critic_sha256"])) == 2 and initial["actor_std"] == [1, 1]
    epoch = learner.train_epoch(_Track(length=10))
    assert epoch["actor_updates"] == epoch["critic_updates"] == 2 * lppo.PASSES
    assert epoch["actor_sha256"] != initial["actor_sha256"]
    assert all(x != y for x, y in zip(epoch["critic_sha256"], initial["critic_sha256"], strict=True))
    assert epoch["mean_c_safety"] > initial["c_safety"] and epoch["c_task"] == 1
    assert epoch["tau"] < initial["tau"]
    assert epoch["normalizer_count"] == epoch["num_timesteps"] == 250
    json.dumps([learner.describe(), epoch], allow_nan=False)
    path = tmp_path / "model.pt"
    learner.save(path)
    loaded = lppo.LPPO.load(path)
    assert loaded.stats() == learner.stats() and loaded.describe() == learner.describe()
    obs = np.array([1, 2, 3, 4], np.float32)
    action, state = loaded.predict(obs, deterministic=True)
    assert state is None and action.shape == (2,)
    np.testing.assert_array_equal(action, learner.predict(obs)[0])
    np.testing.assert_allclose(loaded.predict(obs[None])[0][0], action, atol=1e-6)
    # A new episode after reload must reproduce the same optimization path.
    assert loaded.train_epoch(_Track()) == learner.train_epoch(_Track())
    final = loaded.train_epoch(_Track(), steps=1)
    assert final["num_timesteps"] == 501 and final["epoch_steps"] == 1 and final["tau"] == 0
    assert final["loss_history_size"] == lppo.LOSS_WINDOW
    json.dumps(final, allow_nan=False)
    with pytest.raises(ValueError, match="budget"):
        loaded.train_epoch(_Track())
    assert torch.equal(rng, torch.random.get_rng_state())
