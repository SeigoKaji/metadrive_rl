"""SR-CRPO numerical checks and a short run with synthetic vector environments."""

from contextlib import closing
import json

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from experiments.scs_transfer import sr_crpo as crpo


class _Track(gym.Env):
    observation_space = gym.spaces.Box(0, 10_000, (259,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def __init__(self, worker, length, violations=(), timeout=False):
        self.worker, self.length, self.violations = worker, length, violations
        self.timeout = timeout
        self.episode = 0
        self.actions = []

    def _obs(self):
        x = np.zeros(259, np.float32)
        x[:3] = self.worker, self.episode, self.t
        return x

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        assert self.action_space.contains(action)
        self.actions.append(action.copy())
        self.t += 1
        done = self.t == self.length
        info = {"cost": float(self.t in self.violations), "arrive_dest": done and not self.timeout}
        return self._obs(), float(self.t), done and not self.timeout, done and self.timeout, info


def test_gae_cuts_traces_at_termination_and_timeout_but_bootstraps_timeout_and_epoch_end():
    signals = np.array([[[1, 1]], [[2, 0]], [[3, 1]], [[4, 0]]], np.float32)
    values = np.array([[[0, 0]], [[2, 1]], [[7, 3]], [[8, 2]]], np.float32)
    bootstrap = np.array([[[0, 0]], [[0, 0]], [[9, 8]], [[11, 5]]], np.float32)
    dones = np.array([[False], [True], [True], [False]])
    advantages, targets = crpo._gae(signals, values, bootstrap, dones)
    expected = np.array([
        [1 + .99 * 2, 1 + .99 - .99 * .95],
        [2, 0],
        [3 + .99 * 9, 1 + .99 * 8],
        [4 + .99 * 11, .99 * 5],
    ])
    np.testing.assert_allclose(targets, expected, atol=1e-6)
    centered = expected - values[:, 0]
    centered -= centered.mean(axis=0)
    centered[:, 0] /= centered[:, 0].std()
    np.testing.assert_allclose(advantages, centered, atol=1e-6)


def test_next_cost_labels_and_fifo_keep_workers_and_epoch_boundaries_separate(monkeypatch):
    monkeypatch.setattr(crpo, "STEPS_PER_EPOCH", 22)
    monkeypatch.setattr(crpo, "FIFO_SIZE", 15)
    agent = crpo.SRCRPO()
    with closing(DummyVecEnv([lambda: _Track(0, 10, (2, 7)), lambda: _Track(1, 6)])) as env:
        obs, actions, logp, _, _, metrics = agent._rollout(env)
        assert obs.shape == (22, 269)
        torch.testing.assert_close(obs[:, -10:].sum(1), torch.ones(22))
        assert torch.any(actions.abs() > 1)  # The simulator only receives clipped actions.
        torch.testing.assert_close(logp, agent.actor(obs).log_prob(actions).sum(-1))
        assert metrics["epoch_goal_reached"] == metrics["epoch_episodes"] == 2
        assert metrics["epoch_cost_free_goals"] == 1 and metrics["epoch_incomplete_steps"] == 6
        assert metrics["example_cost_free_goal"] == {
            "start_step": 2, "end_step": 12, "worker": 1, "stride": 2,
            "actions": np.array(env.envs[1].actions[:6]).tolist(),
        }
        assert agent.stats()["normalizer_count"] == 26
        assert agent.s2c._labels == [9] * 5 + [0, 0, 1, 0, 0, 0, 0, 9, 9, 9]
        np.testing.assert_array_equal(
            np.stack(agent.s2c._states)[:, :3],
            [[1, 1, i] for i in range(1, 6)] + [[0, 1, i] for i in range(10)],
        )
        agent._rollout(env)
    assert agent.stats()["s2c_incomplete_steps"] == 12
    assert sum(agent.stats()["s2c_label_counts"]) == 32  # Cumulative, including evicted samples.
    assert {x[1] for x in agent.s2c._states} == {3}


def test_training_switch_critic_updates_and_frozen_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(crpo, "STEPS_PER_EPOCH", 604)
    torch_state = torch.random.get_rng_state()
    agent = crpo.SRCRPO(seed=7, epochs=2)
    initial = agent.stats()
    assert crpo.SRCRPO(seed=7).stats() == initial
    assert crpo.SRCRPO(seed=8).stats()["actor_sha256"] != initial["actor_sha256"]
    assert initial["actor_std"] == [1, 1] and initial["critic_optimizer_state_entries"] == [0, 0]
    with closing(DummyVecEnv([lambda: _Track(0, 10, (1, 2, 3), timeout=True)])) as env:
        first = agent.train_epoch(env)
        assert first["objective"] == "reward" and first["cost_window_mean"] == first["switch_threshold"] == 3
        assert first["epoch_episodes"] == 60 and first["epoch_goal_reached"] == 0
        assert first["example_cost_free_goal"] is None
        assert first["s2c_updates"] == 1 and first["s2c_skipped_updates"] == 5 and first["s2c_remainder"] == 4
        assert first["s2c_sha256"] != initial["s2c_sha256"] and first["s2c_last_loss"] > 0
        assert first["actor_updates"] == 1 and first["actor_sha256"] != initial["actor_sha256"]
        assert first["critic_updates"] == 50 and all(first["critic_optimizer_state_entries"])
        env.envs[0].violations = (1, 2, 3, 4)
        second = agent.train_epoch(env)
        assert second["objective"] == "cost" and second["cost_window_mean"] == pytest.approx(3.6)
        assert second["cost_window_size"] == 100 and second["mean_episode_cost"] == 4
        assert second["actor_updates"] == 2 and second["cost_updates"] == second["reward_updates"] == 1
        assert second["transitions"] == 1208 and second["s2c_replay_size"] == 1200
        for record in (first, second):
            assert 0 < record["kl"] <= .0005 and record["surrogate_gain"] > 0
            json.dumps(record, allow_nan=False)
        with pytest.raises(RuntimeError):
            agent.train_epoch(env)

    path = tmp_path / "model.pt"
    agent.save(path)
    restored = crpo.SRCRPO.load(path)
    assert restored.stats() == agent.stats() and not restored.s2c._states
    probe = np.arange(259, dtype=np.float32) / 259
    agent.normalizer.eval()
    with torch.no_grad():
        expected = agent.actor.mean(agent._features(probe[None]))[0].clamp(-1, 1).numpy()
    for _ in range(2):
        np.testing.assert_array_equal(restored.predict(probe)[0], expected)
    assert restored.normalizer.count == agent.normalizer.count
    with pytest.raises(RuntimeError):
        restored.train_epoch(None)
    assert torch.equal(torch_state, torch.random.get_rng_state())


def test_unaccepted_step_preserves_actor(monkeypatch):
    monkeypatch.setattr(crpo, "STEPS_PER_EPOCH", 16)
    monkeypatch.setattr(crpo, "SEARCH_STEPS", 0)
    agent = crpo.SRCRPO()
    initial = agent.stats()
    with closing(DummyVecEnv([lambda: _Track(0, 20)])) as env:
        metrics = agent.train_epoch(env)
    assert metrics["epoch_episodes"] == 0 and metrics["s2c_replay_size"] == 0
    assert metrics["line_search_step"] == metrics["actor_updates"] == 0
    assert metrics["actor_sha256"] == initial["actor_sha256"]
    assert metrics["critic_updates"] == 10


def test_logs_first_zero_cost_arrival_only_and_never_changes_training(monkeypatch):
    class _Route(_Track):
        def __init__(self, report):
            super().__init__(0, 6)
            self.report = report

        def step(self, action):
            obs, reward, done, timeout, info = super().step(action)
            info["arrive_dest"] = done and self.report
            info["cost"] = float(self.episode % 4 == 1 and self.t == 2)
            return obs, reward, done, timeout, info

    monkeypatch.setattr(crpo, "STEPS_PER_EPOCH", 20)
    runs = []
    for report in (True, False):
        agent = crpo.SRCRPO(seed=6)
        with closing(DummyVecEnv([lambda: _Route(report)])) as env:
            for epoch in range(2):
                record = agent.train_epoch(env)
                example = json.loads(json.dumps(record, allow_nan=False))["example_cost_free_goal"]
                if report:
                    assert record["epoch_cost_free_goals"] == 2
                    assert (example["start_step"], example["end_step"]) == (epoch * 20 + 7, epoch * 20 + 12)
                    np.testing.assert_array_equal(example["actions"], env.envs[0].actions[epoch * 20 + 6:epoch * 20 + 12])
                else:
                    assert example is None
            runs.append((agent.stats(), env.envs[0].actions))
    assert runs[0][0] == runs[1][0]
    np.testing.assert_array_equal(runs[0][1], runs[1][1])
