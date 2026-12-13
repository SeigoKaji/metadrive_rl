"""Check S2C timing, worker isolation and the paired PPO initialization."""

from contextlib import closing
import json

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from experiments.scs_transfer.safety_cost import COST_COMPONENTS
from experiments.scs_transfer.srpl import (
    N_BINS, S2CPredictor, SRPLVecEnv, describe, episode_labels, initialize_augmented_policy,
)


class CounterEnv(gym.Env):
    """A worker whose raw state identifies the worker, episode and action index."""

    def __init__(self, worker, length, violation=None):
        self.observation_space = gym.spaces.Box(0, 10_000, (310,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        self.worker, self.length, self.violation = worker, length, violation
        self.episode = 0

    def obs(self):
        x = np.zeros(310, dtype=np.float32)
        x[:3] = self.worker, self.episode, self.t
        return x

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        self.t = 0
        return self.obs(), {"episode": self.episode}

    def step(self, action):
        self.t += 1
        end = self.t == self.length
        info = {name: end and name == self.violation for name in COST_COMPONENTS}
        return self.obs(), float(self.t), end and self.violation is not None, end and self.violation is None, info


def _step(env):
    return env.step(np.zeros((env.num_envs, 2), dtype=np.float32))


def test_count_actions_to_next_violation_including_the_current_one():
    labels = episode_labels([False] * 41 + [True])
    for distance in range(1, 43):
        assert labels[-distance] == min(9, (distance - 1) // 4)
    assert episode_labels([False] * 10) == [9] * 10
    assert episode_labels([True] + [False] * 4 + [True, False]) == [0, 1, 0, 0, 0, 0, 9]


@pytest.mark.parametrize("flag", COST_COMPONENTS)
def test_terminal_states_resets_and_labels_are_local_to_each_worker(flag):
    raw = DummyVecEnv([lambda: CounterEnv(0, 5, flag), lambda: CounterEnv(1, 3)])
    with closing(SRPLVecEnv(raw)) as env:
        out = env.reset()
        assert out.shape == (2, 320) and env.observation_space.contains(out[0])
        np.testing.assert_allclose(out[:, -N_BINS:].sum(axis=1), 1.0, atol=1e-6)
        predictor = env.predictor
        for t in (1, 2):
            out, rewards, done, _ = _step(env)
            np.testing.assert_array_equal(rewards, [t, t])
            assert not done.any() and predictor.stats()["replay_size"] == 0

        out, _, done, infos = _step(env)
        assert done.tolist() == [False, True] and infos[1]["TimeLimit.truncated"]
        np.testing.assert_array_equal(out[:, :3], [[0, 1, 3], [1, 2, 0]])
        assert env.reset_infos[1] == {"episode": 2}
        terminal = infos[1]["terminal_observation"]
        assert terminal.shape == (320,)
        np.testing.assert_array_equal(terminal[:3], [1, 1, 3])
        np.testing.assert_array_equal(terminal, predictor.augment(terminal[:310]))
        assert predictor._labels == [9, 9, 9]

        _step(env)
        out, _, done, infos = _step(env)
        assert done.tolist() == [True, False] and infos[0][flag]
        np.testing.assert_array_equal(out[:, :3], [[0, 2, 0], [1, 2, 2]])
        np.testing.assert_array_equal(infos[0]["terminal_observation"][:3], [0, 1, 5])
        assert predictor._labels == [9] * 3 + [1, 0, 0, 0, 0]
        # Replay holds pre-action observations, never the terminal poses.
        np.testing.assert_array_equal(np.stack(predictor._states)[:, :3],
                                      [[1, 1, i] for i in range(3)] + [[0, 1, i] for i in range(5)])
        assert predictor.stats()["unsafe_steps"] == 1
        assert predictor.stats()["unfinished_steps"] == 2
        env.reset()
        for _ in range(3):
            _step(env)
        assert predictor.stats()["discarded_by_reset"] == 2
        assert predictor.stats()["replay_size"] == 11
        assert predictor.stats()["unfinished_steps"] == 3
        assert predictor._labels[-3:] == [9] * 3


def test_updates_count_transitions_across_workers_and_checkpoint_is_frozen(tmp_path):
    raw = DummyVecEnv([lambda i=i: CounterEnv(i, 100) for i in range(3)])
    torch_state = torch.random.get_rng_state()
    numpy_state = np.random.get_state()
    with closing(SRPLVecEnv(raw, seed=42)) as env:
        predictor = env.predictor
        first = env.reset()
        for _ in range(199):
            _step(env)
        assert predictor.stats()["updates"] == 0
        assert predictor.stats()["skipped_updates"] == 5
        assert predictor.stats()["replay_size"] == 300
        terminal_state = np.zeros(310, dtype=np.float32)
        terminal_state[:3] = (0, 2, 100)
        before = predictor.augment(terminal_state)
        out, _, _, info = _step(env)
        np.testing.assert_array_equal(info[0]["terminal_observation"], before)
        assert not np.array_equal(predictor.augment(terminal_state), before)
        np.testing.assert_array_equal(out, predictor.augment(out[:, :310]))
        for _ in range(34):
            _step(env)
        stats = predictor.stats()
        assert stats["transitions"] == 702 and stats["remainder_transitions"] == 2
        assert stats["updates"] == 2 and stats["skipped_updates"] == 5
        assert stats["label_counts"] == [0] * 9 + [600]
        assert stats["unfinished_steps"] == 102 and stats["last_loss"] > 0
        json.dumps({"config": describe(), "stats": stats}, allow_nan=False)
        path = tmp_path / "s2c.pt"
        predictor.save(path)
        restored = S2CPredictor.load(path)
        assert not restored.model.training and all(not p.requires_grad for p in restored.model.parameters())
        assert restored.stats() == stats
        assert not restored._states
        for x in (first[0, :310], first[:, :310]):
            np.testing.assert_array_equal(restored.augment(x), predictor.augment(x))
        with pytest.raises(ValueError, match="310"):
            restored.augment(first)
    assert torch.equal(torch_state, torch.random.get_rng_state())
    now = np.random.get_state()
    assert numpy_state[0] == now[0] and numpy_state[2:] == now[2:]
    np.testing.assert_array_equal(numpy_state[1], now[1])


def test_augmented_ppo_matches_base_outputs_and_can_train_through_timeouts():
    with closing(DummyVecEnv([lambda: CounterEnv(0, 3)])) as raw:
        env = SRPLVecEnv(raw)
        kwargs = dict(device="cpu", n_steps=8, batch_size=8, n_epochs=1, seed=3)
        base = PPO("MlpPolicy", raw, **kwargs).policy
        model = PPO("MlpPolicy", env, **kwargs)
        initialize_augmented_policy(base, model.policy)
        assert not model.policy.optimizer.state
        for key, param in model.policy.state_dict().items():
            original = base.state_dict()[key]
            if key in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
                assert torch.equal(param[:, :310], original)
                assert torch.count_nonzero(param[:, 310:]) == 0
            else:
                assert torch.equal(param, original)
        x = torch.linspace(0, 1, 3 * 310).reshape(3, 310)
        extended = torch.from_numpy(env.predictor.augment(x.numpy()))
        with torch.no_grad():
            for a, b in zip(base(x, deterministic=True), model.policy(extended, deterministic=True), strict=True):
                torch.testing.assert_close(a, b)
        model.learn(8)
        assert model.num_timesteps == env.predictor.stats()["transitions"] == 8
        assert env.predictor.stats()["completed_episodes"] == 2
        assert torch.count_nonzero(model.policy.mlp_extractor.policy_net[0].weight[:, 310:]) > 0
