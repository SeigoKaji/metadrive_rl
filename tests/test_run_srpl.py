"""Check trial-D settings, independent initialization and policy/predictor checkpoint pairs."""

import argparse
from hashlib import sha256
import json
import tomllib

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from configs.experiment_config import load_experiment_config
from experiments.scs_transfer import run_srpl
from experiments.scs_transfer.safety_cost import COST_COMPONENTS
from experiments.scs_transfer.srpl import S2CPredictor
from experiments.scs_transfer.train_sac_lag import stage_environment


@pytest.mark.parametrize("scene", ["01", "02", "07"])
def test_default_cli_preserves_original_trial_d_and_full_rollout_budget(scene):
    expected, options = stage_environment(1, scene)
    plan = run_srpl.PLAN
    assert (plan.num_envs, plan.n_steps, run_srpl.DEFAULT_ROLLOUTS, plan.device) == (32, 1024, 19, "cuda")
    assert run_srpl._profile(scene, 32, 1024, 19, "cuda") == (expected, options)
    assert tomllib.loads(expected.decode())["training"]["total_timesteps"] == 600000
    assert plan.checkpoints(False)[-1] == 622592
    short, short_options = run_srpl._profile(scene, 2, 128, 3, "cpu")
    settings = tomllib.loads(expected.decode())
    settings["training"].update(num_envs=2, n_steps=128, total_timesteps=768, device="cpu")
    assert tomllib.loads(short.decode()) == settings and short_options == options


def test_existing_output_is_never_reused(tmp_path):
    previous = tmp_path / "srpl" / "01" / "s2c.pt"
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        run_srpl.main(["--scene", "01", "--arm", "srpl", "--output-root", str(tmp_path)])
    assert previous.read_bytes() == b"previous" and list(previous.parent.iterdir()) == [previous]


class _Worker(gym.Env):
    """One unfinished rollout stream. The real simulator is covered separately."""

    observation_space = gym.spaces.Box(0, 1, (310,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(310, dtype=np.float32), {"env_seed": 0}

    def step(self, action):
        info = {
            "env_seed": 0, **dict.fromkeys(COST_COMPONENTS, False),
            "scs_transfer": {"turn_footprint": False, "in_target_lane": True, "rewards": {"heading": 0.0}},
        }
        return np.zeros(310, dtype=np.float32), 0.0, False, False, info


def test_runner_keeps_initial_weights_and_saves_matching_predictor_for_every_rollout(tmp_path, monkeypatch):
    from experiments.scs_transfer import environment, train

    args = argparse.Namespace(scene="01", arm="srpl", num_envs=1, n_steps=256, rollouts=2, device="cpu")
    content, options = run_srpl._profile(args.scene, args.num_envs, args.n_steps, args.rollouts, args.device)
    root = tmp_path / args.arm / args.scene
    root.mkdir(parents=True)
    profile = root / "input_profile.toml"
    profile.write_bytes(content)
    selection = load_experiment_config(profile, allow_continuous_actions=True)
    monkeypatch.setattr(environment, "base_selection", lambda: selection)
    monkeypatch.setattr(train, "base_selection", lambda: selection)
    monkeypatch.setattr(train, "_training_env", lambda *a, **kw: _Worker())
    monkeypatch.setattr(train, "SubprocVecEnv", lambda factories, start_method: DummyVecEnv(factories))
    original_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        run = run_srpl._train(root, args, options)
        summary = json.loads(run.summary_path.read_text())
        init = json.loads((root / "initialization.json").read_text())
        assert init["timesteps"] == init["optimizer_state_entries"] == init["predictor"]["transitions"] == 0
        assert init["source_model_sha256"] is None
        assert summary["gradient_updates"] == 10 and summary["checkpoints"] == [256, 512]
        for step in summary["checkpoints"]:
            path = run.checkpoints / f"{step:08d}"
            receipt = json.loads(path.with_suffix(".json").read_text())
            assert receipt["model_sha256"] == sha256(path.with_suffix(".zip").read_bytes()).hexdigest()
            assert receipt["predictor_sha256"] == sha256(path.with_suffix(".s2c.pt").read_bytes()).hexdigest()
            assert receipt["predictor"]["transitions"] == step
        assert summary["predictor_sha256"] == sha256((root / "s2c.pt").read_bytes()).hexdigest()
        model = PPO.load(run.final_model, device="cpu")
        predictor = S2CPredictor.load(root / "s2c.pt")
        assert predictor.stats()["transitions"] == model.num_timesteps == 512
        policy = run_srpl._FrozenPolicy(model, predictor)
        observation = np.zeros(310, dtype=np.float32)
        action, _ = policy.predict(observation, deterministic=True)
        assert action.shape == (2,)
        np.testing.assert_array_equal(policy.predictions[0], predictor.augment(observation)[310:])
        assert predictor.stats() == summary["predictor"]
    finally:
        torch.set_num_threads(original_threads)
