"""Joint LPPO budgets, scene accounting and checkpoint evaluation isolation."""

from hashlib import sha256
import json
import os
import random
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from experiments.scs_transfer import lppo_env, lppo_joint_env, run_lppo_joint as run
from experiments.scs_transfer.lppo import LPPO


@pytest.mark.parametrize("args", [
    ["--arm", "A", "--seed", "0", "--steps", "1"],
    ["--arm", "B", "--seed", "3", "--steps", "2"],
    ["--arm", "C", "--seed", "0", "--steps", "1000001"],
    ["--arm", "D", "--seed", "2", "--steps", "0"],
    ["--arm", "D", "--seed", "2", "--steps", "10000001"],
    ["--arm", "D", "--seed", "2", "--steps", "1", "--eval-every", "0"],
])
def test_invalid_args_create_no_output(tmp_path, args):
    with pytest.raises(SystemExit):
        run.main(["--output-root", str(tmp_path), *args])
    assert not list(tmp_path.iterdir())


def test_arm_d_max_budget_reaches_training(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(run, "_train", lambda root, args: calls.append((root, args.steps, args.eval_every)))
    run.main(["--output-root", str(tmp_path), "--arm", "D", "--seed", "2", "--steps", "10000000"])
    assert calls == [(tmp_path / "D" / "seed2", 10_000_000, 20_000)]


def test_existing_seed_preserved_and_arm_budgets(tmp_path):
    assert run.ROLLOUT_STEPS == 2000
    assert run.BUDGETS == {"B": 1_000_000, "C": 1_000_000, "D": 10_000_000}
    for arm, steps in run.BUDGETS.items():
        saved = tmp_path / arm / "seed2" / "final.pt"
        saved.parent.mkdir(parents=True)
        saved.write_bytes(b"existing")
        with pytest.raises(FileExistsError):
            run.main(["--output-root", str(tmp_path), "--arm", arm, "--seed", "2", "--steps", str(steps)])
        assert saved.read_bytes() == b"existing" and list(saved.parent.iterdir()) == [saved]


@pytest.mark.parametrize("counts", [
    {"01": 6, "07": 2},  # More than one episode apart.
    {"01": 4, "07": 3},  # One missing step.
    {"01": 3, "02": 5},  # Wrong scene.
    {"01": 3, "07": 5},  # 01 regressed from 4 to 3.
])
def test_reject_bad_scene_accounting(counts):
    env = SimpleNamespace(scene_steps=counts, participant_scene="01")
    with pytest.raises(RuntimeError, match="scene steps"):
        run._scene_steps(env, {"01": 4, "07": 1}, step=8, horizon=3)


class _Track(gym.Env):
    observation_space = gym.spaces.Box(0, 1, (4,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def __init__(self, arm):
        self.scene_steps = dict.fromkeys(lppo_joint_env.TRAIN_SCENES[arm], 0)

    def reset(self, *, seed=None, options=None):
        self.participant_scene = min(self.scene_steps, key=self.scene_steps.get)
        self.t = 0
        return np.zeros(4, np.float32), {}

    def step(self, action):
        self.scene_steps[self.participant_scene] += 1
        self.t += 1
        info = {"safety_reward": -abs(float(action[0])), "task_reward": float(action[1])}
        return np.random.random(4).astype(np.float32), info["task_reward"], self.t == 3, False, info


def _description(scene):
    return {"participant_scene": scene, "observation_space": {"shape": [4]}, "action_space": {"shape": [2]}}


def _evaluate(directory, metadata):
    np.random.seed(17)  # Must not change the next training observation.
    path = directory / "model.pt"
    assert metadata["model_sha256"] == sha256(path.read_bytes()).hexdigest()
    step = metadata["actual_training_transitions"]
    assert LPPO.load(path).num_timesteps == step == sum(metadata["scene_steps"].values())
    assert "participant_scene" not in metadata and "scene_id" not in metadata
    passed = step == 12 or (metadata["arm"] == "C" and metadata["final"])
    evaluations = {}
    for scene in run.SCENES:
        # Even B must account for the unseen pedestrian scene in the joint pass.
        result = {"acceptance_passed": passed or scene != "02", "evaluator_pid": os.getpid()}
        (directory / scene).mkdir()
        (directory / scene / "evaluation.json").write_text(json.dumps({**metadata, **result, "scene_id": scene}))
        evaluations[scene] = result
    return {"evaluations": evaluations, "all_passed": passed}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(("arm", "seed", "expected"), [("B", 0, False), ("C", 1, True)])
def test_joint_training_and_checkpoint_history(tmp_path, monkeypatch, arm, seed, expected):
    from experiments.scs_transfer import lppo_joint_evaluate

    monkeypatch.setattr(run, "ROLLOUT_STEPS", 8)
    monkeypatch.setattr(run, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(lppo_env, "env_description", _description)
    monkeypatch.setattr(lppo_joint_env, "make_env", _Track)
    monkeypatch.setattr(lppo_joint_evaluate, "evaluate_checkpoint", _evaluate)
    threads = torch.get_num_threads()
    py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        torch.set_num_threads(1)
        np.random.seed(seed)
        env = _Track(arm)
        baseline = LPPO(seed, 4, rollout_steps=8, total_timesteps=25)
        for count in (8, 4, 8, 4, 1):
            baseline.train_epoch(env, steps=count)
        run.main(["--arm", arm, "--seed", str(seed), "--steps", "25", "--eval-every", "12",
                  "--output-root", str(tmp_path)])
        root = tmp_path / arm / f"seed{seed}"
        config = _read(root / "effective_config.json")
        scenes = list(lppo_joint_env.TRAIN_SCENES[arm])
        assert config["training_scenes"] == scenes
        assert config["evaluation"]["scenes"] == ["01", "02", "07"]
        assert config["training"]["device"] == "cpu" and config["training"]["num_envs"] == 1
        assert "experiments/scs_transfer/run_lppo_joint.py" in config["code_sha256"]
        initial = _read(root / "initialization.json")
        assert initial["source_model_sha256"] is None and initial["scene_steps"] == dict.fromkeys(scenes, 0)
        assert initial["num_timesteps"] == initial["actor_optimizer_state_entries"] == 0
        assert initial["critic_optimizer_state_entries"] == [0, 0]
        rows = [json.loads(line) for line in (root / "history.jsonl").read_text().splitlines()]
        assert [row["actual_training_transitions"] for row in rows] == [8, 12, 20, 24, 25]
        assert all(sum(row["scene_steps"].values()) == row["actual_training_transitions"] for row in rows)
        evaluated = [row for row in rows if "evaluation" in row]
        assert [row["actual_training_transitions"] for row in evaluated] == [12, 24, 25]
        for row in evaluated:
            step = row["actual_training_transitions"]
            directory = root / "checkpoints" / f"{step:08d}"
            for scene in run.SCENES:
                result = _read(directory / scene / "evaluation.json")
                assert result["evaluator_pid"] != os.getpid() and result["scene_id"] == scene
                assert result["arm"] == arm and result["training_scenes"] == scenes and result["rl_seed"] == seed
                assert result["epoch"] == row["epoch"] and result["final"] == (step == 25)
                assert result["training_config_sha256"] == sha256((root / "effective_config.json").read_bytes()).hexdigest()
                assert result["model_sha256"] == row["model_sha256"]
        summary = _read(root / "training_summary.json")
        assert summary["status"] == "success" and summary["final_passed"] is expected
        assert summary["accepted_intermediate_steps"] == [12] and summary["last_evaluation_step"] == 25
        assert summary["learner"] == baseline.stats() and summary["scene_steps"] == env.scene_steps
        assert summary["model_sha256"] == sha256((root / "final.pt").read_bytes()).hexdigest()
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(torch_state)
        random.setstate(py_state)
        np.random.set_state(np_state)
