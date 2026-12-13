"""LPPO run isolation, exact budgets and checkpoint provenance."""

from hashlib import sha256
import json
import os
import random
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from experiments.scs_transfer import lppo_env, run_lppo
from experiments.scs_transfer.lppo import LPPO


@pytest.mark.parametrize("args", [
    ["--scene", "01"], ["--scene", "03", "--steps", "2"], ["--scene", "07", "--steps", "0"],
    ["--scene", "01", "--steps", "5", "--eval-every", "0"], ["--scene", "02", "--steps", "1", "--seed", "-1"],
])
def test_invalid_scene_seed_or_budget_does_not_create_output(tmp_path, args):
    with pytest.raises(SystemExit):
        run_lppo.main(["--output-root", str(tmp_path), *args])
    assert not list(tmp_path.iterdir())


def test_existing_run_is_preserved(tmp_path):
    saved = tmp_path / "seed0" / "02" / "final.pt"
    saved.parent.mkdir(parents=True)
    saved.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        run_lppo.main(["--output-root", str(tmp_path), "--scene", "02", "--steps", "5"])
    assert saved.read_bytes() == b"existing" and list(saved.parent.iterdir()) == [saved]


class _ToyEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 1, shape=(4,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)

    def __init__(self, scene):
        assert scene == "07"

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return np.zeros(4, np.float32), {"env_seed": 0}

    def step(self, action):
        self.t += 1
        obs = np.random.random(4).astype(np.float32)
        return obs, float(action[1]), self.t == 7, False, {
            "safety_reward": -abs(float(action[0])), "task_reward": float(action[1]),
        }


def _description(scene):
    assert scene == "07"
    return {"observation_space": {"shape": [4]}, "action_space": {"shape": [2]}}


def _evaluate(policy, scene, *, gif_path=None):
    assert scene == "07"
    # This must not affect NumPy draws in the training process.
    np.random.seed(42)
    action, _ = policy.predict(np.ones(4, np.float32), deterministic=True)
    accepted = policy.num_timesteps == 16
    result = {
        "participant_scene": scene, "map_seed": 0, "initial_speed_kmh": 0.0, "deterministic": True,
        "episode_length": 1, "step_trace": [{"step": 0}, {"step": 1, "action": action.tolist()}],
        "participants": [{"pass_step": 1}, {"pass_step": 1 if accepted else None}],
        "passed_all_participants": accepted, "acceptance_passed": accepted, "goal_reached": accepted,
        "total_task_reward": 1.0, "total_safety_reward": -1.0, "total_cost": int(not accepted),
        "ever_contact": not accepted, "out_of_road": False, "evaluator_pid": os.getpid(),
        "termination_reason": "success" if accepted else "crash_vehicle",
    }
    if gif_path:
        gif_path.write_bytes(f"test only {policy.num_timesteps}".encode())
        result["gif_metadata"] = {"sha256": sha256(gif_path.read_bytes()).hexdigest()}
    return result


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_training_rng_evaluation_isolation_and_partial_final_rollout(tmp_path, monkeypatch):
    assert run_lppo.ROLLOUT_STEPS == 2_000
    monkeypatch.setattr(run_lppo, "ROLLOUT_STEPS", 8)
    monkeypatch.setattr(run_lppo, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(lppo_env, "make_env", _ToyEnv)
    monkeypatch.setattr(lppo_env, "env_description", _description)
    monkeypatch.setattr(lppo_env, "evaluate", _evaluate)
    old_threads = torch.get_num_threads()
    py_state, rng_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        torch.set_num_threads(1)
        np.random.seed(3)
        independent = LPPO(seed=3, obs_dim=4, rollout_steps=8, total_timesteps=33)
        env = _ToyEnv("07")
        for _ in range(5):
            independent.train_epoch(env)

        run_lppo.main(["--scene", "07", "--seed", "3", "--steps", "33", "--eval-every", "16",
                       "--output-root", str(tmp_path)])
        root = tmp_path / "seed3" / "07"
        summary = _read(root / "training_summary.json")
        assert summary["status"] == "success" and not summary["final_passed"]
        assert summary["actual_training_transitions"] == 33 and summary["accepted_intermediate_steps"] == [16]
        assert summary["learner"]["actor_sha256"] == independent.stats()["actor_sha256"]
        assert summary["training_config_sha256"] == sha256((root / "effective_config.json").read_bytes()).hexdigest()
        initial = _read(root / "initialization.json")
        assert initial["source_model_sha256"] is None and initial["actor_optimizer_state_entries"] == 0
        assert initial["critic_optimizer_state_entries"] == [0, 0] and initial["num_timesteps"] == 0
        rows = [json.loads(line) for line in (root / "history.jsonl").read_text().splitlines()]
        assert [row["actual_training_transitions"] for row in rows] == [8, 16, 24, 32, 33]
        evaluated = [row for row in rows if "evaluation" in row]
        assert [row["actual_training_transitions"] for row in evaluated] == [16, 32, 33]
        for row in evaluated:
            step = row["actual_training_transitions"]
            checkpoint = root / "checkpoints" / f"{step:08d}"
            result = _read(checkpoint / "evaluation.json")
            assert result["evaluator_pid"] != os.getpid()
            assert result["actual_training_transitions"] == step and result["scene_id"] == "07"
            assert result["rl_seed"] == 3 and result["evaluation_rl_seed"] == 0
            assert result["model_sha256"] == row["model_sha256"] == sha256((checkpoint / "model.pt").read_bytes()).hexdigest()
            assert (checkpoint / "episode.gif").exists() == (step in (16, 33))
            assert result["acceptance_passed"] == (step == 16)
        final = _read(root / "evaluation.json")
        assert final["ever_contact"] and not final["acceptance_passed"] and final["final"]
        assert final["model_sha256"] == summary["model_sha256"] == sha256((root / "final.pt").read_bytes()).hexdigest()
        assert final["gif_metadata"]["sha256"] == sha256((root / "episode.gif").read_bytes()).hexdigest()
    finally:
        torch.set_num_threads(old_threads)
        torch.set_rng_state(torch_state)
        random.setstate(py_state)
        np.random.set_state(rng_state)
