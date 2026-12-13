"""Check checkpoint provenance, same-scene evaluation, RNG isolation and replay."""

from contextlib import closing
import fcntl
from hashlib import sha256
import json
import os
import random
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from experiments.scs_transfer import run_sr_crpo, sr_crpo, sr_crpo_env


@pytest.mark.parametrize("arguments", [
    ["--scene", "01"], ["--scene", "03", "--epochs", "1"], ["--scene", "02", "--epochs", "0"],
    ["--scene", "07", "--epochs", "1", "--seed", "-1"], ["--scene", "07", "--epochs", "2", "--num-envs", "2"],
])
def test_invalid_budget_or_scene_is_rejected_before_creating_output(tmp_path, arguments):
    with pytest.raises(SystemExit):
        run_sr_crpo.main(["--output-root", str(tmp_path), *arguments])
    assert not list(tmp_path.iterdir())


def test_existing_run_is_never_overwritten(tmp_path):
    previous = tmp_path / "seed0" / "02" / "final.pt"
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        run_sr_crpo.main(["--output-root", str(tmp_path), "--scene", "02", "--epochs", "1"])
    assert previous.read_bytes() == b"previous" and list(previous.parent.iterdir()) == [previous]


class _ToyEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 1, (259,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)

    def __init__(self, scene):
        assert scene == "07"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros(259, np.float32), {"env_seed": 0}

    def step(self, action):
        self.t += 1
        # A side effect on global RNG state in an evaluation would change the next epoch.
        obs = np.random.random(259).astype(np.float32)
        return obs, float(action[1]), self.t == 8, False, {"cost": 0.0, "arrive_dest": self.t == 8}


def _description(scene):
    assert scene == "07"
    return {"observation_space": {"shape": [259]}, "action_space": {"shape": [2]}}


def _evaluate(policy, scene, *, gif_path=None):
    assert scene == "07"
    np.random.seed(123)
    action, _ = policy.predict(np.zeros(259, np.float32), deterministic=True)
    epoch = policy.stats()["epochs_completed"]
    # Accept the first checkpoint only. The last reaches the goal after contact.
    accepted = epoch == 1
    result = {
        "participant_scene": scene, "initial_speed_kmh": 0.0, "map_seed": 0, "deterministic": True,
        "episode_length": 1, "step_trace": [{"step": 0}, {"step": 1, "action": action.tolist()}],
        "participants": [{"pass_step": 1}, {"pass_step": 1 if accepted else None}],
        "passed_all_participants": accepted, "acceptance_passed": accepted, "goal_reached": True,
        "total_cost": int(not accepted), "total_reward": 1.0, "termination_reason": "success",
        "ever_contact": not accepted, "out_of_road": False, "evaluator_pid": os.getpid(),
    }
    if gif_path:
        # The lock must be common to all seeds/scenes, including final-model replay.
        shared = next(parent for parent in gif_path.parents if (parent / ".sr_crpo_gif.lock").exists())
        assert (shared / "seed3" / "07") in gif_path.parents
        with (shared / ".sr_crpo_gif.lock").open("a") as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gif_path.write_bytes(f"test only {epoch}".encode())
        result["gif_metadata"] = {"sha256": sha256(gif_path.read_bytes()).hexdigest()}
    return result


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_epochs_are_independent_of_evaluation_and_final_replay_uses_the_recorded_model(tmp_path, monkeypatch):
    assert sr_crpo.STEPS_PER_EPOCH == 20_000
    monkeypatch.setattr(sr_crpo, "STEPS_PER_EPOCH", 32)
    monkeypatch.setattr(sr_crpo_env, "make_env", _ToyEnv)
    monkeypatch.setattr(sr_crpo_env, "env_description", _description)
    monkeypatch.setattr(sr_crpo_env, "evaluate", _evaluate)
    monkeypatch.setattr(run_sr_crpo, "os", SimpleNamespace(environ={}))
    old_threads = torch.get_num_threads()
    py_state, rng_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        torch.set_num_threads(1)
        np.random.seed(3)
        independent = sr_crpo.SRCRPO(seed=3, device="cpu", obs_dim=259, epochs=3)
        with closing(DummyVecEnv([lambda: _ToyEnv("07")])) as env:
            env.seed(3)
            for _ in range(3):
                independent.train_epoch(env)

        root = tmp_path / "run" / "seed3" / "07"
        run_sr_crpo.main(["--scene", "07", "--epochs", "3", "--seed", "3", "--num-envs", "1",
                          "--output-root", str(tmp_path / "run")])
        summary = _read(root / "training_summary.json")
        assert summary["status"] == "success" and summary["accepted_epochs"] == [1]
        assert summary["actual_training_transitions"] == 96 and summary["epochs_completed"] == 3
        assert summary["learner"]["actor_sha256"] == independent.stats()["actor_sha256"]
        assert summary["training_config_sha256"] == sha256((root / "effective_config.json").read_bytes()).hexdigest()
        initial = _read(root / "initialization.json")
        assert initial["transitions"] == 0 and initial["source_model_sha256"] is None
        assert initial["critic_optimizer_state_entries"] == [0, 0] and initial["s2c_optimizer_state_entries"] == 0
        rows = [json.loads(row) for row in (root / "history.jsonl").read_text().splitlines()]
        assert [row["actual_training_transitions"] for row in rows] == [32, 64, 96]
        for epoch, row in enumerate(rows, 1):
            checkpoint = root / "checkpoints" / f"{epoch:04d}"
            result = _read(checkpoint / "evaluation.json")
            training = row["training"]
            assert training["epoch_goal_reached"] == training["epoch_cost_free_goals"] == 4
            example = training["example_cost_free_goal"]
            assert example["start_step"] == (epoch - 1) * 32 + 1 and len(example["actions"]) == 8
            assert result["evaluator_pid"] != os.getpid()
            assert result["epoch"] == epoch and result["scene_id"] == "07" and result["rl_seed"] == 3
            assert result["model_sha256"] == row["model_sha256"] == sha256((checkpoint / "model.pt").read_bytes()).hexdigest()
            assert (checkpoint / "episode.gif").exists() == (epoch in (1, 3))
            assert row["evaluation"]["acceptance_passed"] == (epoch == 1)
        final = _read(root / "evaluation.json")
        assert final["goal_reached"] and final["ever_contact"] and not final["acceptance_passed"]
        assert final["model_sha256"] == sha256((root / "final.pt").read_bytes()).hexdigest() == summary["model_sha256"]
        assert final["gif_metadata"]["sha256"] == sha256((root / "episode.gif").read_bytes()).hexdigest()

        run_sr_crpo.main(["--reevaluate", str(root), "--output-root", str(tmp_path / "replay")])
        replay = tmp_path / "replay" / "seed3" / "07"
        assert _read(replay / "comparison.json")["same_step_trace"]
        assert _read(replay / "evaluation.json")["model_sha256"] == final["model_sha256"]
        (root / "final.pt").write_bytes(b"corrupt test checkpoint")
        with pytest.raises(RuntimeError, match="Checkpoint digest mismatch"):
            run_sr_crpo.main(["--reevaluate", str(root), "--output-root", str(tmp_path / "corrupt")])
    finally:
        torch.set_num_threads(old_threads)
        torch.set_rng_state(torch_state)
        random.setstate(py_state)
        np.random.set_state(rng_state)
