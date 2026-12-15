"""Regression checks for the optional author fork and group-specific evaluation."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from experiments.scs_transfer import lppo_author, run_lppo_author as runner


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("args", [
    ["--group", "D", "--seed", "0", "--steps", "10"],
    ["--group", "A", "--seed", "0", "--steps", "1000000", "--smoke"],
    ["--group", "A", "--seed", "3", "--smoke"], ["--group", "E", "--seed", "0", "--smoke"],
    ["--group", "B", "--seed", "1"],
])
def test_invalid_run_does_not_create_output(tmp_path, args):
    with pytest.raises(SystemExit):
        runner.main(["--output-root", str(tmp_path), *args])
    assert not list(tmp_path.iterdir())


def test_wrong_fork_is_rejected_before_run_creation(tmp_path, monkeypatch):
    fake = tmp_path / "stable_baselines3" / "__init__.py"
    fake.parent.mkdir()
    fake.write_text("raise AssertionError('wrong package imported')", encoding="utf-8")
    monkeypatch.setattr(lppo_author, "find_spec", lambda _: SimpleNamespace(origin=str(fake)))
    with pytest.raises(RuntimeError, match=lppo_author.AUTHOR_COMMIT):
        runner.main(["--group", "D", "--seed", "1", "--smoke", "--output-root", str(tmp_path)])
    assert not (tmp_path / "D").exists()


def test_independent_budget_directories_and_no_overwrite(tmp_path, monkeypatch):
    assert runner.EVAL_EVERY == 20_000 and lppo_author.ROLLOUT_STEPS == 2_000
    assert [total // runner.EVAL_EVERY for total in runner.BUDGETS] == [50, 500]
    assert lppo_author.tolerance(0.9) == pytest.approx(0.0045)
    monkeypatch.setattr(lppo_author, "check_source", lambda: None)
    monkeypatch.setattr(runner, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    runs = []
    monkeypatch.setattr(runner, "_train", lambda root, args: runs.append((root, args.steps, args.record_gif)))
    base = ["--group", "A", "--seed", "2", "--output-root", str(tmp_path)]
    for budget in runner.BUDGETS:
        runner.main([*base, "--steps", str(budget)])
    assert runs == [(tmp_path / "A" / str(b) / "seed2", b, True) for b in runner.BUDGETS]
    existing = runs[0][0] / "final.zip"
    existing.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        runner.main([*base, "--steps", "1000000"])
    assert existing.read_bytes() == b"existing" and len(runs) == 2


@pytest.mark.parametrize(("group", "expected"), [
    ("A", ("01", "02", "07")),
    ("B", ("C-1", "C-5", "C-10")),
    ("C", ("X-R", "X-L")),
    ("D", ("01", "02", "07", "C-1", "C-5", "C-10", "X-R", "X-L")),
])
@pytest.mark.parametrize("record", [False, True])
def test_standard_evaluator_per_group_and_digest_guard(tmp_path, monkeypatch, group, expected, record):
    import evaluate
    from experiments.scs_transfer.lppo_scenes import GROUPS

    calls = []
    path = tmp_path / "checkpoints" / "00020000" / "model.zip"
    model = SimpleNamespace(
        num_timesteps=20_000, save=lambda target: target.write_bytes(b"policy"),
        training_context={"group": group, "training_scenes": list(GROUPS[group])},
    )
    monkeypatch.setattr(lppo_author, "describe", lambda _: {})
    config = runner._config(model, runner.EVAL_EVERY, record)
    assert config["evaluation"]["scenes"] == list(expected)
    assert tuple(config["scene_specs"]) == expected

    def evaluate_main(argv):
        args = evaluate.parse_args(argv)
        scene = args.lppo_scene
        assert args.model == path and args.seed == 0 and args.device == "cpu"
        assert args.deterministic and args.record_gif is record
        assert args.lppo_output_dir == path.parent / scene
        args.lppo_output_dir.mkdir()
        calls.append(scene)
        result = {
            "evaluation_status": "success", "model": {"sha256": sha256(b"policy").hexdigest()},
            "scene_id": scene, "rl_seed": 0, "deterministic": True,
            "episodes": [{"scene_id": scene, "acceptance_passed": scene != "X-L"}],
            "gif": {"status": "success" if record else "not_requested"},
        }
        (args.lppo_output_dir / "evaluation.json").write_text(json.dumps(result), encoding="utf-8")
        return 0

    monkeypatch.setattr(evaluate, "main", evaluate_main)
    with ThreadPoolExecutor(max_workers=1) as evaluator:
        result = runner._checkpoint(tmp_path, model, evaluator, final=record, record=record)
    assert result["acceptance_passed"] == {scene: scene != "X-L" for scene in expected}
    assert result["all_passed"] is ("X-L" not in expected)
    assert result["gif_status"] == dict.fromkeys(expected, "success" if record else "not_requested")
    assert tuple(calls) == expected
    path = tmp_path / "other" / "model.zip"
    path.parent.mkdir()
    with pytest.raises(RuntimeError, match="Unexpected evaluation result"):
        runner._evaluate(path, "different", record, expected)


@pytest.mark.parametrize("field", ["acceptance_passed", "gif_status"])
@pytest.mark.parametrize("unexpected", [(), ("X-R",), ("X-R", "X-L", "07")])
def test_checkpoint_rejects_missing_or_extra_scenes(tmp_path, monkeypatch, field, unexpected):
    scenes = ["X-R", "X-L"]
    model = SimpleNamespace(
        num_timesteps=20_000, save=lambda path: path.write_bytes(b"policy"),
        training_context={"group": "C", "training_scenes": scenes},
    )
    results = {"acceptance_passed": dict.fromkeys(scenes, True), "gif_status": dict.fromkeys(scenes, "success")}
    results[field] = dict.fromkeys(unexpected, True if field == "acceptance_passed" else "success")
    monkeypatch.setattr(runner, "_evaluate", lambda *args: results)
    with ThreadPoolExecutor(max_workers=1) as evaluator, pytest.raises(RuntimeError, match="exactly"):
        runner._checkpoint(tmp_path, model, evaluator, final=True, record=True)
    assert not (tmp_path / "final.zip").exists()


class _Dummy(gym.Env):
    observation_space = gym.spaces.Box(0, 1, (296,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)

    def __init__(self, group):
        assert group == "A"
        self.scene_steps = dict.fromkeys(("01", "02", "07"), 0)

    def reset(self, *, seed=None, options=None):
        self.t = 0
        self.scene = min(self.scene_steps, key=self.scene_steps.__getitem__)
        return np.zeros(296, np.float32), {}

    def step(self, action):
        self.t += 1
        self.scene_steps[self.scene] += 1
        obs = np.random.random(296).astype(np.float32)
        return obs, np.array([-abs(action[0]), action[1]], np.float32), False, self.t == 3, {}


def _probe_evaluator(path: Path, digest: str, record: bool, scenes: tuple[str, ...]):
    assert scenes == ("01", "02", "07")
    assert sha256(path.read_bytes()).hexdigest() == digest
    # Both load() and this deliberate reseed must stay local to the evaluator process.
    model = lppo_author.load_model(path)
    assert model._n_updates == model.num_timesteps // 8 * 10
    assert record == (model.num_timesteps == 16)
    np.random.seed(1234)
    (path.parent / "evaluator_pid").write_text(str(os.getpid()), encoding="utf-8")
    gif_status = dict.fromkeys(scenes, "success" if record else "not_requested")
    if record:
        gif_status["07"] = "failed"
    return {"acceptance_passed": dict.fromkeys(scenes, False), "gif_status": gif_status}


def test_native_training_roundtrip_and_post_update_evaluation(tmp_path, monkeypatch):
    pytest.importorskip("stable_baselines3.lppo", reason="Select the pinned author fork via PYTHONPATH")
    from stable_baselines3.common.buffers import MoRolloutBuffer
    from stable_baselines3.common.vec_env import MoDummyVecEnv
    from stable_baselines3.lppo import LPPO
    from experiments.scs_transfer import lppo_scenes

    monkeypatch.setattr(lppo_scenes, "make_training_env", _Dummy)
    monkeypatch.setattr(runner, "_evaluate", _probe_evaluator)
    monkeypatch.setattr(runner, "os", SimpleNamespace(environ={}))
    previous = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        production = lppo_author.make_model(_Dummy("A"), 1)
        assert isinstance(production, LPPO) and isinstance(production.rollout_buffer, MoRolloutBuffer)
        assert isinstance(production.get_env(), MoDummyVecEnv) and production.n_envs == 1
        assert (production.n_steps, production.batch_size, production.n_epochs) == (2_000, 125, 10)
        assert production.normalize_advantage and not production.normalize_advantage_per_objective
        assert not production.policy.separate_critics and production.policy.value_net.out_features == 2

        reference = lppo_author.make_model(_Dummy("A"), 1, smoke=True)
        initial_head = reference.policy.value_net.weight.detach().clone()
        reference.learn(total_timesteps=16)
        assert not torch.equal(initial_head, reference.policy.value_net.weight)
        runner.main(["--group", "A", "--seed", "1", "--smoke", "--output-root", str(tmp_path)])
        root = tmp_path / "A" / "smoke" / "seed1"
        assert _read(root / "initialization.json")["source_model_sha256"] is None
        config = _read(root / "effective_config.json")
        assert config["evaluation"]["scenes"] == config["training_scenes"] == ["01", "02", "07"]
        assert set(config["scene_specs"]) == {"01", "02", "07"}
        assert config["lppo"]["beta"] == [4, 1] and config["lppo"]["eta"] == [0.001]
        assert config["lppo"]["commit"] == lppo_author.AUTHOR_COMMIT
        assert "experiments/scs_transfer/lppo_metrics.py" in config["code_sha256"]
        assert config["runtime_versions"]["stable_baselines3"] == "2.6.0a1"
        rows = [json.loads(line) for line in (root / "history.jsonl").read_text().splitlines()]
        assert [row["actual_training_transitions"] for row in rows] == [8, 16]
        assert [row["training"]["train_mo/tolerance"] for row in rows] == [0.0025, 0.0]
        assert [row["training"]["train/n_updates"] for row in rows] == [10, 20]
        for row in rows:
            assert set(row["acceptance_passed"]) == set(row["gif_status"]) == {"01", "02", "07"}
            assert not row["all_passed"]
            directory = root / "checkpoints" / f"{row['actual_training_transitions']:08d}"
            assert int((directory / "evaluator_pid").read_text()) != os.getpid()
            assert row["model_sha256"] == sha256((directory / "model.zip").read_bytes()).hexdigest()
        summary = _read(root / "training_summary.json")
        assert summary["status"] == "success" and not summary["final_passed"]
        assert summary["gif_retry_scenes"] == ["07"]
        assert summary["last_evaluation"]["acceptance_passed"] == rows[-1]["acceptance_passed"]
        assert summary["last_evaluation"]["gif_status"] == rows[-1]["gif_status"]
        assert summary["model_sha256"] == rows[-1]["model_sha256"]
        assert summary["model_sha256"] == sha256((root / "final.zip").read_bytes()).hexdigest()
        restored = lppo_author.load_model(root / "final.zip")
        assert len(restored.recent_losses[0]) == 2
        assert restored.policy.actor_optimizer.param_groups[0]["lr"] == 3e-4
        assert restored.policy.critic_optimizer.param_groups[0]["lr"] == 1e-3
        assert restored.policy.actor_optimizer.state and restored.policy.critic_optimizer.state
        for key, tensor in reference.policy.state_dict().items():
            assert torch.equal(restored.policy.state_dict()[key], tensor)
        obs = np.ones(296, np.float32)
        np.testing.assert_array_equal(restored.predict(obs, deterministic=True)[0],
                                      reference.predict(obs, deterministic=True)[0])
    finally:
        random.setstate(previous[0])
        np.random.set_state(previous[1])
        torch.set_rng_state(previous[2])
        torch.set_num_threads(previous[3])
