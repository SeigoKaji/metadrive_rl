"""Three-scene LPPO evaluation, baseline provenance and verified GIF replays."""

from hashlib import sha256
import json
import random
import shutil
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from experiments.scs_transfer import lppo_env, lppo_joint_evaluate as joint
from experiments.scs_transfer.lppo import LPPO


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _json(path, payload):
    path.write_text(json.dumps(payload))


def _read(path):
    return json.loads(path.read_bytes())


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setattr(joint, "os", SimpleNamespace(environ={}))
    threads = torch.get_num_threads()
    py, np_state, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(threads)
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu)


def _model(directory, epoch=1):
    directory.mkdir(parents=True)
    policy = LPPO(seed=1, obs_dim=296, rollout_steps=2000, total_timesteps=4000)
    # Synthetic progress counters. No policy training is needed for replay tests.
    policy.num_timesteps = epoch * 2000
    policy.epochs_completed = epoch
    policy.save(directory / "model.pt")
    return policy


def _fake_drive(policy, scene, *, gif_path=None):
    ok = scene != "07" or policy.epochs_completed == 1
    participants = [{
        "distance_from_spawn_m": x, "lane_index": ["s", "t", i],
        "rear_s_m": 5 + x - 2, "front_s_m": 5 + x + 2, "pass_step": 1 if ok else None,
    } for i, x in enumerate([30, 80] if scene == "07" else [30])]
    if scene == "02":
        participants[0]["position_xy_m"] = [35, 4.9]
    result = {
        "participant_scene": scene, "map_seed": 0, "initial_speed_kmh": 0.0, "deterministic": True,
        "episode_length": 1, "step_trace": [{"step": 0, "x_m": 5}, {"step": 1, "x_m": 6}],
        "participants": participants, "goal_reached": ok, "ever_contact": not ok, "out_of_road": False,
        "passed_all_participants": ok, "acceptance_passed": ok, "total_task_reward": 1.0,
        "total_safety_reward": -1.0, "total_cost": int(not ok), "termination_reason": "success" if ok else "crash_vehicle",
    }
    if gif_path:
        gif_path.write_bytes(scene.encode())
        result.update(gif_metadata={"sha256": _digest(gif_path)})
    return result


@pytest.fixture
def source(tmp_path, monkeypatch):
    assert joint.BASELINE_STEPS // joint.BASELINE_INTERVAL == 50
    monkeypatch.setattr(joint, "BASELINE_STEPS", 4000)
    monkeypatch.setattr(joint, "BASELINE_INTERVAL", 2000)
    monkeypatch.setattr(lppo_env, "evaluate", _fake_drive)
    monkeypatch.setattr(lppo_env, "env_description", lambda scene: {"participant_scene": scene})
    root = tmp_path / "source" / "seed1" / "01"
    root.mkdir(parents=True)
    _json(root / "effective_config.json", {
        "algorithm": "LPPO", "rl_seed": 1, "scene_id": "01", "repo_head": "synthetic",
        "training": {"total_transitions": 4000, "rollout_steps": 2000},
        "evaluation": {"every_steps": 2000}, "lppo": {},
    })
    _json(root / "initialization.json", {"rl_seed": 1, "num_timesteps": 0, "source_model_sha256": None})
    history = []
    for epoch in (1, 2):
        step = 2000 * epoch
        directory = root / "checkpoints" / f"{step:08d}"
        policy = _model(directory, epoch)
        metadata = {
            "rl_seed": 1, "scene_id": "01", "epoch": epoch, "actual_training_transitions": step,
            "model_sha256": _digest(directory / "model.pt"), "final": epoch == 2,
            "training_config_sha256": _digest(root / "effective_config.json"),
        }
        _json(directory / "evaluation.json", {**metadata, **_fake_drive(policy, "01")})
        history.append({**metadata, "learner": policy.stats(), "training_elapsed_seconds": 0.1, "training": {}})
    shutil.copyfile(directory / "model.pt", root / "final.pt")
    _json(root / "training_summary.json", {**metadata, "status": "success"})
    (root / "history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
    return root


def _import(tmp_path):
    joint.main(["import-a", "--source-root", str(tmp_path / "source"), "--seed", "1",
                "--output-root", str(tmp_path / "out")])
    return tmp_path / "out" / "A" / "seed1"


def test_import_copies_every_verified_model_and_compares_source_01(source, tmp_path):
    before = {p: _digest(p) for p in source.rglob("*") if p.is_file()}
    root = _import(tmp_path)
    assert before == {p: _digest(p) for p in source.rglob("*") if p.is_file()}
    summary = _read(root / "training_summary.json")
    assert summary["status"] == "success" and summary["source_01_matching_traces"] == 2
    assert summary["accepted_intermediate_steps"] == [2000] and not summary["final_passed"]
    assert _digest(root / "final.pt") == _digest(source / "final.pt")
    assert _digest(root / "source_effective_config.json") == _digest(source / "effective_config.json")
    history = [json.loads(line) for line in (root / "history.jsonl").read_text().splitlines()]
    assert [row["evaluation"]["all_passed"] for row in history] == [True, False]
    for row in history:
        step = row["actual_training_transitions"]
        directory = root / "checkpoints" / f"{step:08d}"
        assert row["scene_steps"] == {"01": step} and row["source_01_same_step_trace"]
        assert row["source_01_evaluation_sha256"] == _digest(source / "checkpoints" / directory.name / "evaluation.json")
        assert _digest(directory / "model.pt") == row["model_sha256"]
        assert set(row["evaluation"]["evaluations"]) == {"01", "02", "07"}
        for scene in joint.SCENES:
            path = directory / scene / "evaluation.json"
            result = _read(path)
            assert result["scene_id"] == scene and result["model_sha256"] == row["model_sha256"]
            assert result["training_scenes"] == ["01"] and result["evaluation_rl_seed"] == 0
            assert _digest(path) == row["evaluation"]["evaluations"][scene]["evaluation_sha256"]
            assert not (directory / scene / "episode.gif").exists()
    with pytest.raises(FileExistsError):
        _import(tmp_path)


@pytest.mark.parametrize("change", ["model", "reference"])
def test_import_refuses_changed_model_or_mismatching_original_trace(source, tmp_path, change):
    path = source / "checkpoints" / "00002000"
    if change == "model":
        (path / "model.pt").write_bytes(b"tampered")
    else:
        result = _read(path / "evaluation.json")
        result["step_trace"][1]["x_m"] += 0.01
        _json(path / "evaluation.json", result)
    error = "digest mismatch" if change == "model" else "step trace mismatch"
    with pytest.raises(RuntimeError, match=error):
        _import(tmp_path)
    summary = tmp_path / "out" / "A" / "seed1" / "training_summary.json"
    assert not summary.exists() or _read(summary)["status"] == "failed"


@pytest.mark.parametrize("change", ["model", "evaluation", "recording", "gif", "placement"])
def test_unverified_replay_never_publishes_partial_gifs(source, tmp_path, monkeypatch, change):
    directory = _import(tmp_path) / "checkpoints" / "00004000"
    if change == "model":
        (directory / "model.pt").write_bytes(b"different")
    if change == "evaluation":
        with (directory / "07" / "evaluation.json").open("ab") as stream:
            stream.write(b" ")

    def drive(policy, scene, *, gif_path):
        result = _fake_drive(policy, scene, gif_path=gif_path)
        if scene == "07":
            if change == "recording":
                result["step_trace"][1]["x_m"] += 0.01
            elif change == "gif":
                gif_path.write_bytes(b"other")
            elif change == "placement":
                result["participants"][1]["lane_index"][2] = 0
        return result

    monkeypatch.setattr(lppo_env, "evaluate", drive)
    with pytest.raises(RuntimeError, match="mismatch"):
        joint.record_checkpoint(directory)
    assert not list(directory.rglob("*.gif")) and not list(directory.rglob("recording.json"))


def test_live_three_scene_replay_preserves_evaluations_and_checks_frames(tmp_path, monkeypatch):
    from metadrive.constants import DEFAULT_AGENT
    from metadrive.engine.engine_utils import get_engine

    root = tmp_path / "B" / "seed1"
    directory = root / "checkpoints" / "00002000"
    _model(directory)
    _json(root / "effective_config.json", {"arm": "B"})
    row = {
        "arm": "B", "training_scenes": ["01", "07"], "rl_seed": 1, "epoch": 1,
        "actual_training_transitions": 2000, "final": False, "model_sha256": _digest(directory / "model.pt"),
        "training_config_sha256": _digest(root / "effective_config.json"), "scene_steps": {"01": 1000, "07": 1000},
    }

    def at_goal(self, observation, *, deterministic):
        assert deterministic and observation.shape == (296,)
        ego = get_engine().agent_manager.active_agents[DEFAULT_AGENT]
        lane = ego.navigation.final_lane
        ego.set_position(lane.position(lane.length - 1, 0))
        return np.zeros(2, np.float32), None

    monkeypatch.setattr(LPPO, "predict", at_goal)
    row["evaluation"] = joint.evaluate_checkpoint(directory, row)
    assert row["evaluation"]["all_passed"]
    _json(root / "history.jsonl", row)
    joint.main(["record", "--checkpoint", str(directory)])
    for scene in joint.SCENES:
        saved = directory / scene
        recording = _read(saved / "recording.json")
        digest = row["evaluation"]["evaluations"][scene]["evaluation_sha256"]
        assert _digest(saved / "evaluation.json") == recording["evaluation_sha256"] == digest
        assert recording["model_sha256"] == row["model_sha256"] and recording["same_step_trace"]
        assert _digest(saved / "episode.gif") == recording["gif_metadata"]["sha256"]
        with Image.open(saved / "episode.gif") as image:
            assert image.n_frames == 2
    with pytest.raises(FileExistsError):
        joint.record_checkpoint(directory)
