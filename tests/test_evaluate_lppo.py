"""LPPO uses the existing evaluator and recording pipeline for continuous actions."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import evaluate
from experiments.scs_transfer import lppo_author, lppo_scenes
from experiments.scs_transfer.lppo_metrics import LPPOEpisode


@pytest.mark.parametrize("scene,record", [("02", False), ("X-R", True)])
def test_evaluate_lppo(tmp_path, monkeypatch, scene, record):
    env = lppo_scenes.make_scene(scene)
    env.config["horizon"] = 2
    model = tmp_path / "model.zip"
    model.write_bytes(b"test checkpoint")
    directory = tmp_path / scene
    args = ["--lppo-scene", scene, "--lppo-output-dir", str(directory), "--model", str(model),
            "--record-gif" if record else "--no-record-gif"]
    calls = []

    def predict(obs, deterministic):
        assert obs.shape == (296,) and deterministic
        calls.append("predict")
        return np.array([0.125, 0.375], dtype=np.float32), None

    def load(path, device):
        assert path == model and device == "cpu"
        calls.append("load")
        return SimpleNamespace(observation_space=env.observation_space, action_space=env.action_space,
                               device=device, predict=predict, seed=2, num_timesteps=20_000)

    monkeypatch.setattr(lppo_author, "load_model", load)
    monkeypatch.setattr(lppo_scenes, "make_scene", lambda name: env)
    monkeypatch.setattr(evaluate, "select_experiment", lambda **kw: pytest.fail("Unexpected PPO profile"))
    monkeypatch.setattr(evaluate, "set_random_seed", calls.append)
    assert evaluate.main(args) == 0
    assert calls == ["load", 0, "predict", "predict"]
    result = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    episode, = result["episodes"]
    assert result["command"][2:] == args
    assert result["model"]["sha256"] == sha256(model.read_bytes()).hexdigest()
    assert result["model"]["num_timesteps"] == 20_000
    assert result["rl_seed"] == 0 and result["model"]["seed"] == 2
    assert result["environment_config"]["horizon"] == 2
    assert result["scene_id"] == episode["scene_id"] == result["config_source"]["name"] == scene
    assert result["lookahead"] is None and episode["acceptance_passed"] is False
    assert episode["action_switch_count"] is None
    trace = (directory / "evaluation_steps.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in trace.splitlines()]
    assert len(rows) == 2 and list(rows[0]) == result["step_telemetry"]["fields"]
    assert rows[0]["action_id"] is None and rows[0]["action_switches_per_second"] is None
    assert (rows[0]["decoded_steering"], rows[0]["decoded_throttle_brake"]) == (0.125, 0.375)
    for reward in ("task_reward", "safety_reward"):
        assert episode["total_" + reward] == pytest.approx(sum(row[reward] for row in rows))
    for kind in ("gif", "mp4", "frames"):
        assert result[kind]["status"] == ("success" if record else "not_requested")
        assert result[kind]["frame_count"] == (2 if record else 0)
    assert (directory / "episodes").exists() is record
    log = Path(result["console_log_path"])
    assert log == directory / "evaluate.log"
    snapshot = log.read_bytes()
    with pytest.raises(FileExistsError):
        evaluate.main(args)
    assert snapshot and log.read_bytes() == snapshot


@pytest.mark.parametrize("extra", [
    [], ["--model", "checkpoint.zip"], ["--lppo-output-dir", "output"],
    ["--model", "checkpoint.zip", "--lppo-output-dir", "output", "--profile", "official"],
])
def test_lppo_requires_own_model_and_output(extra):
    with pytest.raises(SystemExit):
        evaluate.parse_args(["--lppo-scene", "01", *extra])


INFO = dict(task_reward=1, safety_reward=-1, crash_human=False, crash_sidewalk=False,
            crash_building=False, out_of_road=False, arrive_dest=True)


def test_pass_requires_rear_to_clear_both_vehicles_and_no_contact():
    with closing(lppo_scenes.make_scene("07")) as env:
        env.reset()
        metrics = LPPOEpisode("07", env)
        for x in (37.4, 40, 87.4):
            env.agent.set_position((x, 3.5))
            metrics.observe(INFO)
        assert [r["pass_step"] for r in metrics.participants] == [2, None]
        env.agent.set_position((119, 3.5))
        assert metrics.result(INFO)["acceptance_passed"] is False
        metrics.observe(INFO)
        assert metrics.result(INFO)["acceptance_passed"] is True
        metrics.observe({**INFO, "crash_human": True})
        assert metrics.result(INFO)["acceptance_passed"] is False


@pytest.mark.parametrize("scene,departed", [("C-1", False), ("X-R", True)])
def test_turn_exit_lane_arrival_and_time_are_separate(scene, departed):
    with closing(lppo_scenes.make_scene(scene)) as env:
        env.reset()
        metrics = LPPOEpisode(scene, env)
        start, _, turn, end = metrics.geometry.path.lanes
        env.agent.set_position(start.position(5, -3.5 if departed else 0))
        metrics.observe(INFO)
        env.agent.set_position(turn.position(1, 0))
        metrics.observe(INFO)
        assert metrics.result(INFO)["turn_passed"] is False
        env.agent.set_position(end.position(2, 0))
        metrics.observe(INFO)
        env.agent.set_position(end.position(end.length - 2, 0))
        metrics.observe(INFO)
        result = metrics.result(INFO)
        assert result["turn_passed"] and result["turn_passed_in_target_lane"] is not departed
        assert result["acceptance_passed"] and result["arrived_in_target_lane"]
        assert result["arrived_within_500_steps"]
        metrics.observe({**INFO, "out_of_road": True})
        assert metrics.result(INFO)["acceptance_passed"] is False


def test_arrival_step_boundaries_are_inclusive():
    with closing(lppo_scenes.make_scene("X-L")) as env:
        env.reset()
        metrics = LPPOEpisode("X-L", env)
        end = metrics.geometry.path.lanes[-1]
        env.agent.set_position(end.position(end.length - 2, 0))
        for step in range(1, 1102):
            metrics.observe(INFO)
            if step in (500, 501, 1100, 1101):
                result = metrics.result(INFO)
                assert result["arrived_within_500_steps"] is (step <= 500)
                assert result["arrived_within_1100_steps"] is (step <= 1100)
                assert result["acceptance_passed"] is (step <= 1100)
