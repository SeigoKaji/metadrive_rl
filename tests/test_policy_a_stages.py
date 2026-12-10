import csv
from hashlib import sha256
import json
import subprocess
import sys
from threading import Barrier, Event, Lock
import tomllib

import pytest

from experiments.scs_transfer import policy_a_stages as stages
from experiments.scs_transfer.run_policy_a import (
    RECIPE, RECIPE_5S, RECIPE_OVER1, RECIPE_TRIAL_A, RECIPE_TRIAL_D, RECIPES, _profile, run_directory,
)
from lookahead_learning.checkpoint import resolve_lookahead_config


GIF_DATA = b"fixture for the already verified evaluation GIF"


def _publish(root, scene, *, recipe=RECIPE, smoke=False):
    path = stages._evaluation_path(root, scene, recipe=recipe, smoke=smoke)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    if scene in stages.PARTICIPANT_SCENES:
        path.with_name(stages.STATIC_GIF_NAME).write_bytes(GIF_DATA)


def test_static_study_checks_and_launches_with_same_collision_penalty(tmp_path, monkeypatch):
    checked, started = [], []

    def result(root, scene, *, recipe, smoke, participant_collision_penalty, static_map="S"):
        checked.append((scene, smoke, participant_collision_penalty))
        return _participant_result(scene, recipe=recipe, reached=False, wrong_lane=False)

    def run(root, scene, *, recipe, smoke, participant_collision_penalty):
        started.append((scene, smoke, participant_collision_penalty))
        _publish(root, scene, recipe=recipe, smoke=smoke)

    monkeypatch.setattr(stages, "_result", result)
    monkeypatch.setattr(stages, "_run", run)
    stages.run_static_study(tmp_path, jobs=1, smoke=False, participant_collision_penalty=20)
    expected = [(scene, False, 20) for scene in stages.PARTICIPANT_SCENES]
    assert started == expected
    assert checked == [(scene, True, 20) for scene in stages.PARTICIPANT_SCENES] + expected


def _turn_result(scene, passed=True, *, recipe=RECIPE):
    return {
        "scene_id": scene, "recipe": recipe, "map_seed": 5, stages.PASS: passed,
        "goal_reached": passed, "termination_reason": "success" if passed else "out_of_road",
        "actual_training_transitions": 606208, "source": "evaluation.json",
    }


def _participant_result(scene, *, recipe, reached, wrong_lane):
    result = {
        "scene_id": scene, "map_name": "S", "map_seed": 0, "recipe": recipe,
        "outcome": "passed_and_reached_goal" if reached else "crash_vehicle",
        "termination_reason": "wrong_lane_arrival" if wrong_lane else "success" if reached else "crash_vehicle",
        "goal_reached": reached, "passed_all_participants": reached,
        "success": reached and not wrong_lane, "arrival_lane": 1 if wrong_lane else None,
        "wrong_lane_arrival": wrong_lane, "minimum_clearance_m": 2.0, "stopped_before_participant_timeout": False,
        "stop_duration_s": 0, "crash_vehicle": not reached, "crash_human": False, "out_of_road": False,
        "episode_length": 50, "actual_training_transitions": 606208, "source": "evaluation.json",
        "return_to_start_lane": None,
        "gif": stages.STATIC_GIF_NAME,
        "gif_metadata": {"correspondence": "verified", "sha256": sha256(GIF_DATA).hexdigest()},
    }
    if scene == "02":
        result["participants"] = [{"pass_lane_index": ["start", "next", 0] if reached else None}]
        result["passed_in_start_lane"] = reached
    return result


def _summary_scenes(root, stage, *, recipe=RECIPE):
    directory = root / "full" if recipe == RECIPE else root / "full" / recipe
    with (directory / f"stage{stage}.csv").open(encoding="utf-8-sig", newline="") as file:
        return [row["scene_id"] for row in csv.DictReader(file)]


@pytest.mark.parametrize(("failed", "scenes"), [
    ("X-R", ["X-R"]),
    ("X-L", ["X-R", "X-L"]),
    ("C-5", ["X-R", "X-L", "C-1", "C-5"]),
    (None, ["X-R", "X-L", "C-1", "C-5", "C-10"]),
])
def test_stage_one_stops_before_starting_next_scene(tmp_path, monkeypatch, failed, scenes):
    calls = []

    def run(root, scene, *, recipe, smoke):
        calls.append(scene)
        _publish(root, scene, recipe=recipe)

    monkeypatch.setattr(stages, "_run", run)
    monkeypatch.setattr(
        stages, "_result", lambda root, scene, recipe, smoke: _turn_result(scene, scene != failed, recipe=recipe),
    )
    assert stages.first_failed_turn(tmp_path, train=True, jobs=1) == failed
    assert calls == scenes
    assert _summary_scenes(tmp_path, 1) == scenes
    calls.clear()
    assert stages.first_failed_turn(tmp_path, train=True) == failed
    assert not calls


@pytest.mark.parametrize("jobs", [1, 2, 3, 4])
def test_turn_cohorts_wait_for_evaluations_and_respect_parallel_cap(tmp_path, monkeypatch, jobs):
    active = [set(), set()]
    peak = [0, 0]
    evaluated = set()
    lock = Lock()
    together = [Barrier(min(jobs, len(cohort)), timeout=3) for cohort in stages.TURN_COHORTS]

    def run(root, scene, *, recipe, smoke):
        group = 0 if scene.startswith("X-") else 1
        cohort = stages.TURN_COHORTS[group]
        with lock:
            if group == 1:
                assert set(stages.TURN_COHORTS[0]) <= evaluated
            live = active[group]
            live.add(scene)
            peak[group] = max(peak[group], len(live))
        if scene in cohort[:jobs]:
            together[group].wait()
        _publish(root, scene, recipe=recipe)
        with lock:
            live.remove(scene)

    def result(root, scene, *, recipe, smoke):
        with lock:
            evaluated.add(scene)
        return _turn_result(scene, recipe=recipe)

    monkeypatch.setattr(stages, "_run", run)
    monkeypatch.setattr(stages, "_result", result)
    assert stages.first_failed_turn(tmp_path, train=True, jobs=jobs) is None
    assert peak == [min(jobs, 2), min(jobs, 3)]
    assert _summary_scenes(tmp_path, 1) == list(stages.TURN_SCENES)


def test_curve_failure_keeps_active_result_and_does_not_launch_third_curve(tmp_path, monkeypatch):
    calls = []
    failed_read = Event()
    together = Barrier(2, timeout=3)
    for scene in ("X-R", "X-L"):
        _publish(tmp_path, scene)

    def run(root, scene, *, recipe, smoke):
        calls.append(scene)
        together.wait()
        if scene == "C-5":
            assert failed_read.wait(timeout=3)
        _publish(root, scene, recipe=recipe)

    def result(root, scene, *, recipe, smoke):
        if scene == "C-1":
            failed_read.set()
        return _turn_result(scene, scene != "C-1", recipe=recipe)

    monkeypatch.setattr(stages, "_run", run)
    monkeypatch.setattr(stages, "_result", result)
    assert stages.first_failed_turn(tmp_path, train=True, jobs=2) == "C-1"
    assert set(calls) == {"C-1", "C-5"}
    assert _summary_scenes(tmp_path, 1) == ["X-R", "X-L", "C-1", "C-5"]
    calls.clear()
    assert stages.first_failed_turn(tmp_path, train=True, jobs=4) == "C-1"
    assert not calls


def test_failed_intersection_keeps_other_intersection_evaluation(tmp_path, monkeypatch):
    together = Barrier(2, timeout=3)

    def run(root, scene, *, recipe, smoke):
        assert scene in ("X-R", "X-L")
        together.wait()
        _publish(root, scene, recipe=recipe)

    monkeypatch.setattr(stages, "_run", run)
    monkeypatch.setattr(
        stages, "_result", lambda root, scene, recipe, smoke: _turn_result(scene, scene != "X-R", recipe=recipe),
    )
    assert stages.first_failed_turn(tmp_path, train=True) == "X-R"
    assert _summary_scenes(tmp_path, 1) == ["X-R", "X-L"]


def test_job_error_keeps_completed_companion_evaluation(tmp_path, monkeypatch):
    together = Barrier(2, timeout=3)

    def run(root, scene, *, recipe, smoke):
        assert scene in ("X-R", "X-L")
        together.wait()
        if scene == "X-R":
            raise subprocess.CalledProcessError(1, ["mock-run", scene])
        _publish(root, scene, recipe=recipe)

    monkeypatch.setattr(stages, "_run", run)
    monkeypatch.setattr(stages, "_result", lambda root, scene, recipe, smoke: _turn_result(scene, recipe=recipe))
    with pytest.raises(subprocess.CalledProcessError):
        stages.first_failed_turn(tmp_path, train=True)
    assert _summary_scenes(tmp_path, 1) == ["X-L"]


def test_stage_two_requires_finished_full_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing completed evaluation"):
        stages.first_failed_turn(tmp_path, train=False)


@pytest.mark.parametrize(("passed_01", "jobs", "scenes"), [
    (False, 1, ["01"]), (True, 1, ["01", "02", "07"]), (False, 4, ["01", "02", "07"]),
])
def test_stage_two_requires_physical_goal_after_passing_participants(tmp_path, monkeypatch, passed_01, jobs, scenes):
    calls = []
    together = Barrier(min(jobs, len(stages.PARTICIPANT_SCENES)), timeout=3)

    def run(root, scene, *, recipe, smoke):
        calls.append(scene)
        together.wait()
        _publish(root, scene, recipe=recipe)

    def evaluated(root, scene, *, recipe, smoke):
        reached = passed_01 or scene != "01"
        wrong_lane = scene == "01" and reached
        return _participant_result(scene, recipe=recipe, reached=reached, wrong_lane=wrong_lane)

    monkeypatch.setattr(stages, "_run", run)
    monkeypatch.setattr(stages, "_result", evaluated)
    assert stages.first_failed_participant_scene(tmp_path, jobs=jobs) == (None if passed_01 else "01")
    assert set(calls) == set(scenes)
    assert _summary_scenes(tmp_path, 2) == scenes
    if "02" in scenes:
        with (tmp_path / "full" / "stage2.csv").open(encoding="utf-8-sig", newline="") as stream:
            pedestrian = next(row for row in csv.DictReader(stream) if row["scene_id"] == "02")
        assert pedestrian["pass_lane"] == "0" and pedestrian["passed_in_start_lane"] == "True"
        assert pedestrian["gif"] == f"{RECIPE}/02/episode.gif"
        assert (tmp_path / "full" / pedestrian["gif"]).is_file()


def test_stage_two_repairs_cached_gif_even_when_another_cached_drive_failed(tmp_path, monkeypatch):
    for scene in ("01", "02"):
        _publish(tmp_path, scene)
    scene_02 = run_directory(tmp_path, "02", smoke=False)
    (scene_02 / stages.STATIC_GIF_NAME).unlink()
    calls = []

    def evaluated(root, scene, *, recipe, smoke):
        return _participant_result(scene, recipe=recipe, reached=scene == "02", wrong_lane=False)

    def run(root, scene, *, recipe, smoke, evaluate_only):
        assert evaluate_only
        calls.append(scene)
        _publish(root, scene, recipe=recipe, smoke=smoke)

    monkeypatch.setattr(stages, "_result", evaluated)
    monkeypatch.setattr(stages, "_run", run)

    assert stages.first_failed_participant_scene(tmp_path, jobs=1) == "01"
    assert calls == ["02"]
    assert _summary_scenes(tmp_path, 2) == ["01", "02"]


def test_stage_two_cli_does_not_launch_if_stage_one_failed(tmp_path, monkeypatch):
    _publish(tmp_path, "X-R")
    monkeypatch.setattr(stages, "_result", lambda root, scene, recipe, smoke: _turn_result(scene, False, recipe=recipe))
    monkeypatch.setattr(stages, "_run", lambda root, scene, recipe, smoke: pytest.fail(f"unexpected launch for {scene}"))
    monkeypatch.setattr(sys, "argv", ["policy_a_stages", "--stage", "2", "--output-root", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        stages.main()
    assert exc.value.code == 1


def test_static_study_requires_smoke_and_keeps_failed_drives(tmp_path, monkeypatch):
    launched = []

    def run(command, *, check):
        assert check
        scene = command[command.index("--scene") + 1]
        recipe = command[command.index("--recipe") + 1]
        assert recipe == RECIPE_TRIAL_D and scene in stages.PARTICIPANT_SCENES
        smoke = "--smoke" in command
        launched.append((smoke, scene))
        _publish(tmp_path, scene, recipe=recipe, smoke=smoke)

    def result(root, scene, *, recipe, smoke, static_map="S"):
        assert root == tmp_path and recipe == RECIPE_TRIAL_D
        path = stages._evaluation_path(root, scene, recipe=recipe, smoke=smoke)
        if not path.is_file():
            raise FileNotFoundError(path)
        reached = scene == "07"
        result = _participant_result(scene, recipe=recipe, reached=reached, wrong_lane=False)
        if scene == "02":
            result.update(outcome="crash_human", termination_reason="crash_human",
                          crash_human=True, crash_vehicle=False, passed_in_start_lane=False)
        return result

    monkeypatch.setattr(stages, "STATIC_STUDY_OUTPUT", tmp_path)
    monkeypatch.setattr(stages.subprocess, "run", run)
    monkeypatch.setattr(stages, "_result", result)
    cli = ["policy_a_stages", "--static-study", "--jobs", "1"]
    monkeypatch.setattr(sys, "argv", cli)
    with pytest.raises(SystemExit) as exc:
        stages.main()
    assert exc.value.code == 1 and not launched

    monkeypatch.setattr(sys, "argv", [*cli, "--smoke"])
    stages.main()
    monkeypatch.setattr(sys, "argv", cli)
    stages.main()
    assert launched == [(smoke, scene) for smoke in (True, False) for scene in ("01", "02", "07")]
    launched.clear()
    stages.main()
    assert not launched
    for budget in ("smoke", "full"):
        path = tmp_path / budget / RECIPE_TRIAL_D / "static_evaluations.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["scene_id"] for row in rows] == ["01", "02", "07"]
        assert [row["outcome"] for row in rows] == ["crash_vehicle", "crash_human", "passed_and_reached_goal"]
        assert rows[1]["passed_in_start_lane"] == "False"
        assert rows[1]["pass_lane"] == ""
        gallery = path.with_name("index.html").read_text(encoding="utf-8")
        assert "地図 S" in gallery and ("短い動作確認" if budget == "smoke" else "本学習") in gallery
        for row in rows:
            assert f'src="{row["scene_id"]}/episode.gif"' in gallery


def test_static_evaluation_only_repairs_missing_and_corrupt_gifs_without_smoke(tmp_path, monkeypatch):
    launched = []
    for scene in stages.PARTICIPANT_SCENES:
        _publish(tmp_path, scene, recipe=RECIPE_TRIAL_D)
    root = tmp_path / "full" / RECIPE_TRIAL_D
    (root / "01" / stages.STATIC_GIF_NAME).unlink()
    (root / "02" / stages.STATIC_GIF_NAME).write_bytes(b"invalid data")

    def result(root, scene, *, recipe, smoke, static_map):
        assert static_map == "SSS" and not smoke
        return _participant_result(scene, recipe=recipe, reached=True, wrong_lane=False)

    def run(command, *, check):
        assert check and "--evaluate-only" in command
        assert command[command.index("--static-map") + 1] == "SSS"
        scene = command[command.index("--scene") + 1]
        launched.append(scene)
        _publish(tmp_path, scene, recipe=RECIPE_TRIAL_D)

    monkeypatch.setattr(stages, "_result", result)
    monkeypatch.setattr(stages.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["policy_a_stages", "--static-study", "--static-map", "SSS",
                                      "--evaluate-only", "--output-root", str(tmp_path), "--jobs", "1"])
    stages.main()
    assert launched == ["01", "02"]
    assert "地図 SSS" in (root / "index.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("candidate", [RECIPE_5S, RECIPE_OVER1])
def test_candidate_cli_passes_recipe_to_both_stages_and_keeps_legacy_summaries(tmp_path, monkeypatch, candidate):
    old_full = tmp_path / "full"
    old_full.mkdir()
    old_summaries = [old_full / f"stage{stage}.csv" for stage in (1, 2)]
    for path in old_summaries:
        path.write_text("legacy summary\n", encoding="utf-8")
    for scene in stages.TURN_SCENES:
        _publish(tmp_path, scene)

    launched = []

    def run(command, *, check):
        assert check is True
        scene = command[command.index("--scene") + 1]
        assert command == [
            sys.executable, "-B", "-m", "experiments.scs_transfer.run_policy_a",
            "--output-root", str(tmp_path), "--recipe", candidate, "--scene", scene, "--resume",
        ]
        launched.append(scene)
        _publish(tmp_path, scene, recipe=candidate)

    def result(root, scene, *, recipe, smoke):
        assert root == tmp_path and recipe == candidate
        if scene in stages.TURN_SCENES:
            return _turn_result(scene, recipe=recipe)
        return _participant_result(scene, recipe=recipe, reached=True, wrong_lane=scene == "01")

    monkeypatch.setattr(stages, "default_output", lambda recipe: {candidate: tmp_path}[recipe])
    monkeypatch.setattr(stages.subprocess, "run", run)
    monkeypatch.setattr(stages, "_result", result)
    cli = ["policy_a_stages", "--recipe", candidate, "--stage"]
    monkeypatch.setattr(sys, "argv", [*cli, "2"])
    with pytest.raises(SystemExit) as exc:
        stages.main()
    assert exc.value.code == 1 and not launched

    monkeypatch.setattr(sys, "argv", [*cli, "1"])
    stages.main()
    monkeypatch.setattr(sys, "argv", [*cli, "2", "--output-root", str(tmp_path)])
    stages.main()
    assert sorted(launched) == sorted(stages.TURN_SCENES + stages.PARTICIPANT_SCENES)
    assert _summary_scenes(tmp_path, 1, recipe=candidate) == list(stages.TURN_SCENES)
    assert _summary_scenes(tmp_path, 2, recipe=candidate) == list(stages.PARTICIPANT_SCENES)
    assert all(path.read_text(encoding="utf-8") == "legacy summary\n" for path in old_summaries)


def _save_turn_evaluation(root, recipe, **environment_overrides):
    directory = run_directory(root, "X-R", smoke=False, recipe=recipe)
    artifacts = directory / "training" / "X-R"
    artifacts.mkdir(parents=True, exist_ok=True)
    profile = _profile(smoke=False, recipe=recipe)
    plan = RECIPES[recipe]
    (directory / "input_profile.toml").write_bytes(profile)
    model = b"test checkpoint"
    (artifacts / "final.zip").write_bytes(model)
    environment = {
        "progress_reward_mode": "current_lane",
        "use_lateral_reward": True,
        "speed_reward_mode": plan.speed_reward_mode,
        "speed_reward_lambda_over": plan.speed_reward_lambda_over,
        "host": {"use_lateral_reward": True},
        "source": {"sha256": sha256(profile).hexdigest()},
        "lookahead": resolve_lookahead_config(tomllib.loads(profile.decode("utf-8"))["lookahead"]),
        **environment_overrides,
    }
    config_data = {"environment": environment}
    if recipe != RECIPE:
        config_data["recipe"] = recipe
    if plan.trial is not None:
        batch_size, n_epochs, final_rate, schedule, updates = {
            "A": (64, 10, 0.0003, "constant", 5120),
            "D": (256, 5, 0.00003, "linear_by_rollout", 640),
        }[plan.trial]
        config_data.update(
            trial=plan.trial,
            smoke=False,
            requested_total_timesteps=600000,
            condition={"requested_total_timesteps": 600000},
            ppo={
                "device": "cuda:0", "batch_size": batch_size, "n_epochs": n_epochs,
                "learning_rate": 0.0003, "learning_rate_final": final_rate, "learning_rate_schedule": schedule,
                "num_envs": 32, "n_steps": 1024, "checkpoint_interval_transitions": 32768,
                "planned_rollouts": 19, "planned_gradient_updates_per_rollout": updates,
            },
        )
    config = json.dumps(config_data).encode()
    (artifacts / "effective_config.json").write_bytes(config)
    result = {
        "scene_id": "X-R", "recipe": recipe, "map_name": "X", "map_seed": 0, "participant_scene": None,
        "smoke": False, "actual_training_transitions": plan.checkpoints(smoke=False)[-1],
        "evaluation_episodes": 1, "deterministic": True,
        "environment": environment, "training_config_sha256": sha256(config).hexdigest(),
        "model_sha256": sha256(model).hexdigest(), stages.PASS: True,
    }
    result_path = directory / "evaluation.json"
    result_path.write_text(json.dumps(result))
    return result_path, result


@pytest.mark.parametrize("recipe", [RECIPE, RECIPE_5S, RECIPE_OVER1, RECIPE_TRIAL_A, RECIPE_TRIAL_D])
def test_stage_gate_requires_current_lane_evaluation_and_its_saved_artifacts(tmp_path, recipe):
    result_path, result = _save_turn_evaluation(tmp_path, recipe)
    directory = result_path.parent
    profile = (directory / "input_profile.toml").read_bytes()
    assert stages._result(tmp_path, "X-R", recipe=recipe)[stages.PASS] is True

    result["recipe"] = RECIPE if recipe != RECIPE else RECIPE_5S
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="current-lane run plan"):
        stages._result(tmp_path, "X-R", recipe=recipe)
    result["recipe"] = recipe
    result_path.write_text(json.dumps(result))

    if recipe != RECIPE:
        (directory / "input_profile.toml").write_bytes(_profile(smoke=False))
        with pytest.raises(ValueError, match="saved profile, training configuration, and model"):
            stages._result(tmp_path, "X-R", recipe=recipe)
        (directory / "input_profile.toml").write_bytes(profile)

    result["environment"]["progress_reward_mode"] = "target_route"
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="current-lane run plan"):
        stages._result(tmp_path, "X-R", recipe=recipe)

    result["environment"]["progress_reward_mode"] = "current_lane"
    result_path.write_text(json.dumps(result))
    (directory / "training" / "X-R" / "final.zip").write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="saved profile, training configuration, and model"):
        stages._result(tmp_path, "X-R", recipe=recipe)


@pytest.mark.parametrize(("recipe", "other_recipe"), [(RECIPE_OVER1, RECIPE_5S), (RECIPE_5S, RECIPE_OVER1)])
def test_stage_gate_rejects_another_over_limit_coefficient_with_identical_profile(tmp_path, recipe, other_recipe):
    assert _profile(smoke=False, recipe=recipe) == _profile(smoke=False, recipe=other_recipe)
    _save_turn_evaluation(tmp_path, recipe, speed_reward_lambda_over=RECIPES[other_recipe].speed_reward_lambda_over)
    with pytest.raises(ValueError, match="speed_reward_lambda_over"):
        stages._result(tmp_path, "X-R", recipe=recipe)


@pytest.mark.parametrize(("key", "mismatched_value"), [
    ("lookahead_times_s", [1.0, 2.0, 3.0, 4.0, 5.0]), ("prediction_reward_weight", 0.05),
])
def test_stage_gate_rejects_effective_prediction_settings_that_differ_from_profile(tmp_path, key, mismatched_value):
    _, result = _save_turn_evaluation(tmp_path, RECIPE_OVER1)
    lookahead = {**result["environment"]["lookahead"], key: mismatched_value}
    _save_turn_evaluation(tmp_path, RECIPE_OVER1, lookahead=lookahead)
    with pytest.raises(ValueError, match="effective lookahead configuration differs"):
        stages._result(tmp_path, "X-R", recipe=RECIPE_OVER1)


@pytest.mark.parametrize(("section", "key", "value"), [
    (None, "trial", "A"), (None, "smoke", True),
    (None, "requested_total_timesteps", 606208), ("condition", "requested_total_timesteps", 606208),
    ("ppo", "device", "cpu"), ("ppo", "batch_size", 64), ("ppo", "n_epochs", 10),
    ("ppo", "learning_rate", 0.0001), ("ppo", "learning_rate_final", 0.0003),
    ("ppo", "learning_rate_schedule", "constant"), ("ppo", "num_envs", 4), ("ppo", "n_steps", 4096),
    ("ppo", "checkpoint_interval_transitions", 16384), ("ppo", "planned_rollouts", 37),
    ("ppo", "planned_gradient_updates_per_rollout", 5120),
])
def test_stage_gate_rejects_a_mislabeled_full_trial_with_valid_hashes(tmp_path, section, key, value):
    result_path, result = _save_turn_evaluation(tmp_path, RECIPE_TRIAL_D)
    config_path = result_path.parent / "training" / "X-R" / "effective_config.json"
    config = json.loads(config_path.read_bytes())
    table = config if section is None else config[section]
    table[key] = value
    config_bytes = json.dumps(config).encode()
    config_path.write_bytes(config_bytes)
    result["training_config_sha256"] = sha256(config_bytes).hexdigest()
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="effective PPO trial, settings, or training budget differs"):
        stages._result(tmp_path, "X-R", recipe=RECIPE_TRIAL_D)
