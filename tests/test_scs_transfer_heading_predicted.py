"""Check the post-action heading reward and the switches that reconstruct it."""

from contextlib import closing
from dataclasses import dataclass
import json
import math
import os
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from experiments.scs_transfer import environment, from_rest_extension, run_round13, train
from experiments.scs_transfer.evaluate import Case
from experiments.scs_transfer.round12_preflight import OPTIONS, use_profile
from project_paths import PROJECT_ROOT


@dataclass
class Path:
    curvature: float = 0.0
    total_length: float = 100.0
    boundary_reason: str = "route_end"

    def heading_at(self, s):
        if not 0 <= s <= self.total_length:
            raise ValueError("invalid projection")
        return self.curvature * s


def state(heading, speed=10.0, *, forward=None):
    return {
        "position_xy": (0, 0), "heading_theta": heading,
        "speed_unit": "m/s", "speed_meaning": "planar magnitude",
        "speed_m_s": speed, "forward_speed_mps": speed if forward is None else forward,
    }


def predicted(path, before, after, times=1.0, *, s=0.0, dt=0.1, motion="constant_acceleration", reason=None):
    lookahead = {
        "prediction": {"dt_seconds": dt, "motion_model": motion},
        "state_before": before, "state_after": after,
    }
    if isinstance(times, list):
        lookahead.update(lookahead_time_s=times[-1], lookahead_times_s=times)
    else:
        lookahead.update(lookahead_time_s=times)
    return environment._heading_reward_details(
        path, s, after["heading_theta"], 0.05, reason, prediction_lookahead=lookahead,
    )


@pytest.mark.parametrize("times, expected_error", [(1, 0.3), (5, 1.1), ([1, 2, 3, 4, 5], 0.7)])
def test_post_origin_single_and_mean_without_current_or_dt(times, expected_error):
    details = predicted(Path(), state(0.08), state(0.1), times)
    assert details["heading_error_rad"] == pytest.approx(0.1)
    assert details["kappa_hat_inv_m"] == pytest.approx(0.02)
    assert details["mean_capped_error_rad"] == pytest.approx(expected_error)
    assert details["weighted_reward"] == pytest.approx(-0.05 * expected_error)
    assert [point["time_s"] for point in details["horizons"]] == (times if isinstance(times, list) else [times])


@pytest.mark.parametrize("sign", [-1, 1])
def test_wrap_history_and_route_but_saturate_an_extra_turn(sign):
    class Arc(Path):
        def heading_at(self, s):
            return (math.pi - 0.01 + sign * 0.02 * s + math.pi) % math.tau - math.pi

    arc = Arc()
    details = predicted(arc, state(arc.heading_at(-1)), state(arc.heading_at(0)), 5.0)
    assert details["kappa_hat_inv_m"] == pytest.approx(sign * 0.02)
    assert details["weighted_reward"] == pytest.approx(0)

    details = predicted(Path(), state(-sign * math.tau / 50), state(0), [1, 5])
    first, last = details["horizons"]
    assert first["capped_error_rad"] == pytest.approx(math.tau / 5)
    assert last["heading_error_rad"] == pytest.approx(sign * math.tau)
    assert last["capped_error_rad"] == details["error_cap_rad"] == math.pi
    assert details["weighted_reward"] == pytest.approx(-0.05 * (math.tau / 5 + math.pi) / 2)


def test_constant_acceleration_stops_and_constant_speed_uses_post_speed():
    before, after = state(-0.02, 11), state(0, 10)
    for model, expected in (("constant_acceleration", [5, 5]), ("constant_speed", [10, 50])):
        details = predicted(Path(), before, after, [1, 5], motion=model)
        assert details["ds_hist_m"] == pytest.approx(1.05)
        assert [p["distance_m"] for p in details["horizons"]] == expected
        assert details["horizons"][-1]["predicted_heading_rad"] == pytest.approx(0.02 * expected[-1] / 1.05)


def test_route_end_shortens_both_turns_and_unverified_boundary_keeps_the_sample():
    path = Path(curvature=0.01, total_length=20)
    before, after = state(0.13), state(0.15)
    details = predicted(path, before, after, [1, 5], s=5)
    first, last = details["horizons"]
    assert last["requested_distance_m"] == 50 and last["distance_m"] == 15
    assert last["route_end_clipped"] and last["reference_s_m"] == 20
    assert last["predicted_heading_rad"] == pytest.approx(0.45)
    assert last["heading_ref_rad"] == pytest.approx(0.2)
    assert details["mean_capped_error_rad"] == pytest.approx((0.2 + 0.25) / 2)
    path.boundary_reason = "discontinuous_tangent"
    fallback = predicted(path, before, after, [1, 5], s=5)
    assert fallback["horizons"][0] == first
    assert fallback["horizons"][1]["fallback_reason"] == "unvalidated_boundary"
    assert fallback["horizons"][1]["distance_m"] == 0
    assert fallback["mean_capped_error_rad"] == pytest.approx((0.2 + 0.1) / 2)


@pytest.mark.parametrize("before, after, dt, reason", [
    (None, state(0.2), 0.1, "history_unavailable"),
    (state(0), state(0.2, 0.1), 0.1, "low_speed"),
    (state(0, forward=-1), state(0.2), 0.1, "reverse_motion"),
    (state(0), state(0.2, forward=-1), 0.1, "reverse_motion"),
    (state(0), state(0.2), 1e-5, "insufficient_history_distance"),
])
def test_motion_fallback_uses_current_error_for_every_time(before, after, dt, reason):
    details = predicted(Path(), before, after, [1, 2, 3, 4, 5], dt=dt)
    assert details["applied"] and details["weighted_reward"] == pytest.approx(-0.05 * 0.2)
    assert len(details["horizons"]) == 5
    assert all(p["distance_m"] == 0 and p["fallback_reason"] == reason for p in details["horizons"])


@pytest.mark.parametrize("s, reason", [(0, "reset"), (0, "terminal"), (0, "truncated"), (None, None), (math.nan, None)])
def test_skipped_heading_has_no_prediction(s, reason):
    details = predicted(Path(), state(0), state(0.2), s=s, reason=reason)
    assert details["skip_reason"] == (reason or "invalid_projection")
    assert not details["applied"] and details["weighted_reward"] == 0
    assert details["horizons"] == []


def test_position_goal_validity_does_not_mask_heading_but_a_bad_projection_does():
    lookahead = {
        "state_before": state(2), "state_after": state(2), "lookahead_time_s": 1,
        "prediction": {
            "dt_seconds": 0.1, "motion_model": "constant_speed", "preview_invalid_reason": "goal_not_in_front",
        },
    }
    details = environment._heading_reward_details(Path(), 0, 2, 0.05, None, prediction_lookahead=lookahead)
    assert details["weighted_reward"] == pytest.approx(-0.1)
    assert details["horizons"][0]["distance_m"] == 10
    lookahead["prediction"]["preview_invalid_reason"] = "ambiguous_projection"
    details = environment._heading_reward_details(Path(), 0, 2, 0.05, None, prediction_lookahead=lookahead)
    assert details["weighted_reward"] == 0 and details["skip_reason"] == "invalid_projection"


@pytest.mark.parametrize("times, setting", [([1], "disabled"), ([5], "zero_weight"), ([1, 2, 3, 4, 5], "enabled")])
def test_shared_profile_uses_all_times_even_without_position_penalty(tmp_path, times, setting):
    archive = PROJECT_ROOT / "docs/cpu_metadrive_artifacts"
    profile = tmp_path / "input_profile.toml"
    if setting == "enabled":
        profile.write_bytes(run_round13._profile(True))
    else:
        folder = ("ppo_round10_cpu_metadrive/standard_1s" if times == [1]
                  else "ppo_round11_cpu_metadrive/single_5s_w002")
        source = (archive / folder / "A/input_profile.toml").read_text(encoding="utf-8")
        if setting == "disabled":
            source = source.replace("prediction_reward_enabled = true", "prediction_reward_enabled = false")
        else:
            source = source.replace("prediction_reward_weight = 0.02", "prediction_reward_weight = 0.0")
        profile.write_text(source, encoding="utf-8")

    def step(mode):
        with closing(environment.make_env("X", (0,), 30, **OPTIONS, heading_mode=mode, heading_weight=0.025)) as env:
            env.reset(seed=0)
            action = np.array([0.25, 0.5], dtype=np.float32)
            env.step(action)
            return env.step(action)

    with use_profile(profile):
        control, treatment = step("off"), step("predicted")
    np.testing.assert_array_equal(control[0], treatment[0])
    assert control[2:4] == treatment[2:4] == (False, False)
    measured = treatment[4]["scs_transfer"]
    details = measured.pop("heading_reward_details")
    amount = measured["rewards"].pop("heading")
    assert measured == control[4]["scs_transfer"]
    assert treatment[1] - control[1] == pytest.approx(amount)
    assert amount == pytest.approx(-0.025 * details["mean_capped_error_rad"])
    assert amount < 0 and details["kappa_hat_inv_m"] is not None
    assert [point["time_s"] for point in details["horizons"]] == times
    prediction = treatment[4]["lookahead_learning"]["prediction"]
    if setting == "enabled":
        for point, position in zip(details["horizons"], prediction["horizons"], strict=True):
            assert point["requested_distance_m"] == pytest.approx(position["distance_m"])
            assert details["kappa_hat_inv_m"] == pytest.approx(position["kappa_hat_inv_m"])
    else:
        assert prediction["skip_reason"] == setting and measured["rewards"]["prediction"] == 0


def test_distance_only_profile_requires_explicit_time_for_prediction():
    with use_profile(PROJECT_ROOT / "lookahead_learning/examples/distance.toml"):
        with pytest.raises(ValueError, match="lookahead_time_s"):
            environment.make_env("X", (5,), 0, heading_mode="predicted", heading_weight=0.05)
        with pytest.raises(ValueError, match="heading_mode"):
            environment.make_env("X", (5,), 0, heading_mode="unknown")


def test_predicted_round_trip_and_resume_guards(tmp_path):
    profile = tmp_path / "input_profile.toml"
    profile.write_bytes(run_round13._profile(True))
    options = run_round13._environment_options("predicted", 0.025)
    with use_profile(profile):
        description = environment.env_description("X", (5,), 0, **options)
        assert description["heading_reward"] == {"enabled": True, "mode": "predicted", "weight": 0.025}
        assert description["observation_space"]["shape"] == [322]
        config = tmp_path / "effective_config.json"
        config.write_text(json.dumps({"environment": description}), encoding="utf-8")
        assert train._read_speed_compatible_config(config, **options)["environment"] == description
        for other in ({"heading_mode": "off"}, {"heading_mode": "current"}, {"heading_weight": 0.05}):
            with pytest.raises(ValueError, match="Heading reward differs"):
                train._read_speed_compatible_config(config, **{**options, **other})
        condition = train.ROUND8_CONDITIONS["X-L"]
        case = Case("X-L", "X", 5, 0, "comparison_x", tmp_path / "final.zip", 0, 0, condition=condition)
        with closing(case.make_env()) as env:
            assert env.heading_mode == "predicted" and env.heading_weight == 0.025
        with closing(train._training_env(condition, 0, 0, {}, **options)) as env:
            assert env.env.heading_mode == "predicted" and env.env.heading_weight == 0.025
    with use_profile(PROJECT_ROOT / "lookahead_learning/examples/time_prediction.toml"):
        with pytest.raises(ValueError, match="training lookahead settings"):
            case.make_env()


def _write_checkpoint(directory, step):
    checkpoint = directory / f"{step:08d}.zip"
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("data", json.dumps({"num_timesteps": step}))
    checkpoint.with_suffix(".json").write_text(json.dumps({
        "update": {"stage_timesteps": step, "elapsed_seconds": 1.0},
        "model_sha256": train._sha256_file(checkpoint),
    }), encoding="utf-8")
    return checkpoint


@pytest.mark.parametrize("saved", ["empty", "checkpoint_only", "legacy"])
def test_resume_requires_effective_config_only_with_history(tmp_path, monkeypatch, saved):
    condition = train.ROUND8_CONDITIONS["X-R"]
    run = train.TrainingRun(condition, tmp_path, resume=True, smoke=True,
                            heading_mode="off" if saved == "legacy" else "predicted", heading_weight=0.025)
    calls = []
    monkeypatch.setattr(run, "_learn", lambda source: calls.append(source))
    if saved != "empty":
        run.checkpoints.mkdir(parents=True)
        _write_checkpoint(run.checkpoints, run.rollout_size)
    if saved == "checkpoint_only":
        with pytest.raises(ValueError, match=r"Restore .*effective_config\.json"):
            run.run()
        assert len(run.history) == 1 and not calls and not run.summary_path.exists()
        return
    if saved == "legacy":
        description = environment.env_description(condition.map_name, condition.map_seeds, condition.speed_kmh)
        assert "heading_reward" not in description
        run.config_path.write_text(json.dumps({"environment": description, "ppo": {}}), encoding="utf-8")
    run.run()
    assert calls == [None] and run.summary_path.exists()


@pytest.mark.parametrize("has_extension", [False, True])
def test_round8_extension_requires_config_only_for_its_own_rollouts(tmp_path, monkeypatch, has_extension):
    source = tmp_path / "round8"
    baseline = source / "X-R"
    (baseline / "checkpoints").mkdir(parents=True)
    root = tmp_path / "extension"
    root.mkdir()
    profile = root / "input_profile.toml"
    profile.write_bytes(run_round13.profile_bytes("base5", 0, False))
    calls = []
    monkeypatch.setattr(train.TrainingRun, "_learn", lambda self, source: calls.append(len(self.history)))
    with use_profile(profile):
        for step in from_rest_extension.CHECKPOINTS:
            last = _write_checkpoint(baseline / "checkpoints", step)
        (baseline / "final.zip").write_bytes(last.read_bytes())
        (baseline / "training_summary.json").write_text(json.dumps({
            "id": "X-R", "trial": "D", "status": "success", "smoke": False,
            "speed_kmh": 30, "map_seeds": [0], "actual_stage_timesteps": from_rest_extension.BASELINE_STEPS,
            "checkpoints": from_rest_extension.CHECKPOINTS, "model_sha256": train._sha256_file(last),
        }), encoding="utf-8")
        (baseline / "effective_config.json").write_text(json.dumps({
            "environment": environment.env_description("X", (0,), 30), "trial": "D",
            "ppo": {"rl_seed": 0, "net_arch": {"pi": [256, 256], "vf": [256, 256]}},
        }), encoding="utf-8")
        from_rest_extension._prepare(source, root, "X-R", profile)
        if has_extension:
            _write_checkpoint(root / "X-R/checkpoints", from_rest_extension.EXTENSION_STEPS[0])
            with pytest.raises(ValueError, match=r"Restore .*effective_config\.json"):
                from_rest_extension._train(root, "X-R", smoke=True)
            assert not calls and not (root / "X-R/training_summary.json").exists()
        else:
            from_rest_extension._train(root, "X-R", smoke=True)
            assert calls == [len(from_rest_extension.CHECKPOINTS)]


@pytest.mark.parametrize("args, mode, weight, suffix", [
    ([], "current", 0.05, ""),
    (["--heading-mode", "current"], "current", 0.05, ""),
    (["--heading-mode", "off"], "off", 0.05, "_heading_off"),
    (["--heading-mode", "predicted"], "predicted", 0.05, "_heading_predicted"),
    (["--heading-mode", "predicted", "--heading-weight", "0.025"],
     "predicted", 0.025, "_heading_predicted_heading_weight_0.025"),
])
def test_round13_cli_preserves_profile_and_separates_output(tmp_path, monkeypatch, args, mode, weight, suffix):
    root = tmp_path / f"round13_trial_D{suffix}" / "X-R"
    runs = []
    evaluations = []
    monkeypatch.setattr(run_round13, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(sys, "argv", ["run_round13", "--direction", "X-R", "--trial", "D", *args])
    monkeypatch.setattr(train.TrainingRun, "run", lambda self: runs.append(self))
    monkeypatch.setattr(run_round13, "_evaluate_final", lambda *a, **kw: evaluations.append(kw))
    with use_profile(root / "input_profile.toml"):
        run_round13.main()
    run, = runs
    evaluation, = evaluations
    assert run.root == root / "roach"
    assert run.heading_mode == evaluation["heading_mode"] == mode
    assert run.heading_weight == evaluation["heading_weight"] == weight
    assert run.heading_reward_enabled == (mode != "off")
    assert (root / "input_profile.toml").read_bytes() == run_round13._profile(False, trial="D")


@pytest.mark.parametrize("smoke", [False, True])
@pytest.mark.parametrize("photo15_h1000", [False, True])
def test_round13_photo15_cli(tmp_path, monkeypatch, smoke, photo15_h1000):
    name = "round13_smoke" if smoke else "round13"
    args = ["run_round13", "--direction", "X-L", "--heading-mode", "predicted", "--heading-weight", "0.05"]
    if smoke:
        args.append("--smoke")
    expected = run_round13.profile_bytes("photo15", 0, smoke)
    if photo15_h1000:
        args.append("--photo15-h1000")
        name += "_photo15_h1000"
        expected = expected.replace(b"horizon = 500", b"horizon = 1000")
    else:
        expected = expected.replace(b"lateral_accel_reward_enabled = true", b"lateral_accel_reward_enabled = false")
    root = tmp_path / f"{name}_heading_predicted" / "X-L"
    runs, evaluations = [], []
    monkeypatch.setattr(run_round13, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(train.TrainingRun, "run", lambda self: runs.append(self))
    monkeypatch.setattr(run_round13, "_evaluate_final", lambda *a, **kw: evaluations.append(kw))
    with use_profile(root / "input_profile.toml"):
        run_round13.main()
        assert environment.base_selection().profile.train_env_config["horizon"] == (1000 if photo15_h1000 else 500)
    run, = runs
    evaluation, = evaluations
    assert (root / "input_profile.toml").read_bytes() == expected
    assert run.lookahead_config["lateral_accel_reward_enabled"] is evaluation["photo15_h1000"] is photo15_h1000
    assert run.heading_mode == evaluation["heading_mode"] == "predicted"
    assert run.heading_weight == evaluation["heading_weight"] == 0.05
    assert (run.n_envs, run.n_steps, run.requested) == (4, 16 if smoke else 4096, 128 if smoke else 600_000)


def test_round13_photo15_rejects_cpu_trial(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "run_round13", "--direction", "X-L", "--trial", "D", "--photo15-h1000",
        "--output-root", str(tmp_path), "--phase", "evaluate",
    ])
    with pytest.raises(SystemExit) as error:
        run_round13.main()
    assert error.value.code == 2
    assert "not allowed with argument --trial" in capsys.readouterr().err


@pytest.mark.parametrize("flags, mode, weight", [
    ([], "off", 0.0),
    (["--heading-reward-enabled"], "current", 0.0),
    (["--heading-reward-enabled", "--heading-weight", "0.025"], "current", 0.025),
    (["--heading-mode", "predicted"], "predicted", 0.05),
])
def test_train_cli_legacy_switch_and_new_mode(tmp_path, monkeypatch, flags, mode, weight):
    runs = []
    monkeypatch.setattr(train.TrainingRun, "run", lambda self: runs.append(self))
    assert train.main(["--id", "P", "--output-root", str(tmp_path), *flags]) == 0
    run, = runs
    assert (run.heading_mode, run.heading_weight) == (mode, weight)
