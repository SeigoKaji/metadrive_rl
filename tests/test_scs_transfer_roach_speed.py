"""Calculation examples and Round 9 environment regression checks."""

from contextlib import closing
import json
import math

from metadrive.component.lane.circular_lane import CircularLane
from metadrive.component.lane.straight_lane import StraightLane
import numpy as np
import pytest

from experiments.scs_transfer import environment
from experiments.scs_transfer.evaluate import Case
from experiments.scs_transfer.roach_speed import RoachSpeedProfile, roach_speed_quality
from experiments.scs_transfer.train import ROUND8_CONDITIONS, _read_speed_compatible_config
from lookahead_learning.geometry import GeometryError, build_reference_route
from project_paths import PROJECT_ROOT


MAX_SPEED_MPS = 60.0 / 3.6
MAX_LATERAL_ACCEL_MPS2 = 0.8


def _arc(start, radius, *, heading=0.0, length=5.0, clockwise=False):
    phase = heading + math.pi / 2 * (1 if clockwise else -1)
    center = (start[0] - radius * math.cos(phase), start[1] - radius * math.sin(phase))
    return CircularLane(center, radius, phase, length / radius, clockwise=clockwise)


def _path(*lanes):
    metadata = [{"type": type(lane).__name__, "width_m": lane.width, "lane_count": 1} for lane in lanes]
    path = build_reference_route(lanes, metadata=metadata).path
    assert path.diagnostics.route_end
    return path


def _profile(*lanes):
    return RoachSpeedProfile(_path(*lanes), MAX_SPEED_MPS, MAX_LATERAL_ACCEL_MPS2)


def test_straight_target_has_101_samples_along_the_projected_route():
    profile = _profile(StraightLane((0, 0), (150, 0)))
    result = profile.evaluate((20, 1), 0.0, 0.1)
    assert result["reference_s_m"] == 20.0
    assert result["desired_speed_mps"] == MAX_SPEED_MPS
    assert result["sample_count"] == 101
    assert result["limiting_distance_m"] is None
    assert result["weighted_reward"] == 0.0


@pytest.mark.parametrize("radius, expected", [(100, 32.2), (70.5, 27.0), (34.1, 18.8), (20, 14.4), (17, 13.3)])
@pytest.mark.parametrize("clockwise", [True, False])
def test_curve_speed_limit_table(radius, expected, clockwise):
    desired, distance, curvature, _ = _profile(_arc((0, 0), radius, clockwise=clockwise)).target_at(0)
    assert distance == 0.0
    assert curvature == pytest.approx(1 / radius)
    assert round(desired * 3.6, 1) == expected


def test_example_one_braking_distance_outweighs_the_sharper_farther_curve():
    approach = StraightLane((0, 0), (20, 0))
    near = _arc(approach.end, 20, length=10)
    heading = near.heading_theta_at(near.length)
    between = StraightLane(near.end, near.end + 20 * np.array([math.cos(heading), math.sin(heading)]))
    far_radius = (10 / 3.6)**2 / MAX_LATERAL_ACCEL_MPS2
    far = _arc(between.end, far_radius, heading=heading)
    profile = _profile(approach, near, between, far)
    assert profile.path.lane_starts[-1] == pytest.approx(50.0)
    assert profile.target_at(profile.path.lane_starts[-1])[0] * 3.6 == pytest.approx(10.0)
    desired, distance, curvature, _ = profile.target_at(0)
    assert (round(desired * 3.6, 1), distance, curvature) == (35.3, 20.0, 0.05)


@pytest.mark.parametrize("distance, expected", [(100, 60), (80, 60), (60, 57.6), (40, 47.8),
                                               (20, 35.3), (10, 26.9), (0, 14.4)])
def test_example_two_target_speed_before_a_radius_20_m_curve(distance, expected):
    lanes = [StraightLane((0, 0), (distance, 0))] if distance else []
    profile = _profile(*lanes, _arc((distance, 0), 20))
    desired, _, _, _ = profile.target_at(0)
    assert round(desired * 3.6, 1) == expected


@pytest.mark.parametrize("speed_kmh, expected", [(0, 0.760), (5, 0.843), (10, 0.927), (14.4, 1.0),
                                                  (20, 0.907), (30, 0.740), (60, 0.240), (80, -0.093)])
def test_unweighted_roach_reward_examples(speed_kmh, expected):
    assert round(roach_speed_quality(speed_kmh / 3.6, 14.4 / 3.6, MAX_SPEED_MPS), 3) == expected


@pytest.mark.parametrize("speed_kmh, expected", [(10, 5 / 6), (20, 1), (30, 2 / 3), (60, -1 / 3)])
def test_asymmetric_reward_examples(speed_kmh, expected):
    for unit_scale in (1, 3.6):
        speeds = speed_kmh / unit_scale, 20 / unit_scale, 60 / unit_scale
        symmetric = roach_speed_quality(*speeds, lambda_over=0)
        assert symmetric == 1 - abs(speeds[0] - speeds[1]) / speeds[2]
        asymmetric = roach_speed_quality(*speeds, lambda_over=1)
        assert asymmetric == pytest.approx(expected)
        if speed_kmh <= 20:
            assert asymmetric == symmetric
        else:
            assert asymmetric < symmetric


def test_asymmetric_reward_with_zero_target():
    assert roach_speed_quality(0, 0, MAX_SPEED_MPS, lambda_over=1) == 1.0
    assert roach_speed_quality(MAX_SPEED_MPS, 0, MAX_SPEED_MPS, lambda_over=1) == -1.0


@pytest.mark.parametrize("reference", [0.0, -1.0, math.inf, math.nan])
def test_invalid_roach_speed_reference_is_rejected(reference):
    path = _path(StraightLane((0, 0), (20, 0)))
    with pytest.raises(ValueError, match="max_speed_mps"):
        RoachSpeedProfile(path, reference, MAX_LATERAL_ACCEL_MPS2)


@pytest.mark.parametrize("value", [-0.1, math.inf, -math.inf, math.nan, True, "1.0"])
def test_invalid_extra_overspeed_penalty_is_rejected(value):
    with pytest.raises(ValueError, match="speed_reward_lambda_over"):
        environment.make_env("X", (0,), 0, speed_reward_mode="roach_asymmetric", speed_reward_lambda_over=value)


def test_original_speed_reward_requires_zero_extra_overspeed_penalty():
    with pytest.raises(ValueError, match="requires roach_asymmetric"):
        environment.make_env("X", (0,), 0, speed_reward_mode="roach", speed_reward_lambda_over=1.0)


def test_short_route_uses_its_fractional_final_point_without_extrapolation():
    profile = _profile(StraightLane((0, 0), (10.25, 0)), _arc((10.25, 0), 20, length=0.25))
    desired, distance, curvature, count = profile.target_at(0)
    assert count == 12  # 0 m through 10 m, then the actual end at 10.5 m.
    assert distance == pytest.approx(10.5)
    assert curvature == pytest.approx(0.05)
    assert desired == pytest.approx(math.sqrt(4**2 + 2 * 2 * 10.5))
    assert profile.target_at(profile.path.total_length) == pytest.approx((4.0, 0.0, 0.05, 1))


def test_unknown_curve_radius_is_rejected():
    lane = _arc((0, 0), 20)
    path = _path(lane)
    lane.radius = math.nan
    with pytest.raises(GeometryError, match="radius.*finite"):
        RoachSpeedProfile(path, MAX_SPEED_MPS, MAX_LATERAL_ACCEL_MPS2)


@pytest.fixture
def five_point_profile(monkeypatch, tmp_path):
    source = PROJECT_ROOT / "lookahead_learning/examples/time_prediction_acceleration_lateral.toml"
    profile = tmp_path / "input.toml"
    text = source.read_text(encoding="utf-8")
    text = text.replace("[lookahead]\n", "[lookahead]\nroute_points_enabled = true\n")
    text = text.replace("discrete_action = true", "discrete_action = false")
    text = text.replace("prediction_reward_weight = 1.0", "prediction_reward_weight = 0.6")
    profile.write_text(text, encoding="utf-8")
    monkeypatch.setattr(environment, "BASE_PROFILE", profile)
    environment.base_selection.cache_clear()
    yield
    environment.base_selection.cache_clear()


@pytest.mark.parametrize("seed", [0, 5])
def test_round9_start_lane_observation_is_inserted_before_preview(five_point_profile, seed):
    traces = []
    for enabled in (False, True):
        options = {"speed_reward_mode": "roach", "road_speed_limit_kmh": 60.0, "start_lane_observation": enabled}
        settings = environment.env_description("X", (seed,), 0, **options)
        assert settings.get("start_lane_observation", False) is enabled
        with closing(environment.make_env("X", (seed,), 0, **options)) as env:
            obs, info = env.reset()
            dim = 280 if enabled else 277
            assert obs.shape == env.observation_space.shape == (dim,)
            assert info["lookahead_learning"]["observation_dim"] == dim
            if enabled:
                np.testing.assert_array_equal(obs[259:262], [0, 0, 1])
                np.testing.assert_array_equal(env.observation_space.low[259:262], [-1, -1, 0])
                np.testing.assert_array_equal(env.observation_space.high[259:262], [1, 1, 1])
            trace = [(obs, 0.0, False, False)]
            for _ in range(12):
                transition = env.step(np.array([0.1, 0.3], dtype=np.float32))
                assert env.observation_space.contains(transition[0])
                trace.append(transition[:4])
            traces.append(trace)
    for old, new in zip(*traces, strict=True):
        np.testing.assert_array_equal(old[0][:259], new[0][:259])
        np.testing.assert_array_equal(old[0][259:], new[0][262:])
        assert old[1:] == new[1:]
    assert abs(traces[1][-1][0][260]) > 0


@pytest.mark.parametrize("seed", [0, 5])
def test_round9_modes_change_only_the_speed_term_for_the_same_actions(five_point_profile, seed):
    results = {}
    for mode in ("legacy", "roach"):
        options = {"speed_reward_mode": mode, "road_speed_limit_kmh": 60.0, "vehicle_max_speed_kmh": 80.0}
        config = environment.env_description("X", (seed,), 0, **options)
        assert config["speed_reward_mode"] == mode
        assert config["road_speed_limit_kmh"] == config["speed_reward_reference_kmh"] == 60.0
        assert config["host"]["vehicle_config"]["max_speed_km_h"] == 80.0
        assert config["host"]["speed_reward"] == 0.1
        assert config["lookahead"]["max_lateral_accel"] == 0.8

        with closing(environment.make_env("X", (seed,), 0, **options)) as env:
            obs, info = env.reset()
            assert obs.shape == (277,)
            assert obs[3] == pytest.approx(1 / 81)
            assert info["scs_transfer"]["speed_kmh"] == 0.0
            assert env.unwrapped.agent.max_speed_km_h == 80.0
            lanes = env.unwrapped.current_map.road_network.get_all_lanes()
            assert {lane.speed_limit for lane in lanes} == {60.0}

            trace = [(obs, info["scs_transfer"]["rewards"], 0.0, False, False)]
            for _ in range(3):
                obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.5], dtype=np.float32))
                measured = info["scs_transfer"]
                terms = measured["rewards"]
                details = measured["speed_reward_details"]
                assert not terminated and not truncated
                assert details["actual_speed_mps"] == pytest.approx(measured["speed_kmh"] / 3.6)
                assert terms["speed"] == details["weighted_reward"]
                assert reward == pytest.approx(math.fsum(terms.values()))
                assert info["lookahead_learning"]["r_base"] == pytest.approx(terms["progress"] + terms["speed"])
                if mode == "roach":
                    assert details["limiting_distance_m"] > 0
                    quality = 1 - abs(details["actual_speed_mps"] - details["desired_speed_mps"]) / MAX_SPEED_MPS
                    assert terms["speed"] == pytest.approx(0.1 * quality)
                else:
                    assert terms["speed"] == pytest.approx(0.1 * measured["speed_kmh"] / 60.0)
                trace.append((obs, terms, reward, terminated, truncated))

            env.unwrapped.agent.set_position((5, 1000))
            obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
            assert terminated and not truncated and info["out_of_road"]
            assert reward == -200.0
            assert info["scs_transfer"]["speed_reward_details"]["skip_reason"] == "terminal"
            assert info["scs_transfer"]["rewards"]["speed"] == 0.0
            trace.append((obs, info["scs_transfer"]["rewards"], reward, terminated, truncated))
        results[mode] = trace

    for legacy, roach in zip(results["legacy"], results["roach"], strict=True):
        np.testing.assert_array_equal(roach[0], legacy[0])
        for term in ("progress", "lateral_accel", "prediction", "terminal"):
            assert roach[1][term] == legacy[1][term]
        assert roach[2] - legacy[2] == pytest.approx(roach[1]["speed"] - legacy[1]["speed"])
        assert roach[3:] == legacy[3:]


def test_saved_asymmetric_reward_changes_only_the_speed_term(five_point_profile, tmp_path):
    common = {"heading_reward_enabled": True, "heading_weight": 0.05, "progress_reward_mode": "target_route",
              "start_lane_observation": True, "arrival_reward_mode": "metadrive"}
    action = np.zeros(2, dtype=np.float32)
    config = tmp_path / "effective_config.json"
    control = environment.env_description("X", (0,), 0, **common, speed_reward_mode="roach")
    traces = []
    for value in (None, 0.0, 1.0):
        mode = "roach" if value is None else "roach_asymmetric"
        options = {**common, "speed_reward_mode": mode, "speed_reward_lambda_over": value or 0.0}
        description = environment.env_description("X", (0,), 0, **options)
        expected = {} if value is None else {"speed_reward_lambda_over": value}
        assert description == {**control, "speed_reward_mode": mode, **expected}
        config.write_text(json.dumps({"environment": description}), encoding="utf-8")
        case = Case("X-R", "X", 0, 0, "diagnostics", tmp_path / "final.zip", 0, 0,
                    condition=ROUND8_CONDITIONS["X-R"])
        assert _read_speed_compatible_config(config, **options)["environment"] == description
        if value is not None:
            with pytest.raises(ValueError, match="Speed reward lambda differs"):
                _read_speed_compatible_config(config, **{**options, "speed_reward_lambda_over": value + 1})
        metadata = case.metadata(tmp_path)
        assert metadata["speed_reward_mode"] == mode
        assert metadata.get("speed_reward_lambda_over") == value
        with closing(case.make_env()) as env:
            obs, info = env.reset(seed=0)
            trace = [(obs, 0.0, False, False, info)]
            trace.append(env.step(action))
            env.unwrapped.agent.set_velocity((1, 0), 70 / 3.6, in_local_frame=True)
            trace.append(env.step(action))
            env.unwrapped.agent.set_position(env.geometry.path.position_at(env.geometry.path.total_length - 0.75))
            trace.append(env.step(action))
        traces.append(trace)

    for index, (old, symmetric, asymmetric) in enumerate(zip(*traces, strict=True)):
        assert asymmetric[2:4] == symmetric[2:4] == old[2:4]
        np.testing.assert_array_equal(asymmetric[0], old[0])
        np.testing.assert_array_equal(symmetric[0], old[0])
        old_terms = old[4]["scs_transfer"]["rewards"]
        assert symmetric[1] == old[1]
        assert symmetric[4]["scs_transfer"]["rewards"] == old_terms
        new = asymmetric[4]["scs_transfer"]
        details = new["speed_reward_details"]
        assert details["speed_reward_mode"] == "roach_asymmetric"
        assert details["speed_reward_lambda_over"] == 1.0
        assert new["rewards"]["speed"] == details["weighted_reward"]
        for name in old_terms.keys() - {"speed"}:
            assert new["rewards"][name] == old_terms[name]
        if index == 2:
            overspeed_mps = details["actual_speed_mps"] - details["desired_speed_mps"]
            assert overspeed_mps > 0
            assert asymmetric[1] - old[1] == pytest.approx(-0.1 * overspeed_mps / MAX_SPEED_MPS)
        else:
            assert asymmetric[1] == old[1]
    assert traces[-1][-1][1:4] == (10.0, True, False)
