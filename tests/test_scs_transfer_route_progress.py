"""Check the Round 10 progress term on straight and curved lanes."""

from contextlib import closing
from dataclasses import replace
import json
import math

import numpy as np
import pytest

from experiments.scs_transfer import environment
from project_paths import PROJECT_ROOT


@pytest.mark.parametrize(
    "distance, offset, factor, expected",
    [(1, 0, 1, 1), (1, 0.875, 0.5, 0.5), (1, -0.875, 0.5, 0.5),
     (1, 1.75, 0, 0), (1, 2, 0, 0), (0, 0.875, 0.5, 0), (-1, 2, 0, -1)],
)
def test_progress_examples_on_a_3_5_m_lane(distance, offset, factor, expected):
    actual = environment.target_route_progress_reward(distance, offset, 3.5, 0.8)
    assert actual == pytest.approx((factor, 0.8 * expected))


@pytest.fixture
def continuous_five_point_profile(monkeypatch, tmp_path):
    source = PROJECT_ROOT / "lookahead_learning/examples/time_prediction_acceleration_lateral.toml"
    profile = tmp_path / "input.toml"
    data = source.read_text(encoding="utf-8")
    data = data.replace("[lookahead]\n", "[lookahead]\nroute_points_enabled = true\n")
    data = data.replace("discrete_action = true", "discrete_action = false")
    data = data.replace("prediction_reward_weight = 1.0", "prediction_reward_weight = 0.6")
    profile.write_text(data, encoding="utf-8")
    monkeypatch.setattr(environment, "BASE_PROFILE", profile)
    environment.base_selection.cache_clear()
    yield
    environment.base_selection.cache_clear()


@pytest.mark.parametrize("seed", [0, 5])
def test_fixed_progress_projection_is_continuous_at_both_intersection_joins(seed):
    with closing(environment.make_env("X", (seed,), 0, progress_reward_mode="target_route")) as env:
        env.reset()
        route = env.geometry
        for boundary in (route.turn_start_m, route.turn_end_m):
            before = route.project(route.path.position_at(boundary - 0.25))
            shared = route.project(route.path.position_at(boundary))
            after = route.project(route.path.position_at(boundary + 0.25))
            assert before.segment_index + 1 == after.segment_index
            assert before.route_s_m == pytest.approx(boundary - 0.25)
            assert shared.route_s_m == pytest.approx(boundary)
            assert after.route_s_m == pytest.approx(boundary + 0.25)
            assert abs(before.lateral_offset_m) < 1e-9
            assert abs(after.lateral_offset_m) < 1e-9

        for end, distance in ((0.0, -2.0), (route.total_length_m, 2.0)):
            x, y = route.path.position_at(end)
            heading = route.path.heading_at(end)
            outside = (x + distance * math.cos(heading), y + distance * math.sin(heading))
            assert route.project(outside).route_s_m == pytest.approx(end)


@pytest.mark.parametrize("seed", [0, 5])
def test_target_route_changes_only_the_progress_term(continuous_five_point_profile, seed):
    options = {"speed_reward_mode": "roach", "road_speed_limit_kmh": 60.0, "start_lane_observation": True}
    legacy_config = environment.env_description("X", (seed,), 0, **options)
    target_config = environment.env_description("X", (seed,), 0, progress_reward_mode="target_route", **options)
    assert target_config.pop("progress_reward_mode") == "target_route"
    assert target_config == legacy_config

    traces = {}
    for mode in ("current_lane", "target_route"):
        with closing(environment.make_env("X", (seed,), 0, progress_reward_mode=mode, **options)) as env:
            observation, info = env.reset()
            assert observation.shape == (280,)
            assert info["scs_transfer"]["rewards"]["progress"] == 0
            if mode == "target_route":
                assert info["scs_transfer"]["progress_reward_details"]["skip_reason"] == "reset"
            trace = [(observation, 0.0, info["scs_transfer"]["rewards"], False, False)]

            vehicle = env.unwrapped.agent
            lane = env.geometry.path.lanes[0]
            # Start each trace 0.875 m from the lane centre to activate the lateral factor.
            vehicle.set_position(lane.position(5.0, -0.875 if seed == 0 else 0.875))
            for _ in range(3):
                action = np.asarray([0.0, 0.5], dtype=np.float32)
                observation, reward, terminated, truncated, info = env.step(action)
                measured = info["scs_transfer"]
                terms = measured["rewards"]
                assert not terminated and not truncated
                assert reward == pytest.approx(math.fsum(terms.values()))
                assert info["lookahead_learning"]["r_base"] == pytest.approx(terms["progress"] + terms["speed"])
                if mode == "target_route":
                    report = measured["progress_reward_details"]
                    assert report["route_s_m"] == measured["reference_s_m"]
                    assert report["lateral_offset_m"] == measured["lateral_offset_m"]
                    assert report["lane_width_m"] == 3.5
                    assert report["lateral_factor"] == pytest.approx(0.5, abs=1e-6)
                    assert report["delta_s_m"] > 0
                    assert terms["progress"] == pytest.approx(report["delta_s_m"] * report["lateral_factor"])
                    assert terms["progress"] == report["weighted_reward"]
                trace.append((observation, reward, terms, terminated, truncated))

            env.reset()
            vehicle = env.unwrapped.agent
            route = env.geometry
            approach = route.turn_start_m - 0.5
            vehicle.set_position(route.path.position_at(approach))
            vehicle.set_heading_theta(route.path.heading_at(approach))
            vehicle.set_velocity_km_h([24.0, 0.0], in_local_frame=True)
            for _ in range(2):
                observation, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
                terms = info["scs_transfer"]["rewards"]
                assert not terminated and not truncated
                assert reward == pytest.approx(math.fsum(terms.values()))
                trace.append((observation, reward, terms, terminated, truncated))
            assert terms["lateral_accel"] < 0

            vehicle.set_position((5, 1000))
            observation, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
            assert terminated and not truncated and info["out_of_road"]
            assert reward == -200.0
            terms = info["scs_transfer"]["rewards"]
            assert terms["progress"] == 0.0
            if mode == "target_route":
                assert info["scs_transfer"]["progress_reward_details"]["skip_reason"] == "terminal"
            trace.append((observation, reward, terms, terminated, truncated))

            _, info = env.reset()
            assert info["scs_transfer"]["speed_kmh"] == 0.0
            assert info["scs_transfer"]["reference_s_m"] == pytest.approx(5.0)
            assert info["scs_transfer"]["rewards"]["progress"] == 0.0
        traces[mode] = trace

    legacy, target = traces["current_lane"], traces["target_route"]
    assert 0 < target[1][2]["progress"] < legacy[1][2]["progress"]
    for before, after in zip(legacy, target, strict=True):
        np.testing.assert_array_equal(before[0], after[0])
        for term in ("speed", "lateral_accel", "prediction", "terminal"):
            assert before[2][term] == after[2][term]
        assert after[1] - before[1] == pytest.approx(after[2]["progress"] - before[2]["progress"])
        assert before[3:] == after[3:]


@pytest.mark.parametrize(
    "target_lane, out_of_road, legacy_reward, neutral_reward, metadrive_reward, success",
    [(True, False, 10.0, 0.0, 10.0, True), (False, False, -200.0, 0.0, 10.0, False),
     (True, True, -200.0, -200.0, -200.0, False), (False, True, -200.0, -200.0, -200.0, False)],
)
def test_arrival_reward_modes_preserve_terminal_classification(
    continuous_five_point_profile, monkeypatch, target_lane, out_of_road, legacy_reward, neutral_reward,
    metadrive_reward, success,
):
    options = {
        "speed_reward_mode": "roach", "road_speed_limit_kmh": 60.0, "start_lane_observation": True,
        "progress_reward_mode": "target_route",
    }
    saved = environment.env_description("X", (5,), 0, **options)
    revised = environment.env_description("X", (5,), 0, arrival_reward_enabled=False, **options)
    assert revised.pop("arrival_reward_enabled") is False
    assert revised == saved
    metadrive = environment.env_description("X", (5,), 0, arrival_reward_mode="metadrive", **options)
    assert metadrive.pop("arrival_reward_mode") == "metadrive"
    assert metadrive == saved

    moving_rewards = []
    reward_modes = (
        ({}, legacy_reward),
        ({"arrival_reward_enabled": False}, neutral_reward),
        ({"arrival_reward_mode": "metadrive"}, metadrive_reward),
    )
    for arrival_options, expected_reward in reward_modes:
        with closing(environment.make_env("X", (5,), 0, **arrival_options, **options)) as env:
            env.reset()
            _, move_reward, terminated, truncated, _ = env.step(np.array([0.0, 0.5], dtype=np.float32))
            assert not terminated and not truncated
            moving_rewards.append(move_reward)
            host = env.unwrapped
            state_fn = host._target_lane_state
            with monkeypatch.context() as patch:
                patch.setattr(host, "_is_arrive_destination", lambda _vehicle: True)
                patch.setattr(host, "_is_out_of_road", lambda _vehicle: out_of_road)
                patch.setattr(host, "_target_lane_state",
                              lambda vehicle_id: replace(state_fn(vehicle_id), in_target_lane=target_lane))
                _, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
            assert terminated and not truncated
            assert bool(info["arrive_dest"]) is success
            assert bool(info["wrong_lane_arrival"]) is (not target_lane and not out_of_road)
            assert bool(info["out_of_road"]) is out_of_road
            assert reward == expected_reward
            assert info["scs_transfer"]["rewards"] == {
                "progress": 0.0, "speed": 0.0, "prediction": 0.0, "lateral_accel": 0.0,
                "terminal": expected_reward,
            }
    assert moving_rewards == [moving_rewards[0]] * len(reward_modes)


def test_metadrive_arrival_mode_round_trips_through_training_and_evaluation(continuous_five_point_profile, tmp_path):
    from experiments.scs_transfer.evaluate import Case
    from experiments.scs_transfer.train import Condition, _read_speed_compatible_config, _training_env

    mode = {"arrival_reward_mode": "metadrive"}
    condition = Condition("X-L", "X", (5,), 0, 600_000)
    description = environment.env_description("X", (5,), 0, **mode)
    config = tmp_path / "effective_config.json"
    config.write_text(json.dumps({"environment": description}), encoding="utf-8")
    assert _read_speed_compatible_config(config, **mode)["environment"] == description
    with pytest.raises(ValueError, match="Arrival reward mode differs"):
        _read_speed_compatible_config(config)

    with closing(_training_env(condition, 0, 0, {}, **mode)) as env:
        assert env.unwrapped.arrival_reward_mode == "metadrive"

    case = Case("X-L", "X", 5, 0, "comparison_x", tmp_path / "final.zip", 0, 0, condition=condition)
    assert case.metadata(tmp_path)["arrival_reward_mode"] == "metadrive"
    with closing(case.make_env()) as env:
        assert env.unwrapped.arrival_reward_mode == "metadrive"
