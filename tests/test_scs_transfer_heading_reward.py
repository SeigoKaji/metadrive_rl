"""Verify heading shaping against the fixed X-course reference route."""

from contextlib import closing
import math

from metadrive.constants import DEFAULT_AGENT
import numpy as np
import pytest

from experiments.scs_transfer import environment
from experiments.scs_transfer.round12_preflight import OPTIONS, use_profile
from lookahead_learning.geometry import NonFiniteGeometryError
from project_paths import PROJECT_ROOT


PROFILE = (
    PROJECT_ROOT / "docs/cpu_metadrive_artifacts/ppo_round10_cpu_metadrive/standard_1s/A/input_profile.toml"
)
HEADING = {"heading_reward_enabled": True, "heading_weight": 0.05}
IDLE = np.zeros(2, dtype=np.float32)
STRAIGHT_YAW_OFFSET = math.radians(10)


@pytest.mark.parametrize(
    "ego_degrees, reference_degrees, expected_degrees",
    [(0, 0, 0), (30, 0, 30), (-30, 0, -30), (179, -179, -2), (-179, 179, 2), (180, 0, -180)],
)
def test_signed_shortest_heading_error(ego_degrees, reference_degrees, expected_degrees):
    class Straight:
        def heading_at(self, route_s):
            assert route_s == 12.5
            return math.radians(reference_degrees)

    details = environment._heading_reward_details(Straight(), 12.5, math.radians(ego_degrees), 0.1, None)
    assert details["applied"]
    assert details["skip_reason"] is None
    assert details["heading_error_rad"] == pytest.approx(math.radians(expected_degrees))
    assert details["weighted_reward"] == pytest.approx(-0.1 * math.radians(abs(expected_degrees)))


@pytest.mark.parametrize(
    "error, yaw, skip_reason",
    [(ValueError("route position unavailable"), 0.0, "invalid_projection"),
     (NonFiniteGeometryError("bad lane heading"), 0.0, "nonfinite_reference_heading"),
     (AssertionError("unused"), float("nan"), "nonfinite_ego_heading")],
)
def test_invalid_heading_geometry_is_recorded_without_fallback(error, yaw, skip_reason):
    class InvalidPath:
        def heading_at(self, _):
            raise error

    details = environment._heading_reward_details(InvalidPath(), 10.0, yaw, 0.05, None)
    assert not details["applied"]
    assert details["skip_reason"] == skip_reason
    assert details["heading_ref_rad"] is None and details["heading_error_rad"] is None
    assert details["weighted_reward"] == 0.0


@pytest.mark.parametrize("weight", [-0.01, float("nan"), float("inf"), -float("inf"), True, "0.05"])
def test_rejects_invalid_heading_weight_even_when_disabled(weight):
    with pytest.raises(ValueError, match="heading_weight"):
        environment.make_env("X", (0,), 0, heading_weight=weight)


def test_heading_switch_is_a_boolean():
    with pytest.raises(ValueError, match="heading_reward_enabled"):
        environment.make_env("X", (0,), 0, heading_reward_enabled=1)


def _record_right_course(heading_options):
    with closing(environment.make_env("X", (0,), 0, **OPTIONS, **heading_options)) as env:
        observation, info = env.reset(seed=0)
        rows = [(observation, 0.0, False, False, info)]
        vehicle = env.unwrapped.agent
        path = env.geometry.path
        vehicle.set_heading_theta(path.heading_at(env.geometry.spawn_s_m) + STRAIGHT_YAW_OFFSET)
        rows.extend(env.step(action) for action in (
            IDLE, np.array([0.1, 0.3], dtype=np.float32), np.array([-0.2, 0.6], dtype=np.float32),
        ))

        env.reset(seed=0)
        path = env.geometry.path
        vehicle = env.unwrapped.agent
        goal_s = path.total_length - 0.75
        vehicle.set_position(path.position_at(goal_s))
        vehicle.set_heading_theta(path.heading_at(goal_s) + STRAIGHT_YAW_OFFSET)
        rows.append(env.step(IDLE))

        env.reset(seed=0)
        vehicle = env.unwrapped.agent
        vehicle.set_heading_theta(env.geometry.spawn_heading_rad + STRAIGHT_YAW_OFFSET)
        env.unwrapped.episode_lengths[DEFAULT_AGENT] = env.unwrapped.config["horizon"] - 1
        rows.append(env.step(IDLE))
        return rows


def test_effective_heading_option_preserves_observations_and_existing_rewards():
    with use_profile(PROFILE):
        control = environment.env_description("X", (0,), 0, **OPTIONS)
        assert environment.env_description("X", (0,), 0, **OPTIONS, heading_weight=0.05) == control
        treatment = environment.env_description("X", (0,), 0, **OPTIONS, **HEADING)
        assert treatment.pop("heading_reward") == {"enabled": True, "weight": 0.05}
        assert treatment == control
        control_rows = _record_right_course({})
        disabled_rows = _record_right_course({"heading_weight": 0.05, "heading_reward_enabled": False})
        treatment_rows = _record_right_course(HEADING)

    for old, disabled, new in zip(control_rows, disabled_rows, treatment_rows, strict=True):
        np.testing.assert_array_equal(old[0], disabled[0])
        np.testing.assert_array_equal(old[0], new[0])
        assert new[0].shape == (280,)
        assert old[2:4] == disabled[2:4] == new[2:4]
        before, off, after = [row[4]["scs_transfer"] for row in (old, disabled, new)]
        assert off == before
        after = {**after, "rewards": dict(after["rewards"])}
        details = after.pop("heading_reward_details")
        heading_reward = after["rewards"].pop("heading")
        assert heading_reward == details["weighted_reward"]
        assert after == before
        assert new[1] == pytest.approx(math.fsum(new[4]["scs_transfer"]["rewards"].values()))
        assert new[1] - old[1] == pytest.approx(heading_reward)

    reset, stopped, _, _, arrival, timeout = treatment_rows
    stopped_measurements = stopped[4]["scs_transfer"]
    assert stopped_measurements["previous_speed_kmh"] == 0.0
    # Contact settling can introduce a small motion on the first neutral step.
    assert stopped_measurements["speed_kmh"] < 0.1
    stopped_heading = stopped_measurements["heading_reward_details"]
    assert stopped_heading["applied"]
    assert stopped_heading["weighted_reward"] == pytest.approx(-0.05 * STRAIGHT_YAW_OFFSET, abs=1e-6)
    assert arrival[1:4] == (10.0, True, False)
    assert timeout[2:4] == (False, True)
    for row, expected in ((reset, "reset"), (arrival, "terminal"), (timeout, "truncated")):
        details = row[4]["scs_transfer"]["heading_reward_details"]
        assert details["skip_reason"] == expected
        assert not details["applied"] and details["weighted_reward"] == 0.0


@pytest.mark.parametrize(
    "seed, different_lane_index, lane_fraction",
    [(0, (">>>", "1X2_0_", 2), 0.25), (5, ("-1X1_0_", "1X0_0_", 2), 0.5)],
)
def test_heading_uses_fixed_arc_tangent_even_on_a_different_lane(seed, different_lane_index, lane_fraction):
    with use_profile(PROFILE), closing(environment.make_env("X", (seed,), 0, **OPTIONS, **HEADING)) as env:
        env.reset(seed=0)
        route = env.geometry
        path = route.path
        headings = []
        for fraction in (0.25, 0.75):
            position = path.position_at(route.turn_start_m + fraction * (route.turn_end_m - route.turn_start_m))
            along = route.project(position).route_s_m
            details = environment._heading_reward_details(path, along, 0.0, 0.05, None)
            lane = path.lanes[route.turn_index]
            expected_heading = lane.heading_theta_at(along - route.turn_start_m)
            assert details["reference_s_m"] == pytest.approx(along)
            assert details["heading_ref_rad"] == pytest.approx(expected_heading)
            headings.append(details["heading_ref_rad"])
        assert abs(headings[1] - headings[0]) > 0.5

        host = env.unwrapped
        wrong_lane = host.current_map.road_network.get_lane(different_lane_index)
        vehicle = host.agent
        long = wrong_lane.length * lane_fraction
        vehicle.set_position(wrong_lane.position(long, 0.0))
        vehicle.set_heading_theta(wrong_lane.heading_theta_at(long))
        _, _, terminated, truncated, info = env.step(IDLE)
        assert not terminated and not truncated
        assert vehicle.lane_index == different_lane_index
        assert wrong_lane not in path.lanes
        measured = info["scs_transfer"]
        details = measured["heading_reward_details"]
        assert details["reference_s_m"] == measured["progress_reward_details"]["route_s_m"]
        assert route.turn_start_m < details["reference_s_m"] < route.turn_end_m
        assert details["heading_ref_rad"] == pytest.approx(path.heading_at(details["reference_s_m"]))
        assert details["ego_heading_rad"] == vehicle.heading_theta
        assert abs(details["heading_error_rad"]) > 0.2
        assert details["applied"] and details["weighted_reward"] < 0.0


def test_heading_can_run_with_prediction_reward_disabled(tmp_path):
    profile = tmp_path / "without_prediction.toml"
    source = PROFILE.read_text(encoding="utf-8")
    assert "prediction_reward_enabled = true" in source
    profile.write_text(source.replace("prediction_reward_enabled = true", "prediction_reward_enabled = false"),
                       encoding="utf-8")
    with use_profile(profile), closing(environment.make_env("X", (0,), 0, **OPTIONS, **HEADING)) as env:
        env.reset(seed=0)
        env.unwrapped.agent.set_heading_theta(env.geometry.spawn_heading_rad + STRAIGHT_YAW_OFFSET)
        _, reward, terminated, truncated, info = env.step(IDLE)
        assert not terminated and not truncated
        terms = info["scs_transfer"]["rewards"]
        assert terms["prediction"] == 0.0
        assert terms["heading"] < 0.0
        assert reward == pytest.approx(math.fsum(terms.values()))
