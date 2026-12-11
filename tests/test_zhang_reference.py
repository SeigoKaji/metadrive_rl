"""Verify that a real Trial D episode shares the avoidance path across its consumers."""

from contextlib import closing
import math

import numpy as np
import pytest

from configs.experiment_config import load_experiment_config
from experiments.scs_transfer import environment
from experiments.scs_transfer.run_policy_a import RECIPE_TRIAL_D, _profile, environment_options
from experiments.scs_transfer.zhang_reference import build_zhang_reference, zhang_planner_description
from lookahead_learning.geometry import project_to_path, sample_route_points


@pytest.fixture
def trial_d(tmp_path, monkeypatch, request):
    profile = tmp_path / "input_profile.toml"
    data = _profile(True, RECIPE_TRIAL_D)
    if getattr(request, "param", False):
        data = data.replace(b"lateral_accel_reward_enabled = false", b"lateral_accel_reward_enabled = true")
    profile.write_bytes(data)
    selection = load_experiment_config(profile, allow_continuous_actions=True)
    monkeypatch.setattr(environment, "base_selection", lambda: selection)
    return environment_options(RECIPE_TRIAL_D)


@pytest.mark.parametrize(
    ("map_name", "scene", "trial_d"),
    [("S", "01", False), ("S", "02", False), ("S", "07", False), ("SSS", "07", True)],
    indirect=["trial_d"],
)
def test_zhang_path_is_rebuilt_and_used_by_observations_and_rewards(trial_d, map_name, scene):
    with closing(environment.make_env(
        map_name, (0,), 0, **trial_d, participant_scene=scene, avoidance_reference="zhang",
    )) as env:
        observation, info = env.reset()
        path = env.avoidance_path
        road = env.geometry.path
        assert observation.shape == (310,)
        assert env.observation_space.contains(observation)
        assert env.env.reference_path is path
        assert env.unwrapped.roach_speed_profile.path is path
        assert env.env.navigation_path is road and path is not road
        assert info["scs_transfer"]["tracking_s_m"] == pytest.approx(0.0)
        points_m = environment.base_selection().profile.lookahead_config["route_point_distances_m"]
        start_y = env.unwrapped.agent.position[1]
        y_at_stop = path.position_at(30.0)[1]
        assert abs(y_at_stop - start_y) > 0.25
        if scene == "07":
            assert path.position_at(79.0)[1] == pytest.approx(start_y, abs=0.2)

        # The stored route uses arc length. Its projection and heading must
        # agree at an interior point of the actual optimized cubic.
        s_test = 15.0
        p = path.position_at(s_test)
        projected = project_to_path(path, p)
        assert projected.s_proj == pytest.approx(s_test, abs=5e-5)
        assert projected.lateral_m == pytest.approx(0.0, abs=5e-5)

        ego = env.unwrapped.agent
        ego.set_position((20.0, start_y))
        ego.set_velocity((5.0, 0.0))
        action = np.array([0.0, 0.1], dtype=np.float32)
        # Refresh the pre-step speed snapshot at the moved pose before checking
        # prediction. Otherwise the injected velocity looks like acceleration.
        _, _, terminated, truncated, _ = env.step(action)
        assert not (terminated or truncated)
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        assert not (terminated or truncated)
        lookahead = info["lookahead_learning"]
        measured = info["scs_transfer"]
        tracking_s = measured["tracking_s_m"]
        position = lookahead["state_after"]["position_xy"]
        heading = lookahead["state_after"]["heading_theta"]
        projection = project_to_path(path, position)
        road_projection = project_to_path(road, position)
        assert lookahead["S_proj_after"] == tracking_s == pytest.approx(projection.s_proj)
        assert measured["reference_s_m"] == pytest.approx(road_projection.s_proj)
        assert tracking_s != pytest.approx(road_projection.s_proj)
        route_points = sample_route_points(path, position, heading, projection, distances_m=points_m)
        assert lookahead["route_point_observation"] == pytest.approx(route_points.observation)
        preview = lookahead["post_step"]["preview"]
        assert preview["q_xy"] == pytest.approx(path.position_at(preview["s_goal_m"]))
        lateral = preview["lateral_reference"]
        if environment.base_selection().profile.lookahead_config["lateral_accel_reward_enabled"]:
            assert lateral["kappa_abs_max_inv_m"] == pytest.approx(
                path.max_abs_curvature(lateral["s_proj_m"], lateral["s_goal_m"]),
            )
        else:
            assert lateral is None
        prediction = lookahead["prediction"]
        assert lookahead["prediction_goal_xy"] == pytest.approx(path.position_at(prediction["s_goal_m"]))
        assert measured["heading_reward_details"]["heading_ref_rad"] == pytest.approx(path.heading_at(tracking_s))
        speed = measured["speed_reward_details"]
        assert speed["desired_speed_mps"] == pytest.approx(env.unwrapped.roach_speed_profile.target_at(tracking_s)[0])
        assert speed["desired_speed_mps"] < 60 / 3.6
        assert reward == pytest.approx(math.fsum(measured["rewards"].values()))
        env.reset()
        assert env.avoidance_path is not path
        assert env.avoidance_path.position_at(30.0) == pytest.approx(path.position_at(30.0))


def test_zhang_metadata_preserves_legacy_and_reports_the_requested_reference(trial_d):
    options = {**trial_d, "participant_scene": "01"}
    legacy = environment.env_description("S", (0,), 0, **options)
    avoidance = environment.env_description("S", (0,), 0, avoidance_reference="zhang", **options)
    assert avoidance == {**legacy, "avoidance_reference": "zhang", "avoidance_planner": zhang_planner_description()}
    with pytest.raises(ValueError, match="stationary participant scene"):
        environment.make_env("S", (0,), 0, avoidance_reference="zhang")


def test_zhang_uses_actual_occupied_lane_instead_of_the_scene_id(trial_d):
    with closing(environment.make_env("S", (0,), 0, **trial_d, participant_scene="01")) as env:
        env.reset()
        road = env.geometry.path
        host = env.unwrapped
        (stopped,) = host.engine.lead_vehicle_manager.vehicles
        lane_index = host.agent.lane_index
        nested = host.current_map.road_network.graph[lane_index[0]][lane_index[1]]
        adjacent = next(lane for lane in nested if lane.index != lane_index)
        longitudinal, _ = adjacent.local_coordinates(stopped.position)
        stopped.set_position(adjacent.position(longitudinal, 0.0))

        path = build_zhang_reference(host, road)
        assert path.total_length == pytest.approx(road.total_length - env.geometry.spawn_s_m)
        assert path.position_at(30.0)[1] == pytest.approx(host.agent.position[1])
