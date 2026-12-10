"""Live environment checks for single curves and stationary participants."""

from contextlib import closing
import math
import tomllib

import gymnasium as gym
from metadrive.component.traffic_participants.pedestrian import Pedestrian
from metadrive.constants import DEFAULT_AGENT
import numpy as np
import pytest

from experiments.scs_transfer.environment import env_description, make_env
from project_paths import PROJECT_ROOT


def _neutral_action(env):
    if isinstance(env.action_space, gym.spaces.Discrete):
        return 4
    return np.zeros(env.action_space.shape, dtype=env.action_space.dtype)


@pytest.mark.parametrize("seed", [1, 5, 10])
def test_single_curve_uses_fixed_reset_lane_and_measured_rewards(seed):
    with closing(make_env("C", (seed,), 0, heading_reward_enabled=True, heading_weight=0.05)) as env:
        observation, info = env.reset()
        route = env.geometry
        assert env.observation_space.contains(observation)
        assert info["env_seed"] == seed
        assert route.path is env.env.reference_path
        assert route.lane_index == env.unwrapped.agent.lane_index
        assert info["scs_transfer"]["turn_region"] == "before"
        turn_middle = (route.turn_start_m + route.turn_end_m) / 2
        assert route.measure(route.path.position_at(turn_middle)).turn_footprint

        _, reward, terminated, truncated, info = env.step(_neutral_action(env))
        assert not (terminated or truncated)
        measured = info["scs_transfer"]
        assert measured["heading_reward_details"]["applied"]
        assert reward == pytest.approx(math.fsum(measured["rewards"].values()))


@pytest.mark.parametrize("scene, placements", [("01", [(30, 0)]), ("07", [(30, 0), (80, 1)])])
def test_stopped_vehicles_are_on_two_lane_straight_reference(scene, placements):
    settings = env_description("SSS", (0,), 0, participant_scene=scene)
    assert settings["participant_scene"] == scene
    assert settings["host"]["map_config"]["lane_num"] == 2
    if scene == "07":
        catalog = PROJECT_ROOT / "configs/scene_catalog/overtake_alternating.toml"
        variant = next(variant["env"] for variant in tomllib.loads(catalog.read_text())["variants"]
                       if variant["name"] == "stopped_d30_g50")
        assert settings["host"]["lead_vehicles"] == variant["lead_vehicles"]

    with closing(make_env("SSS", (0,), 0, participant_scene=scene, speed_reward_mode="roach")) as env:
        observation, info = env.reset()
        host = env.unwrapped
        route = env.geometry
        manager = host.engine.lead_vehicle_manager
        assert env.observation_space.contains(observation)
        assert route.path is env.env.reference_path
        assert route.turn_index is route.turn_start_m is route.turn_end_m is None
        assert route.turn_centerline.shape == (0, 2)
        assert route.lane_index[2] == 0
        assert info["scs_transfer"]["turn_region"] == "straight"
        assert [(record["distance_m"], record["lane_index"][2]) for record in manager.records] == placements

        ego_s = manager.route_progress(host.agent)
        positions = []
        for vehicle, (distance, lane_ordinal) in zip(manager.vehicles, placements, strict=True):
            assert manager.route_progress(vehicle) - ego_s == pytest.approx(distance)
            assert vehicle.lane_index[2] == lane_ordinal
            measurement = route.measure(vehicle.position)
            assert measurement.on_route_road and not measurement.turn_footprint
            assert measurement.in_target_lane == (lane_ordinal == 0)
            assert vehicle.speed_km_h == pytest.approx(0)
            positions.append(tuple(vehicle.position))

        _, reward, terminated, truncated, info = env.step(_neutral_action(env))
        assert not (terminated or truncated)
        assert [tuple(vehicle.position) for vehicle in manager.vehicles] == positions
        measured = info["scs_transfer"]
        assert measured["speed_reward_details"]["desired_speed_mps"] == pytest.approx(60 / 3.6)
        assert reward == pytest.approx(math.fsum(measured["rewards"].values()))

        env.reset()
        assert [tuple(vehicle.position) for vehicle in manager.vehicles] == positions


def test_stationary_pedestrian_is_placed_at_the_outer_lane_edge_and_seen_by_lidar():
    settings = env_description("SSS", (0,), 0, participant_scene="02")
    assert settings["participant_scene"] == "02"
    assert settings["host"]["map_config"]["lane_num"] == 2
    assert settings["host"]["static_pedestrian"] == {"distance_m": 30.0, "radius_m": 0.35, "height_m": 1.75}
    with closing(make_env("SSS", (0,), 0, participant_scene="02")) as env:
        for _ in range(3):
            observation, info = env.reset()
            host = env.unwrapped
            assert env.observation_space.contains(observation)
            assert info["env_seed"] == 0
            manager = host.engine.static_pedestrian_manager
            (pedestrian,) = manager.pedestrians
            assert isinstance(pedestrian, Pedestrian)
            assert host.engine.get_objects(lambda obj: isinstance(obj, Pedestrian)) == {pedestrian.id: pedestrian}
            assert tuple(pedestrian.position) == pytest.approx((35.0, 4.9))
            assert pedestrian.get_z() == pytest.approx(1.75 / 2)
            assert pedestrian.body.isStatic()
            dimensions = pedestrian.body.getShape(0).getHalfExtentsWithMargin()
            assert tuple(dimensions) == pytest.approx((0.35, 0.35, 0.875))
            assert pedestrian.velocity == pytest.approx((0.0, 0.0))
            (record,) = manager.records
            assert record["pedestrian_id"] == pedestrian.id
            assert record["lane_index"][2] == 0
            assert record["distance_m"] == pytest.approx(pedestrian.position[0] - host.agent.position[0])
            assert record["spawn_lateral_m"] == pytest.approx(-1.4)
            lidar = host.observations[DEFAULT_AGENT]
            assert pedestrian in lidar.detected_objects
            assert min(lidar.cloud_points) < 1.0

            _, _, terminated, truncated, _ = env.step(_neutral_action(env))
            assert not (terminated or truncated)
            assert tuple(pedestrian.position) == pytest.approx((35.0, 4.9))
            assert pedestrian.velocity == pytest.approx((0.0, 0.0))


def test_pedestrian_contact_ends_episode_as_a_human_collision():
    with closing(make_env("SSS", (0,), 0, participant_scene="02")) as env:
        env.reset()
        ego = env.unwrapped.agent
        # Approach the outer edge without touching either road boundary.
        ego.set_position((32.0, 3.95))
        ego.set_velocity((4.0, 0.0))
        _, _, terminated, truncated, info = env.step(_neutral_action(env))
        assert terminated and not truncated
        assert info["crash_human"]
        assert not info["crash_vehicle"]
        assert not info["out_of_road"]


@pytest.mark.parametrize(("scene", "collision", "lateral_position"), [
    ("01", "crash_vehicle", 3.5), ("02", "crash_human", 3.95), ("07", "crash_vehicle", 3.5),
])
def test_policy_a_collision_penalty_replaces_only_the_relevant_terminal_reward(
    tmp_path, monkeypatch, scene, collision, lateral_position,
):
    from configs.experiment_config import load_experiment_config
    from experiments.scs_transfer import environment
    from experiments.scs_transfer.run_policy_a import RECIPE_TRIAL_D, _profile, environment_options

    profile = _profile(True, RECIPE_TRIAL_D, participant_scene=scene, participant_collision_penalty=20)
    original = tomllib.loads(_profile(True, RECIPE_TRIAL_D).decode())
    penalty_key = f"{collision}_penalty"
    original["environment"]["common"][penalty_key] = 20.0
    assert tomllib.loads(profile.decode()) == original
    path = tmp_path / "input_profile.toml"
    path.write_bytes(profile)
    selection = load_experiment_config(path, allow_continuous_actions=True)
    monkeypatch.setattr(environment, "base_selection", lambda: selection)

    options = {**environment_options(RECIPE_TRIAL_D), "participant_scene": scene}
    assert env_description("SSS", (0,), 0, **options)["host"][penalty_key] == 20
    with closing(make_env("SSS", (0,), 0, **options)) as env:
        env.reset()
        ego = env.unwrapped.agent
        ego.set_position((32.0, lateral_position))
        ego.set_velocity((4.0, 0.0))
        _, reward, terminated, truncated, info = env.step(_neutral_action(env))
        assert terminated and not truncated
        assert info[collision] and not info["out_of_road"]
        assert info["scs_transfer"]["rewards"]["terminal"] == reward == -20


@pytest.mark.parametrize("map_name, seed, scene", [
    ("C", 1, "01"), ("SSS", 1, "07"), ("SSS", 1, "02"), ("SSS", 0, "03"),
])
def test_participant_scene_requires_supported_layout(map_name, seed, scene):
    with pytest.raises(ValueError, match="participant scene"):
        make_env(map_name, (seed,), 0, participant_scene=scene)
