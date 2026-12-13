"""Live checks of the 296-value LPPO observation, both rewards and fixed-scene acceptance."""

from contextlib import closing
from hashlib import sha256
import json
import math

from metadrive.constants import DEFAULT_AGENT
from metadrive.engine.engine_utils import engine_initialized, get_engine, get_global_config
import numpy as np
from PIL import Image
import pytest

from experiments.scs_transfer.lppo_env import env_description, evaluate, make_env


@pytest.mark.parametrize("scene, positions", [
    ("01", [(35, 3.5)]), ("02", [(35, 4.9)]), ("07", [(35, 3.5), (85, 0)]),
])
def test_same_static_placements_and_lppo_observation(scene, positions):
    previous = get_global_config()
    settings = env_description(scene)
    assert not engine_initialized() and get_global_config() is previous
    json.dumps(settings, allow_nan=False)
    assert settings["observation_space"]["shape"] == [296]
    assert settings["action_space"]["shape"] == [2]
    assert settings["vehicle_max_speed_kmh"] == 80 and settings["horizon"] == 1100
    assert settings["host"]["map_config"]["config"] == "S"
    assert settings["host"]["map_config"]["lane_num"] == 2
    with closing(make_env(scene)) as env:
        for seed in (11, None):
            obs, info = env.reset(seed=seed)
            ego = env.agent
            assert info["env_seed"] == 0 and ego.speed_km_h == 0 and ego.max_speed_km_h == 80
            assert ego.lane_index[2] == 0 and ego.position == pytest.approx((5, 3.5))
            assert np.all(env.action_space.low == -1) and np.all(env.action_space.high == 1)
            actors = (env.engine.static_pedestrian_manager.pedestrians if scene == "02"
                      else env.engine.lead_vehicle_manager.vehicles)
            for actor, position in zip(actors, positions, strict=True):
                assert actor.position == pytest.approx(position)
                np.testing.assert_array_equal(actor.velocity, [0, 0])
            assert env.observation_space.contains(obs) and obs.shape == (296,)
            assert ego.config["side_detector"]["num_lasers"] == 40 and ego.config["lidar"]["distance"] == 70
            side = env.engine.get_sensor("side_detector").perceive(
                ego, env.engine.physics_world.static_world, num_lasers=40, distance=50,
            )
            np.testing.assert_allclose(obs[:40], side.cloud_points)
            assert obs[43] > 0 and obs[44] == pytest.approx(3 * obs[43])
            np.testing.assert_allclose(obs[46:56], ego.navigation.get_navi_info())
            lidar = env.observations[DEFAULT_AGENT]
            assert actors[0] in lidar.detected_objects and obs[-240:].min() < 1
            np.testing.assert_array_equal(obs[-240:], lidar.cloud_points)


def test_linear_lane_terms_and_checkpoint_distance():
    with closing(make_env("01")) as env:
        _, info = env.reset()
        assert info["safety_reward"] == pytest.approx(0.125 - 0.7)
        for y, speed, factor in [(0, 10, 1), (0.875, 21, 0.5), (0, 21, 1)]:
            env.reset()
            ego = env.agent
            ego.set_position((6, y))
            ego.set_velocity((speed / 3.6, 0))
            _, reward, terminated, truncated, info = env.step([0, 0])
            assert not terminated and not truncated and ego.lane_index[2] == 1
            assert info["safety_reward"] == pytest.approx(0.625 * factor - 0.7 * max(0, 1 - ego.speed_km_h / 20))
            checkpoint = (10, 1.75)
            progress = math.dist((6, y), checkpoint) - math.dist(ego.position, checkpoint)
            assert reward == info["task_reward"] == pytest.approx(0.2 * ego.speed_km_h / 80 + 0.3 * progress)


@pytest.mark.parametrize("scene, position, failure", [
    ("01", (32, 3.5), "crash_vehicle"), ("02", (32, 3.95), "crash_human"), ("07", (10, 5), "out_of_road"),
])
def test_first_contact_or_road_departure_terminates_with_safety_penalty(scene, position, failure):
    with closing(make_env(scene)) as env:
        env.reset()
        env.agent.set_position(position)
        env.agent.set_velocity((4, 0))
        _, task, terminated, truncated, info = env.step([0, 0])
        assert terminated and not truncated and info[failure]
        assert info["safety_reward"] == -2000 and info["total_cost"] == 1
        assert task == info["task_reward"] and abs(task) < 1
        env.reset()
        env.episode_lengths[DEFAULT_AGENT] = 1099
        _, _, terminated, truncated, info = env.step([0, 0])
        assert not terminated and truncated and info["max_step"] and info["safety_reward"] > -1


class _PoseProbe:
    def __init__(self):
        self.poses = iter([(35, 0), (43, 0), (55, 3.5), (93, 3.5), None])

    def predict(self, observation, *, deterministic):
        assert deterministic and observation.shape == (296,)
        ego = get_engine().agent_manager.active_agents[DEFAULT_AGENT]
        pose = next(self.poses)
        if pose is None:
            lane = ego.navigation.final_lane
            pose = lane.position(lane.length - 1, 0)
        ego.set_position(pose)
        ego.set_heading_theta(0)
        return np.zeros(2, dtype=np.float32), None


def test_common_two_participant_acceptance_and_arrival_bonus(tmp_path):
    gif = tmp_path / "episode.gif"
    result = evaluate(_PoseProbe(), "07", gif_path=gif)
    json.dumps(result, allow_nan=False)
    rows = result["step_trace"]
    assert result["goal_reached"] and result["acceptance_passed"]
    assert result["total_cost"] == 0 and not result["ever_contact"] and not result["out_of_road"]
    assert [actor["pass_step"] for actor in result["participants"]] == [2, 4]
    assert result["total_task_reward"] == math.fsum(row["task_reward"] for row in rows[1:])
    assert result["total_safety_reward"] == math.fsum(row["safety_reward"] for row in rows[1:])
    assert rows[-1]["task_reward"] == pytest.approx(300 * (1 - 0.9 * 5 / 1100), abs=0.001)
    assert result["gif_metadata"]["sha256"] == sha256(gif.read_bytes()).hexdigest()
    with Image.open(gif) as image:
        assert image.n_frames == len(rows) == 6
