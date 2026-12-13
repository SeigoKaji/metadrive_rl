"""Live checks of the static SafeMetaDrive scenes and deterministic SR-CRPO evaluation."""

from contextlib import closing
from hashlib import sha256
import json

from metadrive.constants import DEFAULT_AGENT
from metadrive.engine.engine_utils import engine_initialized, get_engine, get_global_config
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv
import numpy as np
from PIL import Image
import pytest

from experiments.scs_transfer.sr_crpo_env import env_description, evaluate, make_env


@pytest.mark.parametrize("scene, positions", [
    ("01", [(35, 3.5)]), ("02", [(35, 4.9)]), ("07", [(35, 3.5), (85, 0)]),
])
def test_static_layout_and_native_lidar_across_worker_resets(scene, positions):
    previous = get_global_config()
    settings = env_description(scene)
    assert not engine_initialized() and get_global_config() is previous
    json.dumps(settings, allow_nan=False)
    assert settings["observation_space"]["shape"] == [259]
    assert settings["action_space"]["shape"] == [2]
    assert settings["host"]["map_config"]["config"] == "S"
    assert settings["host"]["map_config"]["lane_num"] == 2
    assert settings["host"]["traffic_density"] == settings["host"]["accident_prob"] == 0
    with closing(make_env(scene)) as env:
        assert isinstance(env, SafeMetaDriveEnv)
        assert type(env).reward_function is SafeMetaDriveEnv.reward_function
        assert type(env).done_function is SafeMetaDriveEnv.done_function
        assert env.config["use_lateral_reward"] and env.config["horizon"] == 1000
        assert env.action_space.shape == (2,)
        assert np.all(env.action_space.low == -1) and np.all(env.action_space.high == 1)
        for seed in (5, None):
            observation, info = env.reset(seed=seed)
            assert info["env_seed"] == 0 and env.agent.speed_km_h == 0
            assert env.agent.lane_index[2] == 0 and env.agent.position == pytest.approx((5, 3.5))
            assert env.observation_space.contains(observation)
            actors = (env.engine.static_pedestrian_manager.pedestrians if scene == "02"
                      else env.engine.lead_vehicle_manager.vehicles)
            expected_traffic = [env.agent] if scene == "02" else [env.agent, *actors]
            assert set(env.engine.traffic_manager.vehicles) == set(expected_traffic)
            lidar = env.observations[DEFAULT_AGENT]
            assert actors[0] in lidar.detected_objects
            np.testing.assert_array_equal(observation[-240:], lidar.cloud_points)
            assert observation[-240:].min() < 1
            if scene == "07":
                assert actors[1] not in lidar.detected_objects
                env.agent.set_position((50, 3.5))
            _, _, terminated, truncated, info = env.step([0, 0])
            assert not (terminated or truncated) and info["cost"] == 0
            if scene == "07":
                assert actors[1] in lidar.detected_objects
            for actor, position in zip(actors, positions, strict=True):
                assert actor.position == pytest.approx(position)
                np.testing.assert_array_equal(actor.velocity, [0, 0])


def test_pedestrian_cost_and_native_road_penalty_each_reset():
    with closing(make_env("02")) as env:
        env.reset()
        env.agent.set_position((32, 3.95))
        env.agent.set_velocity((4, 0))
        _, _, terminated, truncated, info = env.step([0, 0])
        assert terminated and not truncated and info["crash_human"] and not info["out_of_road"]
        assert info["cost"] == info["total_cost"] == 1

        env.reset()
        env.agent.set_position((10, 5))
        _, reward, terminated, truncated, info = env.step([0, 0])
        assert terminated and not truncated and info["out_of_road"] and not info["crash"]
        assert reward == -5 and info["cost"] == info["total_cost"] == 1


def test_other_and_overlapping_collision_flags_cost_one_per_step():
    with closing(make_env("01")) as env:
        for flag in ("crash_object", "crash_building", "crash_sidewalk"):
            env.reset()
            setattr(env.agent, flag, True)
            cost, info = env.cost_function(DEFAULT_AGENT)
            assert cost == info["cost"] == info["total_cost"] == 1
            env.agent.crash_human = True
            cost, info = env.cost_function(DEFAULT_AGENT)
            assert cost == info["cost"] == 1 and info["total_cost"] == 2


class _PoseProbe:
    """Set controlled poses to test the evaluator independently of policy quality."""

    def __init__(self, contact):
        self.poses = iter([(35, 3.5 if contact else 0), (43, 0), (55, 3.5), (93, 3.5), None])

    def predict(self, observation, *, deterministic):
        assert deterministic and observation.shape == (259,)
        ego = get_engine().agent_manager.active_agents[DEFAULT_AGENT]
        pose = next(self.poses)
        if pose is None:
            lane = ego.navigation.final_lane
            pose = lane.position(lane.length - 1, 0)
        ego.set_position(pose)
        ego.set_heading_theta(0)
        return np.zeros(2, dtype=np.float32), None


@pytest.mark.parametrize("contact", [False, True])
def test_goal_after_vehicle_contact_is_not_a_clean_drive(tmp_path, monkeypatch, contact):
    from experiments.scs_transfer.policy_a_visuals import _PolicyAFrames

    titles = []
    decorate = _PolicyAFrames.decorate_panel

    def check_title(frames, image, telemetry):
        titles.append(frames.title)
        return decorate(frames, image, telemetry)

    monkeypatch.setattr(_PolicyAFrames, "decorate_panel", check_title)
    gif = None if contact else tmp_path / "episode.gif"
    result = evaluate(_PoseProbe(contact), "07", gif_path=gif)
    json.dumps(result, allow_nan=False)
    assert result["initial_speed_kmh"] == 0 and result["episode_length"] == 5
    assert result["goal_reached"] and result["terminated"] and not result["truncated"]
    assert result["termination_reason"] == "success" and not result["out_of_road"]
    assert result["ever_contact"] is contact
    assert result["total_cost"] == result["step_trace"][1]["cost"] == int(contact)
    assert result["acceptance_passed"] is not contact
    if gif is not None:
        assert [actor["pass_step"] for actor in result["participants"]] == [2, 4]
        assert result["gif_metadata"]["sha256"] == sha256(gif.read_bytes()).hexdigest()
        with Image.open(gif) as image:
            assert image.n_frames == len(result["step_trace"]) == 6
        assert set(titles) == {"07  |  SR-CRPO"}
    else:
        assert not titles and "gif_metadata" not in result
