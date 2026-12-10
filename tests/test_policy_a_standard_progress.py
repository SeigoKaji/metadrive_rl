"""Check Policy A progress against the live MetaDrive reward function."""

from contextlib import closing
import json

import gymnasium as gym
from metadrive.constants import DEFAULT_AGENT
from metadrive.envs.metadrive_env import MetaDriveEnv
import numpy as np
import pytest

from experiments.scs_transfer.environment import env_description, make_env
from experiments.scs_transfer.evaluate import Case


def _adjacent_lane_step(make_scene, lateral_offset_m):
    with closing(make_scene()) as env:
        initial_observation, _ = env.reset()
        host = env.unwrapped
        ego = host.agent
        lane = ego.navigation.current_ref_lanes[1]
        ego.set_position(lane.position(5.0, lateral_offset_m))
        ego.set_heading_theta(lane.heading_theta_at(5.0))
        ego.set_velocity([3.0, 0.0])
        action = 4 if isinstance(env.action_space, gym.spaces.Discrete) else np.zeros(2, dtype=np.float32)
        observation, _, terminated, truncated, info = env.step(action)
        assert not terminated and not truncated
        assert ego.lane_index[2] == 1

        width_m = ego.navigation.get_current_lane_width()
        previous_s_m, _ = lane.local_coordinates(ego.last_position)
        current_s_m, current_offset_m = lane.local_coordinates(ego.position)
        _, upstream_info = MetaDriveEnv.reward_function(host, DEFAULT_AGENT)
        upstream_speed = host.config["speed_reward"] * ego.speed_km_h / ego.max_speed_km_h
        measured = info["scs_transfer"]
        return {
            "delta_s_m": current_s_m - previous_s_m,
            "offset_m": current_offset_m,
            "lane_width_m": width_m,
            "reset_lane_offset_m": measured["lateral_offset_m"],
            "driving_weight": host.config["driving_reward"],
            "upstream_progress": upstream_info["step_reward"] - upstream_speed,
            "rewards": measured["rewards"],
            "initial_observation": initial_observation,
            "observation": observation,
        }


@pytest.mark.parametrize("lateral_offset_m, expected_factor", [(0.0, 1.0), (-0.65, 1.0 - 1.3 / 3.5)])
def test_native_lateral_progress_uses_adjacent_lane_centre(lateral_offset_m, expected_factor):
    options = {
        "participant_scene": "01", "speed_reward_mode": "roach", "start_lane_observation": True,
        "heading_reward_enabled": True, "heading_weight": 0.05,
    }
    standard = _adjacent_lane_step(
        lambda: make_env("SSS", (0,), 0, use_lateral_reward=True, **options), lateral_offset_m,
    )
    target_route = _adjacent_lane_step(
        lambda: make_env("SSS", (0,), 0, progress_reward_mode="target_route", **options), lateral_offset_m,
    )
    assert standard["delta_s_m"] > 0.0
    assert standard["offset_m"] == pytest.approx(lateral_offset_m, abs=1e-5)
    assert standard["lane_width_m"] == pytest.approx(3.5)
    assert abs(standard["reset_lane_offset_m"]) > standard["lane_width_m"] / 2
    progress = standard["rewards"].pop("progress")
    assert progress == pytest.approx(standard["upstream_progress"], abs=1e-12)
    assert progress == pytest.approx(standard["driving_weight"] * standard["delta_s_m"] * expected_factor)
    assert target_route["rewards"].pop("progress") == 0.0
    assert standard["rewards"] == target_route["rewards"]
    np.testing.assert_array_equal(standard["initial_observation"], target_route["initial_observation"])
    np.testing.assert_array_equal(standard["observation"], target_route["observation"])


def test_saved_lateral_reward_override_reproduces_the_host_config(tmp_path):
    legacy = env_description("C", (1,), 0)
    assert "use_lateral_reward" not in legacy
    assert "progress_reward_mode" not in legacy

    saved = env_description("C", (1,), 0, use_lateral_reward=True)
    assert saved["progress_reward_mode"] == "current_lane"
    assert saved["use_lateral_reward"] is saved["host"]["use_lateral_reward"] is True
    (tmp_path / "effective_config.json").write_text(json.dumps({"environment": saved}), encoding="utf-8")
    case = Case("P", "C", 1, 0, "diagnostics", tmp_path / "final.zip", 0, 0)
    with closing(case.make_env()) as env:
        assert env.unwrapped.config["use_lateral_reward"] is True
    assert case.metadata(tmp_path)["use_lateral_reward"] is True
