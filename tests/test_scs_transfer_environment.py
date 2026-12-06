"""Regression checks for SCS transfer speed settings and rewards."""

from contextlib import closing

import pytest

from experiments.scs_transfer.environment import env_description, make_env, speed_reward


@pytest.mark.parametrize("map_name, seed", [("SCS", 1), ("SXS", 0), ("X", 0), ("X", 5)])
def test_new_runs_record_separate_speed_settings(map_name, seed):
    config = env_description(map_name, (seed,), 30)
    assert config["host"]["vehicle_config"]["max_speed_km_h"] == 80.0
    assert config["speed_reward_reference_kmh"] == 60.0


def test_saved_runs_can_use_the_original_vehicle_speed_setting():
    config = env_description("SXS", (0,), 30, vehicle_max_speed_kmh=60.0)
    assert config["host"]["vehicle_config"]["max_speed_km_h"] == 60.0
    assert config["speed_reward_reference_kmh"] == 60.0

    with closing(make_env("SXS", (0,), 30, vehicle_max_speed_kmh=60.0)) as env:
        observation, _ = env.reset()
        assert env.unwrapped.agent.max_speed_km_h == 60.0
        assert observation[3] == pytest.approx(31 / 61)


@pytest.mark.parametrize("speed, expected", [(0.0, 0.0), (30.0, 0.05), (60.0, 0.1), (80.0, 0.1)])
@pytest.mark.parametrize("road_sign", [-1, 1])
def test_speed_reward_saturates_at_the_reference(speed, expected, road_sign):
    reward = speed_reward(speed, reward_reference_kmh=60.0, weight=0.1, road_sign=road_sign)
    assert reward == pytest.approx(expected * road_sign)
