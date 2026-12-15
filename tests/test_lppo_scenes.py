"""Check the fixed LPPO scenes and step-balanced training in a single engine."""

from contextlib import closing

from metadrive.constants import DEFAULT_AGENT
import numpy as np
import pytest

from experiments.scs_transfer import lppo_scenes as scenes


STATIC_POSITIONS = {"01": [(35, 3.5)], "02": [(35, 4.9)], "07": [(35, 3.5), (85, 0)]}


def test_scene_catalog_and_groups():
    expected = ("01", "02", "07", "C-1", "C-5", "C-10", "X-R", "X-L")
    assert scenes.SCENES == expected
    assert scenes.GROUPS == {"A": expected[:3], "B": expected[3:6], "C": expected[6:], "D": expected}
    assert scenes.MAP_SEEDS == dict(zip(expected, (0, 0, 0, 1, 5, 10, 0, 5), strict=True))
    with pytest.raises(ValueError):
        scenes.make_scene("X")
    with pytest.raises(ValueError):
        scenes.make_training_env("X")


@pytest.mark.parametrize("group", "ABCD")
def test_group_spaces_and_counters(group):
    with closing(scenes.make_training_env(group)) as env:
        assert tuple(env.scene_steps) == scenes.GROUPS[group] and not any(env.scene_steps.values())
        assert env.observation_space.shape == (296,) and env.action_space.shape == (2,)
        assert env.reward_space.shape == (2,) and env.reward_space.dtype == np.float32
        assert env.config["horizon"] == 1100


def _check_start(env, scene, observation, info):
    static = scene in STATIC_POSITIONS
    block = "S" if static else scene[0]
    lanes = 2 if static else 3
    lane = 2 if scene == "X-R" else 0
    assert env.scene == scene and env.participant_scene == (scene if static else None)
    assert env.current_seed == info["env_seed"] == env.current_map.config["seed"] == scenes.MAP_SEEDS[scene]
    assert env.config["map"] == env.current_map.config["config"] == block
    assert env.current_map.config["lane_num"] == env.agent.navigation.get_current_lane_num() == lanes
    assert env.agent.lane_index[2] == lane and env.agent.speed_km_h == 0
    assert env.agent.max_speed_km_h == 80 and env.observation_space.contains(observation)
    assert env.config["traffic_density"] == env.config["accident_prob"] == 0
    cars = getattr(env.engine, "lead_vehicle_manager", None)
    people = getattr(env.engine, "static_pedestrian_manager", None)
    vehicles = cars.vehicles if cars else []
    pedestrians = people.pedestrians if people else []
    assert bool(pedestrians) == (scene == "02")
    assert set(env.engine.traffic_manager.vehicles) == {env.agent, *vehicles}
    for actor, position in zip(vehicles + pedestrians, STATIC_POSITIONS.get(scene, []), strict=True):
        assert actor.position == pytest.approx(position)
        np.testing.assert_array_equal(actor.velocity, [0, 0])


def test_joint_reset_and_step_match_every_individual_scene_including_shared_seeds():
    action = np.array([0, 1], dtype=np.float32)
    reference = {}
    for scene in scenes.SCENES:
        with closing(scenes.make_scene(scene)) as env:
            assert env.config["start_seed"] == scenes.MAP_SEEDS[scene]
            observation, info = env.reset(seed=23)
            _check_start(env, scene, observation, info)
            next_obs, task, terminated, truncated, info = env.step(action)
            assert type(task) is float and task == info["task_reward"] and not (terminated or truncated)
            reference[scene] = (
                observation, next_obs, np.array([info["safety_reward"], task], dtype=np.float32),
                tuple(env.agent.navigation.checkpoints),
            )

    for group in scenes.GROUPS:
        with closing(scenes.make_training_env(group)) as env:
            _check_two_cycles(env, scenes.GROUPS[group], action, reference)


def _check_two_cycles(env, group_scenes, action, reference):
    maps = {}
    engine = None
    counts = dict.fromkeys(group_scenes, 0)
    for scene in group_scenes * 2:
        observation, info = env.reset(seed=17)
        _check_start(env, scene, observation, info)
        if engine is None:
            engine = env.engine
        assert env.engine is engine
        key = env.config["map"], env.current_seed
        assert env.current_map is maps.setdefault(key, env.current_map)
        start, expected_next, expected_reward, checkpoints = reference[scene]
        assert tuple(env.agent.navigation.checkpoints) == checkpoints
        np.testing.assert_array_equal(observation, start)
        next_obs, reward, terminated, truncated, info = env.step(action)
        assert env.reward_space.contains(reward) and not (terminated or truncated)
        np.testing.assert_array_equal(next_obs, expected_next)
        np.testing.assert_array_equal(reward, expected_reward)
        counts[scene] += 1
        assert env.scene_steps == counts


def test_shorter_episode_repeats_and_timeout_is_counted():
    with closing(scenes.make_training_env("C")) as env:
        env.reset()
        env.step([0, 0])
        env.step([0, 0])
        assert env.scene == "X-R"
        env.reset()
        env.episode_lengths[DEFAULT_AGENT] = 1099
        _, _, terminated, truncated, info = env.step([0, 0])
        assert not terminated and truncated and info["max_step"]
        assert env.scene_steps == {"X-R": 2, "X-L": 1}
        env.reset()
        assert env.scene == "X-L"


def test_training_reports_terminal_safety_and_task_in_priority_order():
    with closing(scenes.make_training_env("A")) as env:
        for scene, position, failure in (
            ("01", (32, 3.5), "crash_vehicle"), ("02", (32, 3.95), "crash_human"),
            ("07", (10, 5), "out_of_road"),
        ):
            env.reset()
            assert env.scene == scene
            env.agent.set_position(position)
            env.agent.set_velocity((4, 0))
            _, reward, terminated, truncated, info = env.step([0, 0])
            assert terminated and not truncated and info[failure]
            assert info["safety_reward"] == -2000 and info["total_cost"] == 1
            np.testing.assert_array_equal(reward, np.array([-2000, info["task_reward"]], dtype=np.float32))
