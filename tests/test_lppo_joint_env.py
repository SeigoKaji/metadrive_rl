"""Exercise scene changes at real LPPO episode boundaries in a single MetaDrive engine."""

from contextlib import closing

import numpy as np
import pytest

from experiments.scs_transfer import lppo_env, lppo_joint_env


POSITIONS = {"01": [(35, 3.5)], "02": [(35, 4.9)], "07": [(35, 3.5), (85, 0)]}


def _check_reset(env, scene, obs, info):
    assert env.participant_scene == scene and info["env_seed"] == 0
    assert env.agent.position == pytest.approx((5, 3.5)) and env.agent.speed_km_h == 0
    assert obs.shape == (296,) and env.observation_space.contains(obs)
    cars = getattr(env.engine, "lead_vehicle_manager", None)
    people = getattr(env.engine, "static_pedestrian_manager", None)
    vehicles = cars.vehicles if cars else []
    pedestrians = people.pedestrians if people else []
    if scene == "02":
        assert not vehicles and (cars is None or not cars.records)
    else:
        assert not pedestrians and (people is None or not people.records)
    assert set(env.engine.traffic_manager.vehicles) == {env.agent, *vehicles}
    for actor, expected in zip(vehicles + pedestrians, POSITIONS[scene], strict=True):
        assert actor.position == pytest.approx(expected)
        np.testing.assert_array_equal(actor.velocity, [0, 0])


def _drive_straight(env, scene):
    obs, info = env.reset(seed=13)
    _check_reset(env, scene, obs, info)
    observations, transitions = [obs], []
    for _ in range(lppo_env.HORIZON):
        obs, reward, terminated, truncated, info = env.step([0, 1])
        assert env.participant_scene == scene and reward == info["task_reward"]
        observations.append(obs)
        transitions.append((
            *env.agent.position, env.agent.speed_km_h, reward, info["safety_reward"], info["cost"],
            info["crash"], info["out_of_road"], info["arrive_dest"], terminated, truncated,
        ))
        if terminated or truncated:
            return np.stack(observations), np.asarray(transitions)
    pytest.fail("Episode exceeded the LPPO horizon")


def test_switches_match_individual_observations_rewards_poses_and_terminations():
    reference = {}
    for scene in POSITIONS:
        with closing(lppo_env.make_env(scene)) as env:
            reference[scene] = _drive_straight(env, scene)

    with closing(lppo_joint_env.make_env("C")) as env:
        counts = dict.fromkeys(POSITIONS, 0)
        assert env.scene_steps == counts
        engine = None
        # The longer pedestrian episode makes step balancing diverge from round robin.
        for _ in range(8):
            scene = min(counts, key=counts.__getitem__)
            observations, transitions = _drive_straight(env, scene)
            if engine is None:
                engine = env.engine
            assert env.engine is engine
            np.testing.assert_array_equal(observations, reference[scene][0])
            np.testing.assert_array_equal(transitions, reference[scene][1])
            counts[scene] += len(transitions)
            assert env.scene_steps == counts
            assert max(counts.values()) - min(counts.values()) <= lppo_env.HORIZON


@pytest.mark.parametrize("arm, scenes", [("B", ("01", "07")), ("C", ("01", "02", "07")), ("D", ("01", "02", "07"))])
def test_equal_counts_use_arm_order(arm, scenes):
    assert lppo_joint_env.TRAIN_SCENES[arm] == scenes
    with closing(lppo_joint_env.make_env(arm)) as env:
        assert env.scene_steps == dict.fromkeys(scenes, 0)
        for scene in scenes * 2:
            obs, info = env.reset()
            _check_reset(env, scene, obs, info)
            env.agent.set_position((10, 5))
            _, _, terminated, truncated, info = env.step([0, 0])
            assert terminated and not truncated and info["out_of_road"]
        assert env.scene_steps == dict.fromkeys(scenes, 2)


def test_timeout_sets_the_maximum_gap_and_shorter_episodes_repeat_the_other_scene():
    with closing(lppo_joint_env.make_env("B")) as env:
        env.reset()
        for step in range(1, lppo_env.HORIZON + 1):
            _, _, terminated, truncated, _ = env.step([0, 0])
            assert not terminated and bool(truncated) == (step == lppo_env.HORIZON)
            assert env.participant_scene == "01" and env.scene_steps == {"01": step, "07": 0}
        for _ in range(2):
            _drive_straight(env, "07")
            assert 0 < env.scene_steps["01"] - env.scene_steps["07"] < lppo_env.HORIZON


def test_single_scene_reference_arm_is_not_a_joint_training_arm():
    with pytest.raises(ValueError, match="Unsupported LPPO training arm"):
        lppo_joint_env.make_env("A")
