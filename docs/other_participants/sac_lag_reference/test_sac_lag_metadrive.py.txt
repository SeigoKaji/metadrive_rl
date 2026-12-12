"""Live MetaDrive checks that participant collisions reach the SAC-Lag replay buffer as cost 1."""

from contextlib import closing
import tomllib

import gymnasium as gym
from metadrive.envs.metadrive_env import MetaDriveEnv
import numpy as np
import pytest


def test_stage2_profile_changes_only_lookahead_and_common_environment():
    from experiments.scs_transfer.run_policy_a import RECIPE_TRIAL_D, _profile
    from experiments.scs_transfer.train_sac_lag import stage_environment

    reference = tomllib.loads(_profile(False, RECIPE_TRIAL_D, participant_scene="02").decode())
    del reference["lookahead"]
    reference["environment"]["common"].update(
        horizon=1500, use_lateral_reward=False, driving_reward=1.0, speed_reward=0.1, success_reward=10.0,
        crash_vehicle_penalty=5.0, crash_object_penalty=5.0,
        crash_vehicle_done=False, crash_object_done=False, crash_human_done=False,
    )
    profile, options = stage_environment(2, "02")
    assert tomllib.loads(profile.decode()) == reference
    assert options == {"speed_reward_mode": "metadrive", "participant_scene": "02"}


@pytest.mark.parametrize(("assignment", "message"), [
    (b"[environment.common]\n", r"one \[environment\.common\] section"),
    (b"horizon = 500\n", r"\[environment\.common\]\.horizon"),
    (b"use_lateral_reward = true\n", r"\[environment\.common\]\.use_lateral_reward"),
])
@pytest.mark.parametrize("count", [0, 2])
def test_stage2_profile_rejects_missing_or_duplicate_inputs(monkeypatch, assignment, message, count):
    from experiments.scs_transfer import train_sac_lag
    from experiments.scs_transfer.run_policy_a import RECIPE_TRIAL_D, _profile

    source = _profile(False, RECIPE_TRIAL_D, participant_scene="02")
    source = source.replace(assignment, assignment * count)
    monkeypatch.setattr(train_sac_lag, "_profile", lambda *args, **kwargs: source)

    with pytest.raises(ValueError, match=message):
        train_sac_lag.stage_environment(2, "02")


@pytest.mark.parametrize(("section", "assignment", "message"), [
    ("common", b"speed_reward = 0.1\n", r"already defines settings to add: speed_reward"),
    ("train", b"horizon = 500\n", r"\[environment\.train\] overrides common settings: horizon"),
    ("evaluation", b"crash_human_done = true\n", r"\[environment\.evaluation\] overrides common settings: crash_human_done"),
])
def test_stage2_profile_rejects_conflicting_settings(monkeypatch, section, assignment, message):
    from experiments.scs_transfer import train_sac_lag
    from experiments.scs_transfer.run_policy_a import RECIPE_TRIAL_D, _profile

    source = _profile(False, RECIPE_TRIAL_D, participant_scene="02")
    header = f"[environment.{section}]\n".encode()
    source = source.replace(header, header + assignment)
    monkeypatch.setattr(train_sac_lag, "_profile", lambda *args, **kwargs: source)

    with pytest.raises(ValueError, match=message):
        train_sac_lag.stage_environment(2, "02")


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize(("scene", "collision", "lateral_position", "upstream_cost"), [
    ("01", "crash_vehicle", 3.5, 1.0), ("02", "crash_human", 3.95, 0.0), ("07", "crash_vehicle", 3.5, 1.0),
])
def test_participant_contact_is_one_cost_in_the_replay_buffer(
    tmp_path, monkeypatch, stage, scene, collision, lateral_position, upstream_cost,
):
    from configs.experiment_config import load_experiment_config
    from experiments.scs_transfer import environment
    from experiments.scs_transfer.safety_cost import SafetyCostInfo
    from experiments.scs_transfer.sac_lag import CostReplayBuffer
    from experiments.scs_transfer.train_sac_lag import stage_environment

    path = tmp_path / "input_profile.toml"
    content, options = stage_environment(stage, scene)
    path.write_bytes(content)
    selection = load_experiment_config(path, allow_continuous_actions=True)
    monkeypatch.setattr(environment, "base_selection", lambda: selection)

    with closing(SafetyCostInfo(environment.make_env("S", (0,), 0, **options))) as env:
        observation, _ = env.reset()
        observation_space, action_space = env.observation_space, env.action_space
        assert observation.shape == observation_space.shape == ((310,) if stage == 1 else (259,))
        raw = env.unwrapped
        assert raw.config["out_of_road_penalty"] == 5.0 and raw.config["out_of_road_done"]
        assert raw.config["start_lane_objective"] == "off"
        assert raw.config["horizon"] == (500 if stage == 1 else 1500)
        neutral = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        if stage == 2:
            raw.agent.set_velocity((70.0 / 3.6, 0.0))
        free_observation, free_reward, terminated, _, free_info = env.step(neutral)
        assert not terminated
        assert free_info["safety_cost"] == 0.0

        if stage == 2:
            assert "lookahead_learning" not in free_info
            assert raw.agent.max_speed_km_h == 80.0 and raw.agent.speed_km_h > 60.0
            now, _ = raw.agent.lane.local_coordinates(raw.agent.position)
            before, _ = raw.agent.lane.local_coordinates(raw.agent.last_position)
            assert free_reward == pytest.approx(now - before + 0.1 * raw.agent.speed_km_h / 80.0)

        ego = raw.agent
        ego.set_position((32.0, lateral_position))
        ego.set_velocity((4.0, 0.0))
        next_observation, reward, terminated, truncated, info = env.step(neutral)
        if stage == 2:
            assert [raw.config[f"{flag}_done"] for flag in ("crash_vehicle", "crash_object", "crash_human")] == [False] * 3
            assert reward == MetaDriveEnv.reward_function(raw, "default_agent")[0]
            assert reward == (-5.0 if collision == "crash_vehicle" else info["step_reward"])

    assert terminated == (stage == 1) and not truncated
    if stage == 1:
        assert reward == -20.0
    # MetaDrive's own cost omits pedestrians. The safety cost counts every participant.
    assert info["cost"] == upstream_cost
    assert info["safety_cost"] == 1.0
    assert info["safety_cost_components"] == {
        "crash_vehicle": collision == "crash_vehicle", "crash_object": False,
        "crash_human": collision == "crash_human", "out_of_road": False,
    }

    buffer = CostReplayBuffer(4, observation_space, action_space, device="cpu", n_envs=1)
    action = neutral.reshape(1, -1)
    buffer.add(observation[None], free_observation[None], action, np.asarray([0.0]), np.asarray([False]), [free_info])
    buffer.add(free_observation[None], next_observation[None], action, np.asarray([reward]), np.asarray([terminated]), [info])
    assert buffer.costs[:2, 0].tolist() == [0.0, 1.0]
    assert isinstance(action_space, gym.spaces.Box)
