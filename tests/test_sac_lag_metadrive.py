"""Live MetaDrive checks that participant collisions reach the SAC-Lag replay buffer as cost 1."""

from contextlib import closing

import gymnasium as gym
import numpy as np
import pytest


@pytest.mark.parametrize(("scene", "collision", "lateral_position", "upstream_cost"), [
    ("01", "crash_vehicle", 3.5, 1.0), ("02", "crash_human", 3.95, 0.0), ("07", "crash_vehicle", 3.5, 1.0),
])
def test_participant_contact_is_one_cost_in_the_replay_buffer(
    tmp_path, monkeypatch, scene, collision, lateral_position, upstream_cost,
):
    from configs.experiment_config import load_experiment_config
    from experiments.scs_transfer import environment
    from experiments.scs_transfer.run_policy_a import RECIPE_TRIAL_D, _profile, environment_options
    from experiments.scs_transfer.safety_cost import SafetyCostInfo
    from experiments.scs_transfer.sac_lag import CostReplayBuffer

    path = tmp_path / "input_profile.toml"
    path.write_bytes(_profile(False, RECIPE_TRIAL_D, participant_scene=scene, participant_collision_penalty=20))
    selection = load_experiment_config(path, allow_continuous_actions=True)
    monkeypatch.setattr(environment, "base_selection", lambda: selection)
    options = {**environment_options(RECIPE_TRIAL_D), "participant_scene": scene}

    with closing(SafetyCostInfo(environment.make_env("S", (0,), 0, **options))) as env:
        observation, _ = env.reset()
        observation_space, action_space = env.observation_space, env.action_space
        neutral = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        free_observation, _, terminated, _, free_info = env.step(neutral)
        assert not terminated
        assert free_info["safety_cost"] == 0.0

        ego = env.unwrapped.agent
        ego.set_position((32.0, lateral_position))
        ego.set_velocity((4.0, 0.0))
        next_observation, reward, terminated, truncated, info = env.step(neutral)

    assert terminated and not truncated and reward == -20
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
    buffer.add(free_observation[None], next_observation[None], action, np.asarray([reward]), np.asarray([True]), [info])
    assert buffer.costs[:2, 0].tolist() == [0.0, 1.0]
    assert isinstance(action_space, gym.spaces.Box)
