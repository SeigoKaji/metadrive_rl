"""Check the shared MetaDrive environment before collecting PPO rollouts."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from importlib.metadata import version
import json
import math
from pathlib import Path
import time

from gymnasium.spaces import Box
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from .environment import (
    MAX_SPEED_KMH,
    REWARD_KEYS,
    SPEED_REWARD_REFERENCE_KMH,
    env_description,
    make_env,
    speed_reward,
)


def _check_step(reward, info):
    measured = info["scs_transfer"]
    terms = measured["rewards"]
    assert set(terms) == set(REWARD_KEYS)
    assert math.isclose(reward, math.fsum(terms.values()), rel_tol=1e-7, abs_tol=1e-7)
    lookahead = info["lookahead_learning"]
    assert lookahead["r_pp"] == 0
    assert info["target_lane_cost"] == info["low_speed_penalty"] == info["timeout_penalty"] == 0
    assert math.isclose(lookahead["r_total"], reward, abs_tol=1e-10)
    assert lookahead["prediction"]["motion_model"] == "constant_acceleration"
    assert lookahead["prediction"]["effective_enabled"]
    assert lookahead["lateral_accel"]["effective_enabled"]
    return measured


def _straight_action(space, pedal: int = 0):
    if isinstance(space, Box):
        return np.array([0, pedal], dtype=space.dtype)
    return {-1: 1, 0: 4, 1: 7}[pedal]


def _initial_step(map_name, seed, speed_kmh, pedal):
    env = make_env(map_name, (seed,), speed_kmh)
    try:
        observation, initial = env.reset(seed=381)
        agent = env.unwrapped.agent
        velocity = agent.velocity
        body_heading = agent.heading
        assert math.isclose(agent.max_speed_km_h, MAX_SPEED_KMH)
        assert math.isclose(agent.speed_km_h, speed_kmh, abs_tol=2e-5)
        assert math.isclose(agent.last_speed, speed_kmh / 3.6, abs_tol=1e-5)
        np.testing.assert_allclose(velocity, (speed_kmh / 3.6) * body_heading, atol=1e-5)
        assert env.observation_space.contains(observation)
        assert initial["env_seed"] == seed
        assert math.isclose(observation[3].item(), (speed_kmh + 1) / (MAX_SPEED_KMH + 1), abs_tol=1e-6)
        assert math.isclose(initial["lookahead_learning"]["state_after"]["speed_m_s"], speed_kmh / 3.6, abs_tol=1e-5)
        observed_reset = initial["scs_transfer"]

        action = _straight_action(env.action_space, pedal)
        observation_next, reward, terminated, truncated, info = env.step(action)
        assert not terminated and not truncated and env.observation_space.contains(observation_next)
        measured = _check_step(reward, info)
        prediction = info["lookahead_learning"]["prediction"]
        expected_speed_reward = speed_reward(
            agent.speed_km_h, SPEED_REWARD_REFERENCE_KMH, env.unwrapped.config["speed_reward"], 1,
        )
        assert math.isclose(measured["rewards"]["speed"], expected_speed_reward, abs_tol=1e-10)
        assert math.isclose(measured["previous_speed_kmh"], speed_kmh, abs_tol=2e-5)
        assert math.isclose(
            measured["acceleration_mps2"], (measured["speed_kmh"] - speed_kmh) / 3.6 / 0.1, abs_tol=1e-4,
        )
        assert measured["rewards"]["lateral_accel"] == 0
        assert abs(measured["rewards"]["prediction"]) < 1e-3
        if prediction["valid"]:
            assert math.isclose(prediction["acceleration_mps2"], measured["acceleration_mps2"], abs_tol=1e-9)
        if speed_kmh == 30 and pedal == -1:
            assert prediction["valid"] and prediction["stopped"]
            assert prediction["end_speed_mps"] == 0.0
            assert 0 < prediction["moving_time_s"] < prediction["time_s"]
            assert prediction["distance_m"] >= 0
            assert math.isclose(
                prediction["distance_m"], measured["speed_kmh"] / 3.6 * prediction["moving_time_s"] / 2,
            )
        return {
            "map": map_name,
            "scenario_seed": seed,
            "requested_speed_kmh": speed_kmh,
            "vehicle_max_speed_kmh": agent.max_speed_km_h,
            "first_action": action.tolist() if isinstance(action, np.ndarray) else action,
            "reset_speed_observation_index": 3,
            "reset_speed_observation_value": observation[3].item(),
            "reset_velocity_mps": velocity.tolist(),
            "reset_state": observed_reset,
            "first_transition": measured,
            "first_transition_prediction": prediction,
            "reward": reward,
        }
    finally:
        env.close()


def _continuous_controls():
    env = make_env("SXS", (0,), 30)
    try:
        space = env.action_space
        if not isinstance(space, Box):
            return None
        assert space.shape == (2,) and space.dtype == np.dtype(np.float32)
        assert np.all(space.low == -1.0) and np.all(space.high == 1.0)
        records = []
        for controls in ((-0.25, 0.4), (0.25, -0.4)):
            env.reset()
            action = np.asarray(controls, dtype=space.dtype)
            assert space.contains(action)
            _, reward, terminated, truncated, info = env.step(action)
            assert not terminated and not truncated
            applied = [info["steering"], info["acceleration"]]
            np.testing.assert_array_equal(applied, action)
            np.testing.assert_array_equal(env.unwrapped.agent.current_action, action)
            measured = _check_step(reward, info)
            assert (measured["acceleration_mps2"] > 0) == (controls[1] > 0)
            records.append({"requested": action.tolist(), "applied": applied,
                            "acceleration_mps2": measured["acceleration_mps2"]})
        return records
    finally:
        env.close()


def _make_worker(rank):
    return Monitor(make_env("SCS", (1, 5, 10), 0, rank=rank))


def _parallel_seeds():
    vec_env = SubprocVecEnv([partial(_make_worker, rank) for rank in range(4)], start_method="fork")
    transitions = [Counter() for _ in range(4)]
    try:
        actions = np.stack([_straight_action(vec_env.action_space)] * vec_env.num_envs)
        for _ in range(3):
            vec_env.seed(1000)
            obs = vec_env.reset()
            assert obs.shape == (4, 262)
            _, rewards, dones, infos = vec_env.step(actions)
            for rank, (reward, done, info) in enumerate(zip(rewards, dones, infos)):
                assert not done
                assert info["env_seed"] == vec_env.reset_infos[rank]["env_seed"]
                # SubprocVecEnv uses float32 for its reward array.
                _check_step(info["lookahead_learning"]["r_total"], info)
                assert math.isclose(reward, math.fsum(info["scs_transfer"]["rewards"].values()), abs_tol=1e-7)
                transitions[rank][info["env_seed"]] += 1
        assert all(counts == {1: 1, 5: 1, 10: 1} for counts in transitions)
        usage = vec_env.env_method("seed_usage")
        assert all(counts == worker["steps"] for counts, worker in zip(transitions, usage))
        return usage
    finally:
        vec_env.close()


def _lateral_threshold():
    env = make_env("SXS", (0,), 30)
    rows = []
    try:
        neutral = _straight_action(env.action_space)
        for speed in (6.0, 30.0):
            env.reset()
            vehicle = env.unwrapped.agent
            path = env.geometry.path
            approach = env.geometry.turn_start_m - 0.5
            vehicle.set_position(path.position_at(approach))
            vehicle.set_heading_theta(path.heading_at(approach))
            vehicle.set_velocity_km_h([speed, 0.0], in_local_frame=True)
            # The first step seeds the wrapper's pre-action curvature snapshot.
            _, _, terminated, truncated, _ = env.step(neutral)
            assert not terminated and not truncated
            _, reward, terminated, truncated, info = env.step(neutral)
            assert not terminated and not truncated
            _check_step(reward, info)
            lateral = info["lookahead_learning"]["lateral_accel"]
            required = lateral["required_lateral_accel_mps2"]
            assert lateral["active"] and lateral["kappa_abs_max_inv_m"] > 0
            assert math.isclose(required, lateral["speed_post_mps"]**2 * lateral["kappa_abs_max_inv_m"])
            excess = max(0, required / 0.8 - 1)
            assert math.isclose(lateral["reward"], -0.1 * 0.1 * excess**2)
            assert (speed == 6) == (required <= 0.8)
            rows.append({"probe_speed_kmh": speed, **lateral})
        return rows
    finally:
        env.close()


def _speed_cap_and_terminal():
    cap_examples = {
        value: speed_reward(value, SPEED_REWARD_REFERENCE_KMH, 0.1, 1)
        for value in (0, 30, 59, 60, 75, 100)
    }
    assert cap_examples[59] < cap_examples[60] == cap_examples[75] == cap_examples[100]
    env = make_env("SXS", (0,), 0)
    try:
        neutral = _straight_action(env.action_space)
        throttle = _straight_action(env.action_space, 1)
        speed_probes = {}
        for label, probe_speed in (("above_cap", 75.0), ("above_vehicle_max_speed", 85.0)):
            env.reset()
            vehicle = env.unwrapped.agent
            # Seed the wrapper's pre-action state at the isolated probe speed.
            vehicle.set_velocity_km_h([probe_speed, 0.0], in_local_frame=True)
            _, _, terminated, truncated, _ = env.step(neutral)
            assert not terminated and not truncated
            _, reward, terminated, truncated, info = env.step(throttle)
            assert not terminated and not truncated
            measured = _check_step(reward, info)
            previous = measured["previous_speed_kmh"]
            speed = measured["speed_kmh"]
            assert speed > SPEED_REWARD_REFERENCE_KMH
            assert measured["rewards"]["speed"] == env.unwrapped.config["speed_reward"]
            assert (speed > previous) == (previous < MAX_SPEED_KMH)
            speed_probes[label] = {"probe_speed_kmh": probe_speed, **measured}

        env.reset()
        vehicle = env.unwrapped.agent
        vehicle.set_position((5, 50))
        _, reward, terminated, truncated, info = env.step(neutral)
        assert terminated and not truncated and info["out_of_road"]
        departure = _check_step(reward, info)
        assert departure["rewards"] == dict.fromkeys(REWARD_KEYS, 0.0) | {"terminal": -200.0}

        env.reset()
        vehicle = env.unwrapped.agent
        lane = env.geometry.path.lanes[-1]
        # Navigation switches its reference at the head of the final lane.
        vehicle.set_position(lane.position(2, 0.0))
        vehicle.set_heading_theta(lane.heading_theta_at(2))
        _, _, terminated, truncated, _ = env.step(neutral)
        assert not terminated and not truncated
        goal_s = lane.length - 1
        vehicle.set_position(lane.position(goal_s, 0.0))
        vehicle.set_heading_theta(lane.heading_theta_at(goal_s))
        _, reward, terminated, truncated, info = env.step(neutral)
        assert terminated and not truncated and info["arrive_dest"]
        arrival = _check_step(reward, info)
        assert arrival["rewards"] == dict.fromkeys(REWARD_KEYS, 0.0) | {"terminal": 10.0}

        env.reset()
        for _ in range(env.unwrapped.config["horizon"]):
            _, reward, terminated, truncated, info = env.step(neutral)
            if terminated or truncated:
                break
        assert not terminated and truncated and bool(info["max_step"])
        assert info["episode_length"] == env.unwrapped.config["horizon"]
        timeout = _check_step(reward, info)
        assert timeout["rewards"]["terminal"] == timeout["rewards"]["lateral_accel"] == timeout["rewards"]["prediction"] == 0
        return {"cap_function": cap_examples, **speed_probes, "out_of_road": departure,
                "arrival": arrival, "horizon": timeout}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_root / "preflight"
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    results = {
        "versions": {project: version(project) for project in ("metadrive-simulator", "stable-baselines3", "gymnasium", "torch")},
        "effective_config": env_description("SXS", (0,), 30),
        "initial_steps": [
            _initial_step(map_name, seed, speed, pedal)
            for map_name, seed in (("SCS", 1), ("SXS", 0), ("SXS", 1), ("X", 0), ("X", 5))
            for speed in ((0,) if map_name == "SCS" else (0, 30))
            for pedal in ((0, 1) if speed == 0 else (0, -1))
        ],
        "continuous_control_probes": _continuous_controls(),
        "parallel_scs_seed_usage": _parallel_seeds(),
        "lateral_threshold_checks": _lateral_threshold(),
        "reward_checks": _speed_cap_and_terminal(),
        "status": "passed",
        "elapsed_seconds": time.perf_counter() - start,
    }
    result_path = output / "preflight.json"
    temporary = result_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(result_path)
    print(f"Preflight passed in {results['elapsed_seconds']:.1f} seconds: {result_path}")


if __name__ == "__main__":
    main()
