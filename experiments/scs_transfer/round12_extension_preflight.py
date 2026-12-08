"""Check the 15-distance treatment on the trial A right-turn course."""

from __future__ import annotations

from contextlib import closing
from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lookahead_learning.geometry import ROUTE_POINT_DISTANCES_M

from . import environment
from .evaluate import EVALUATION_SEED
from .round8_settings import MAP_SEEDS
from .round11_followup2_audit import digest, equal, read
from .round12_extension import FIXED15, FIXED_POINT_DISTANCES_M, SMOKE_OUTPUT, _profile, control_trial_root
from .round12_preflight import (
    OPTIONS, POINT_DIM, ROLLOUT_STEPS, SPEED_INDEX, expected_fixed_points, use_profile,
)
from .run_round9 import SPAWN_SPEED_KMH, TARGET_LANES


CONDITION = "standard_1s"
TRIAL = "A"
DIRECTION = "X-R"
MAP_SEED = MAP_SEEDS[DIRECTION]


def _check_environment(control: Path, candidate: Path) -> None:
    saved = read(control.parent / "roach" / DIRECTION / "effective_config.json")["environment"]
    with use_profile(control):
        baseline = environment.env_description("X", (MAP_SEED,), SPAWN_SPEED_KMH, **OPTIONS)
    expected = deepcopy(saved)
    expected["source"]["path"] = str(control)
    equal(baseline, expected, "archived CPU control environment")

    distances = list(FIXED_POINT_DISTANCES_M)
    expected["source"].update(path=str(candidate), sha256=digest(candidate))
    expected["lookahead"]["route_point_distances_m"] = distances
    expected["route_points"]["distances_m"] = distances
    space = expected["observation_space"]
    extra_values = POINT_DIM * (len(distances) - len(ROUTE_POINT_DISTANCES_M))
    space["shape"][0] += extra_values
    space["low"].extend([0.0] * extra_values)
    space["high"].extend([1.0] * extra_values)
    with use_profile(candidate):
        treatment = environment.env_description("X", (MAP_SEED,), SPAWN_SPEED_KMH, **OPTIONS)
    equal(treatment, expected, "live treatment environment")
    equal(treatment["host"]["success_reward"], 10.0, "MetaDrive success reward")
    equal(treatment.get("target_speed_observation", False), False, "current target speed input")


def _trace(profile: Path, distances: tuple) -> list:
    rows = []
    with use_profile(profile), closing(
        environment.make_env("X", (MAP_SEED,), SPAWN_SPEED_KMH, **OPTIONS)
    ) as env:
        def capture(obs, reward, terminated, truncated, info):
            lookahead = info["lookahead_learning"]
            measured = info["scs_transfer"]
            state = lookahead["state_after"]
            vehicle = env.unwrapped.agent
            speed_obs = np.float32(np.clip((vehicle.speed_km_h + 1) / (vehicle.max_speed_km_h + 1), 0, 1))
            equal(obs[SPEED_INDEX], speed_obs, "native actual-speed observation")
            equal(env.observation_space.contains(obs), True, "observation space")
            equal(info["env_seed"], MAP_SEED, "map seed")
            equal(env.geometry.lane_index[-1], TARGET_LANES[DIRECTION], "target lane")
            equal(lookahead["lookahead_time_s"], 1.0, "time preview")
            equal(lookahead["prediction"]["weight"], 0.6, "prediction weight")
            equal(lookahead["r_pp"], 0.0, "pure pursuit reward")
            equal("target_speed_observation" in measured, False, "current target speed input")
            equal(lookahead["prediction"]["reward"], measured["rewards"]["prediction"], "prediction term")
            np.testing.assert_allclose(measured["speed_kmh"], math.hypot(*vehicle.velocity) * 3.6, rtol=1e-12)
            np.testing.assert_allclose(math.fsum(measured["rewards"].values()), reward, atol=1e-8)
            np.testing.assert_array_equal(obs[-POINT_DIM * len(distances):],
                                          expected_fixed_points(env.geometry.path, state, distances))
            applied = None if lookahead["action_env"] is None else tuple(map(float, vehicle.current_action))
            equal(applied, lookahead["action_env"], "applied action")
            rows.append((obs, dict(reward=reward, terminated=terminated, truncated=truncated, measured=measured,
                                   before=lookahead["state_before"], after=state, action=applied,
                                   prediction=lookahead["prediction"], lateral_accel=lookahead["lateral_accel"])))

        obs, info = env.reset(seed=EVALUATION_SEED)
        capture(obs, 0.0, False, False, info)
        equal(rows[0][1]["measured"]["speed_kmh"], SPAWN_SPEED_KMH, "standing reset")
        for _ in range(ROLLOUT_STEPS):
            capture(*env.step(np.array([0.0, 1.0], dtype=np.float32)))
            row = rows[-1][1]
            equal((row["terminated"], row["truncated"]), (False, False), "approach termination")
            equal(row["before"], rows[-2][1]["after"], "action timing")

        # Verify the actual MetaDrive arrival branch, with the vehicle just before the end of the route.
        env.reset(seed=EVALUATION_SEED)
        path = env.geometry.path
        route_s = path.total_length - 0.75
        vehicle = env.unwrapped.agent
        vehicle.set_position(path.position_at(route_s))
        vehicle.set_heading_theta(path.heading_at(route_s))
        capture(*env.step(np.zeros(2, dtype=np.float32)))
        terminal = rows[-1][1]
        equal((terminal["reward"], terminal["terminated"], terminal["truncated"]), (10.0, True, False), "arrival")
        equal(terminal["measured"]["rewards"], {
            "progress": 0.0, "speed": 0.0, "lateral_accel": 0.0, "prediction": 0.0, "terminal": 10.0,
        }, "arrival reward components")
    return rows


def _compare_observations(control, candidate, common_distances) -> int:
    unchanged = control.size - POINT_DIM * len(ROUTE_POINT_DISTANCES_M)
    equal(candidate.size, unchanged + POINT_DIM * len(FIXED_POINT_DISTANCES_M), "15-point observation")
    np.testing.assert_array_equal(control[:unchanged], candidate[:unchanged])
    old_points = control[unchanged:].reshape(-1, POINT_DIM)
    new_points = candidate[unchanged:].reshape(-1, POINT_DIM)
    for distance in common_distances:
        np.testing.assert_array_equal(old_points[ROUTE_POINT_DISTANCES_M.index(distance)],
                                      new_points[FIXED_POINT_DISTANCES_M.index(distance)])
    return unchanged


def preflight() -> dict:
    control = control_trial_root(CONDITION, TRIAL) / "input_profile.toml"
    with TemporaryDirectory(prefix="scs-round12-extension-preflight-") as scratch:
        candidate = Path(scratch) / "input_profile.toml"
        candidate.write_bytes(_profile(FIXED15, CONDITION, TRIAL))
        _check_environment(control, candidate)
        old_rows = _trace(control, ROUTE_POINT_DISTANCES_M)
        new_rows = _trace(candidate, FIXED_POINT_DISTANCES_M)
        candidate_digest = digest(candidate)

    common = sorted(set(ROUTE_POINT_DISTANCES_M).intersection(FIXED_POINT_DISTANCES_M))
    prefix = None
    for step, ((old_obs, old), (new_obs, new)) in enumerate(zip(old_rows, new_rows, strict=True)):
        prefix = _compare_observations(old_obs, new_obs, common)
        equal(new, old, (step, "physics, applied actions, and reward components"))
    penalties = sum(row["measured"]["rewards"]["prediction"] < 0 for _, row in old_rows)
    if not penalties:
        raise ValueError("Expected nonzero prediction penalties during the approach")
    return {
        "trial": TRIAL, "direction": DIRECTION, "condition": CONDITION, "reset_seed": EVALUATION_SEED,
        "map_seed": MAP_SEED, "control_profile_sha256": digest(control), "candidate_profile_sha256": candidate_digest,
        "paired_observations": len(old_rows), "paired_approach_steps": ROLLOUT_STEPS,
        "control_dimension": old_rows[0][0].size, "candidate_dimension": new_rows[0][0].size,
        "unchanged_prefix_dimension": prefix, "control_distances_m": list(ROUTE_POINT_DISTANCES_M),
        "candidate_distances_m": list(FIXED_POINT_DISTANCES_M), "common_distances_m": common,
        "actual_speed_observation_index": SPEED_INDEX, "target_speed_input": False,
        "steps_with_prediction_penalty": penalties, "prediction_horizon_s": 1.0, "prediction_weight": 0.6,
        "metadrive_arrival_reward": new_rows[-1][1]["reward"],
    }


def main() -> None:
    result = preflight()
    output = SMOKE_OUTPUT / FIXED15 / CONDITION / TRIAL / "preflight" / "observation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
