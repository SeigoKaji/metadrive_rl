"""Verify the 5-to-15 fixed-distance observation change against CPU Round 11."""

from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from copy import deepcopy
import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib

import numpy as np

from lookahead_learning.geometry import project_to_path

from . import environment
from .evaluate import EVALUATION_SEED
from .round8_settings import CHECKPOINTS, MAP_SEEDS
from .round11_followup2_audit import EVAL_SETTINGS, box_repr, digest, equal, read
from .run_round9 import SPAWN_SPEED_KMH, TARGET_LANES
from .run_round10_lookahead import ENVIRONMENT_OPTIONS, TRIALS
from .run_round12_fixed_points import (
    CONTROL_CONDITION, CONTROL_ROOT, DEFAULT_OUTPUT, FIXED_POINT_DISTANCES_M, _profile,
)


DISTANCE_KEY = "route_point_distances_m"
CONTROL_DISTANCES = (5.0, 25.0, 50.0, 75.0, 100.0)
COMMON_DISTANCES = (5.0, 25.0, 50.0, 100.0)
HORIZONS = [1.0, 2.0, 3.0, 4.0, 5.0]
ROUTE_SCALE_M = 100.0
NATIVE_DIM, START_LANE_DIM, POINT_DIM = 259, 3, 3
TIME_START = NATIVE_DIM + START_LANE_DIM
FIXED_START = TIME_START + POINT_DIM * len(HORIZONS)
CONTROL_DIM = FIXED_START + POINT_DIM * len(CONTROL_DISTANCES)
VARIANT_DIM = FIXED_START + POINT_DIM * len(FIXED_POINT_DISTANCES_M)
SPEED_INDEX = 3
ROLLOUT_STEPS = 50
OPTIONS = {**ENVIRONMENT_OPTIONS, "arrival_reward_enabled": True, "arrival_reward_mode": "metadrive"}


@contextmanager
def use_profile(profile: Path):
    previous = environment.BASE_PROFILE
    environment.BASE_PROFILE = profile.resolve()
    environment.base_selection.cache_clear()
    try:
        yield
    finally:
        environment.BASE_PROFILE = previous
        environment.base_selection.cache_clear()


def compare_profiles(control: Path, candidate: Path) -> None:
    old = tomllib.loads(control.read_text(encoding="utf-8"))
    new = tomllib.loads(candidate.read_text(encoding="utf-8"))
    equal(new["lookahead"].pop(DISTANCE_KEY), list(FIXED_POINT_DISTANCES_M), candidate)
    equal(new, old, candidate)
    for section in ("training", "evaluation"):
        equal(new[section]["device"], "cpu", (candidate, section))
    equal(new["evaluation"]["seed"], EVALUATION_SEED, candidate)
    equal(new["evaluation"]["deterministic"], True, candidate)


def expected_environment(control: dict, profile: Path) -> dict:
    expected = deepcopy(control)
    equal(control["route_points"], {
        "distances_m": list(CONTROL_DISTANCES),
        "feature_order": ["forward_x", "left_y", "valid"],
        "invalid_observation": [0.5, 0.5, 0.0],
        "normalization_scale_m": ROUTE_SCALE_M,
    }, (profile, "control route-point spec"))
    equal(control["lookahead"]["lookahead_times_s"], HORIZONS, profile)
    equal(control["lookahead"]["observation_normalization_m"], ROUTE_SCALE_M, profile)
    equal(control["lookahead"]["prediction_reward_weight"], 0.05, profile)
    equal(control["lookahead"]["prediction_reward_enabled"], True, profile)
    equal(control["lookahead"]["pp_weight"], 0.0, profile)
    equal(control["host"]["success_reward"], 10.0, profile)
    equal(control["arrival_reward_mode"], "metadrive", profile)
    equal(control.get("arrival_reward_enabled", True), True, profile)
    equal(control.get("target_speed_observation", False), False, profile)
    expected["source"].update(path=str(profile.resolve()), sha256=digest(profile))
    expected["lookahead"][DISTANCE_KEY] = list(FIXED_POINT_DISTANCES_M)
    expected["route_points"]["distances_m"] = list(FIXED_POINT_DISTANCES_M)
    space = expected["observation_space"]
    equal(space["shape"], [CONTROL_DIM], (profile, "control observation space"))
    equal(space["low"][FIXED_START:], [0.0] * (CONTROL_DIM - FIXED_START), profile)
    equal(space["high"][FIXED_START:], [1.0] * (CONTROL_DIM - FIXED_START), profile)
    space.update(shape=[VARIANT_DIM], low=space["low"][:FIXED_START] + [0.0] * (VARIANT_DIM - FIXED_START),
                 high=space["high"][:FIXED_START] + [1.0] * (VARIANT_DIM - FIXED_START))
    return expected


def compare_observations(control, candidate, location) -> None:
    old, new = np.asarray(control), np.asarray(candidate)
    equal(old.shape, (CONTROL_DIM,), location)
    equal(new.shape, (VARIANT_DIM,), location)
    np.testing.assert_array_equal(old[:FIXED_START], new[:FIXED_START], err_msg=str(location))
    old_points = old[FIXED_START:].reshape(-1, POINT_DIM)
    new_points = new[FIXED_START:].reshape(-1, POINT_DIM)
    for distance in COMMON_DISTANCES:
        np.testing.assert_array_equal(old_points[CONTROL_DISTANCES.index(distance)],
                                      new_points[FIXED_POINT_DISTANCES_M.index(distance)],
                                      err_msg=f"{location}, {distance:g} m")


def expected_fixed_points(path, state: dict, distances: tuple[float, ...]) -> np.ndarray:
    position = state["position_xy"]
    projection = project_to_path(path, position)
    heading = state["heading_theta"]
    points = []
    for distance in distances:
        if not projection.valid or projection.s_proj + distance > path.total_length:
            points.append((0.5, 0.5, 0.0))
            continue
        x, y = path.position_at(projection.s_proj + distance)
        dx, dy = x - position[0], y - position[1]
        forward = dx * math.cos(heading) + dy * math.sin(heading)
        left = -dx * math.sin(heading) + dy * math.cos(heading)
        points.append((0.5 + 0.5 * np.clip(forward / ROUTE_SCALE_M, -1, 1),
                       0.5 + 0.5 * np.clip(left / ROUTE_SCALE_M, -1, 1), 1.0))
    return np.asarray(points, dtype=np.float32).ravel()


def trace_right(profile: Path, distances: tuple[float, ...]):
    seed = MAP_SEEDS["X-R"]
    rows = []
    with use_profile(profile), closing(environment.make_env("X", (seed,), SPAWN_SPEED_KMH, **OPTIONS)) as env:
        def capture(obs, reward, terminated, truncated, info):
            lookahead = info["lookahead_learning"]
            measured = info["scs_transfer"]
            state = lookahead["state_after"]
            vehicle = env.unwrapped.agent
            speed = np.float32(np.clip((vehicle.speed_km_h + 1) / (vehicle.max_speed_km_h + 1), 0, 1))
            equal(env.observation_space.contains(obs), True, "observation space")
            equal(obs[SPEED_INDEX], speed, "native actual-speed input")
            np.testing.assert_allclose(measured["speed_kmh"], math.hypot(*vehicle.velocity) * 3.6, rtol=1e-12)
            equal(info["env_seed"], seed, "map seed")
            equal(env.geometry.lane_index[-1], TARGET_LANES["X-R"], "right-turn target lane")
            equal(lookahead["lookahead_times_s"], HORIZONS, "time previews")
            equal(lookahead["raw_observation_dim"], TIME_START, "host input dimension")
            equal(lookahead["time_preview_observation"], obs[TIME_START:FIXED_START].tolist(), "time inputs")
            equal(lookahead["route_point_observation"], obs[FIXED_START:].tolist(), "fixed points")
            np.testing.assert_array_equal(obs[FIXED_START:], expected_fixed_points(env.geometry.path, state, distances))
            equal("target_speed_observation" in measured, False, "target-speed switch")
            equal(lookahead["r_pp"], 0.0, "pure pursuit reward")
            points = lookahead["prediction"]["horizons"]
            equal([point["time_s"] for point in points], HORIZONS, "prediction horizons")
            equal(lookahead["prediction"]["weight"], 0.05, "prediction weight")
            valid = [point["reward"] for point in points if point["valid"]]
            equal(measured["rewards"]["prediction"], math.fsum(valid) / len(valid) if valid else 0.0,
                  "mean valid-horizon reward")
            requested = lookahead["action_env"]
            applied = None if requested is None else tuple(map(float, vehicle.current_action))
            equal(applied, requested, "requested and applied actions")
            rows.append((obs, dict(reward=reward, terminated=terminated, truncated=truncated, measured=measured,
                                   before=lookahead["state_before"], after=state, action=applied,
                                   prediction=lookahead["prediction"], lateral_accel=lookahead["lateral_accel"])))

        obs, info = env.reset(seed=EVALUATION_SEED)
        capture(obs, 0.0, False, False, info)
        equal(rows[0][1]["measured"]["speed_kmh"], SPAWN_SPEED_KMH, "measured initial speed")
        for _ in range(ROLLOUT_STEPS):
            capture(*env.step(np.array([0.0, 1.0], dtype=np.float32)))
            equal(rows[-1][1]["action"], (0.0, 1.0), "applied action")
            equal(rows[-1][1]["before"], rows[-2][1]["after"], "pre-action state")
            equal((rows[-1][1]["terminated"], rows[-1][1]["truncated"]), (False, False), "approach")

        # Exercise the native arrival branch with a reset and a placement near the goal.
        env.reset(seed=EVALUATION_SEED)
        path = env.geometry.path
        s_m = path.total_length - 0.75
        vehicle = env.unwrapped.agent
        vehicle.set_position(path.position_at(s_m))
        vehicle.set_heading_theta(path.heading_at(s_m))
        obs, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        equal((terminated, truncated, env.unwrapped._is_arrive_destination(vehicle)), (True, False, True), "arrival")
        equal(info["scs_transfer"]["rewards"], {
            "progress": 0.0, "speed": 0.0, "lateral_accel": 0.0, "prediction": 0.0, "terminal": 10.0,
        }, "arrival reward components")
        equal(reward, env.unwrapped.config["success_reward"], "native arrival reward")
        capture(obs, reward, terminated, truncated, info)
    return rows


def preflight() -> dict:
    equal(tuple(sorted(set(CONTROL_DISTANCES).intersection(FIXED_POINT_DISTANCES_M))), COMMON_DISTANCES, "distances")
    configs = []
    with TemporaryDirectory(prefix="scs-round12-preflight-") as scratch:
        for trial in TRIALS:
            root = CONTROL_ROOT / CONTROL_CONDITION / trial
            control = root / "input_profile.toml"
            candidate = Path(scratch) / trial / "input_profile.toml"
            candidate.parent.mkdir()
            candidate.write_bytes(_profile(trial))
            compare_profiles(control, candidate)
            for direction, seed in MAP_SEEDS.items():
                saved = read(root / "roach" / direction / "effective_config.json")["environment"]
                with use_profile(control):
                    baseline = environment.env_description("X", (seed,), SPAWN_SPEED_KMH, **OPTIONS)
                equal(baseline, saved, (trial, direction, "live Round 11 environment"))
                with use_profile(candidate):
                    variant = environment.env_description("X", (seed,), SPAWN_SPEED_KMH, **OPTIONS)
                equal(variant, expected_environment(saved, candidate), (trial, direction, "live Round 12 environment"))
                configs.append(dict(trial=trial, direction=direction, map_seed=seed,
                                    control_profile_sha256=digest(control), candidate_profile_sha256=digest(candidate)))
        baseline_rows = trace_right(CONTROL_ROOT / CONTROL_CONDITION / "A/input_profile.toml", CONTROL_DISTANCES)
        variant_rows = trace_right(Path(scratch) / "A/input_profile.toml", FIXED_POINT_DISTANCES_M)
    for i, ((control, before), (candidate, after)) in enumerate(zip(baseline_rows, variant_rows, strict=True)):
        compare_observations(control, candidate, i)
        equal(before, after, (i, "physics, actions, prediction/lateral diagnostics and rewards"))
    approach = baseline_rows[1:-1]
    prediction_steps = sum(row["measured"]["rewards"]["prediction"] < 0 for _, row in approach)
    if not prediction_steps:
        raise ValueError("The right-turn approach exercised no effective prediction penalty")
    return {
        "environment_config_pairs": configs,
        "right_turn_probe": dict(trial="A", direction="X-R", map_seed=MAP_SEEDS["X-R"],
                                 reset_seed=EVALUATION_SEED, paired_approach_steps=len(approach),
                                 requested_action=[0.0, 1.0], paired_observations=len(baseline_rows),
                                 terminal_probe="reset, place 0.75 m before route end, then step with zero action",
                                 metadrive_arrival_reward=baseline_rows[-1][1]["reward"], additive_arrival_reward=0.0,
                                 initial_speed_kmh=SPAWN_SPEED_KMH, actual_speed_observation_index=SPEED_INDEX,
                                 speed_after_approach_kmh=approach[-1][1]["measured"]["speed_kmh"],
                                 effective_prediction_penalty_steps=prediction_steps),
        "observation": dict(control_dimension=CONTROL_DIM, candidate_dimension=VARIANT_DIM,
                            unchanged_prefix_dimension=FIXED_START, control_distances_m=CONTROL_DISTANCES,
                            candidate_distances_m=FIXED_POINT_DISTANCES_M, common_distances_m=COMMON_DISTANCES,
                            fixed_normalization_m=ROUTE_SCALE_M, time_preview_horizons_s=HORIZONS,
                            target_speed_input=False, prediction_reward_weight=0.05),
    }


def compare_training(control: Path, candidate: Path, direction: str) -> None:
    old_path = control / "roach" / direction / "effective_config.json"
    new_path = candidate / "roach" / direction / "effective_config.json"
    old, new = read(old_path), read(new_path)
    profile = candidate / "input_profile.toml"
    expected = deepcopy(old)
    expected["environment"] = expected_environment(old["environment"], profile)
    expected["profile"] = str(profile.resolve())
    equal(old["ppo"]["observation_space"], box_repr(old["environment"]["observation_space"]), old_path)
    expected["ppo"]["observation_space"] = box_repr(expected["environment"]["observation_space"])
    architecture = old["ppo"]["policy_architecture"]
    input_layer = f"in_features={CONTROL_DIM},"
    equal(architecture.count(input_layer), 2, old_path)
    expected["ppo"]["policy_architecture"] = architecture.replace(input_layer, f"in_features={VARIANT_DIM},")
    equal(new, expected, new_path)


def compare_evaluations(control: Path, candidate: Path, direction: str, seed: int) -> None:
    roots = (control, candidate)
    digests = [digest(root / "input_profile.toml") for root in roots]
    summaries = [read(root / "roach" / direction / "training_summary.json") for root in roots]
    for root, summary in zip(roots, summaries, strict=True):
        equal(summary["status"], "success", root)
        equal(summary["checkpoints"], list(CHECKPOINTS), root)
        equal(summary["actual_stage_timesteps"], CHECKPOINTS[-1], root)
    for step in CHECKPOINTS:
        suffix = "" if step == CHECKPOINTS[-1] else f"-{step:08d}"
        case = f"{direction}-X-{seed}-roach{suffix}"
        old, new = [read(root / "evaluation" / case / "result.json") for root in roots]
        for key in EVAL_SETTINGS:
            if key not in {"profile_sha256", "experiment_round"}:
                equal(new[key], old[key], (candidate, case, key))
        equal(old["experiment_round"], 11, (control, case))
        equal(new["experiment_round"], 12, (candidate, case))
        equal(new[DISTANCE_KEY], list(FIXED_POINT_DISTANCES_M), (candidate, case))
        for root, result, profile_sha, summary in zip(roots, (old, new), digests, summaries, strict=True):
            equal(result["status"], "success", (root, case))
            equal(result["profile_sha256"], profile_sha, (root, case))
            equal(result.get("target_speed_observation", False), False, (root, case))
            episode, = result["episodes"]
            equal(episode["initial_speed_kmh"], SPAWN_SPEED_KMH, (root, case))
            equal(result["x_timesteps"], step, (root, case))
            ledger = read(root / "roach" / direction / "checkpoints" / f"{step:08d}.json")
            equal(result["model_sha256"], ledger["model_sha256"], (root, case, "evaluated checkpoint"))
            if step == CHECKPOINTS[-1]:
                equal(result["model_sha256"], summary["model_sha256"], (root, case, "final training digest"))
                equal(digest(root / result["checkpoint"]), summary["model_sha256"], (root, case, "final ZIP digest"))
            with gzip.open(root / result["step_trace"], "rt", encoding="utf-8") as trace:
                reset = json.loads(trace.readline())
            observation = result["initial_observation"]
            equal(reset["time_preview_observation"], observation[TIME_START:FIXED_START], (root, case, "time inputs"))
            equal(reset["route_point_observation"], observation[FIXED_START:], (root, case, "fixed inputs"))
        compare_observations(old["initial_observation"], new["initial_observation"], (candidate, case))


def audit_saved_runs(root: Path) -> dict:
    cases = []
    for trial in TRIALS:
        control = CONTROL_ROOT / CONTROL_CONDITION / trial
        candidate = root / CONTROL_CONDITION / trial
        compare_profiles(control / "input_profile.toml", candidate / "input_profile.toml")
        for direction, seed in MAP_SEEDS.items():
            compare_training(control, candidate, direction)
            compare_evaluations(control, candidate, direction, seed)
            cases.append(dict(trial=trial, direction=direction, map_seed=seed, evaluated_pairs=len(CHECKPOINTS),
                              actual_timesteps=CHECKPOINTS[-1], control=str(control), candidate=str(candidate)))
    return {"matched_trainings": len(cases), "matched_evaluation_pairs": len(cases) * len(CHECKPOINTS), "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--saved-runs", action="store_true", help="Audit all four completed training/evaluation pairs")
    args = parser.parse_args()
    result = audit_saved_runs(args.output_root) if args.saved_runs else preflight()
    name = "saved_config_audit.json" if args.saved_runs else "observation.json"
    output = args.output_root / "preflight" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
