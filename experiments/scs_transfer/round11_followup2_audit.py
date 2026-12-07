"""Verify matched CPU training configurations, checkpoints and reset observations."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from gymnasium.spaces import Box

from .round8_settings import CHECKPOINTS, MAP_SEEDS
from .run_round11 import CONDITIONS
from .run_round11_followup2 import CONTROL_ROOTS, DEFAULT_OUTPUT

EVAL_SETTINGS = (
    "case_id", "stage", "map", "map_seed", "target_lane_number", "trial", "evaluation_seed",
    "comparison_condition", "experiment_round", "deterministic", "evaluation_episodes", "metrics_version",
    "control_dt_s", "physics_dt_s", "training_map_seeds", "training_initial_speed_kmh",
    "evaluation_initial_speed_kmh", "requested_total_timesteps", "x_timesteps", "arrival_reward_mode",
    "lookahead_variant", "prediction_horizons_s", "prediction_reward_weight", "profile_sha256",
    "start_lane_observation", "vec_observation_normalization", "vec_reward_normalization",
    "speed_reward_reference_kmh", "road_speed_limit_kmh", "vehicle_max_speed_kmh", "action_space_type",
    "progress_reward_mode", "speed_reward_mode", "training_device", "evaluation_device",
)


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def equal(actual, expected, location) -> None:
    if actual != expected:
        raise ValueError(f"Comparison mismatch at {location}")


def box_repr(space: dict) -> str:
    dtype = np.dtype(space["dtype"])
    return str(Box(np.array(space["low"], dtype=dtype), np.array(space["high"], dtype=dtype), dtype=dtype))


def compare_training(control: Path, candidate: Path, direction: str, dim: int) -> str:
    profile_sha = digest(control / "input_profile.toml")
    equal(digest(candidate / "input_profile.toml"), profile_sha, candidate / "input_profile.toml")
    configs = [read(root / "roach" / direction / "effective_config.json") for root in (control, candidate)]
    before, after = configs
    for config in configs:
        source = config["environment"]["source"]
        equal(source["sha256"], profile_sha, source["path"])
        equal(config.pop("profile"), source.pop("path"), "profile/source path")
        ppo = config["ppo"]
        equal(ppo.pop("observation_space"), box_repr(config["environment"]["observation_space"]), "PPO Box")
    # Construct the exact configurations expected with the extra observation.
    expected_env = before["environment"]
    expected_env["target_speed_observation"] = True
    space = expected_env["observation_space"]
    equal(space["shape"], [dim], "control dimension")
    space.update(shape=[dim + 1], low=space["low"] + [0.0], high=space["high"] + [1.0])
    ppo = before["ppo"]
    first_layer = f"in_features={dim},"
    equal(ppo["policy_architecture"].count(first_layer), 2, "actor and critic first layers")
    ppo["policy_architecture"] = ppo["policy_architecture"].replace(first_layer, f"in_features={dim + 1},")
    equal(after, before, candidate / "roach" / direction / "effective_config.json")
    return profile_sha


def compare_policy(control: Path, candidate: Path, condition: str, trial: str, direction: str, seed: int) -> dict:
    dim = CONDITIONS[condition].observation_dim
    sha = compare_training(control, candidate, direction, dim)
    roots = (control, candidate)
    summaries = [read(root / "roach" / direction / "training_summary.json") for root in roots]
    for summary in summaries:
        equal(summary["checkpoints"], list(CHECKPOINTS), "checkpoint grid")
        equal(summary["actual_stage_timesteps"], CHECKPOINTS[-1], "actual budget")
        equal(summary["status"], "success", "training completion")
    reset_fractions = []
    for step in CHECKPOINTS:
        final = step == CHECKPOINTS[-1]
        suffix = "" if final else f"-{step:08d}"
        case = f"{direction}-X-{seed}-roach{suffix}"
        results = [read(root / "evaluation" / case / "result.json") for root in roots]
        for key in EVAL_SETTINGS:
            equal(results[0][key], results[1][key], (case, key))
        reset, extended = [result["initial_observation"] for result in results]
        equal(len(reset), dim, (case, "reset dimension"))
        equal(extended[:-1], reset, (case, "reset observation prefix"))
        equal(results[1]["target_speed_observation"], True, (case, "evaluation target speed switch"))
        for root, result, summary in zip(roots, results, summaries, strict=True):
            equal(result["status"], "success", case)
            equal(result["x_timesteps"], step, case)
            equal(result["profile_sha256"], sha, case)
            equal(result["evaluation_seed"], 0, case)
            equal(result["evaluation_episodes"], 1, case)
            equal(result["deterministic"], True, case)
            directory = root / "roach" / direction
            ledger = read(directory / "checkpoints" / f"{step:08d}.json")
            model_sha = digest(root / result["checkpoint"])
            equal(model_sha, result["model_sha256"], (case, "evaluated model"))
            equal(model_sha, ledger["model_sha256"], (case, "checkpoint ledger"))
            if final:
                equal(model_sha, summary["model_sha256"], (case, "final policy"))
        with gzip.open(candidate / results[1]["step_trace"], "rt") as stream:
            initial = json.loads(next(stream))
        equal(extended[-1], initial["target_speed_observation"], (case, "first action input"))
        reset_fractions.append(extended[-1])
    return dict(condition=condition, trial=trial, direction=direction, map_seed=seed, profile_sha256=sha,
                control_dimension=dim, input_dimension=dim + 1, evaluated_pairs=len(CHECKPOINTS),
                reset_target_speed_fractions=sorted(set(reset_fractions)), actual_timesteps=CHECKPOINTS[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    policies = []
    for name, control_root in CONTROL_ROOTS.items():
        for trial in ("A", "D"):
            for direction, seed in MAP_SEEDS.items():
                policies.append(compare_policy(control_root / name / trial, args.output_root / name / trial,
                                               name, trial, direction, seed))
    result = {"matched_trainings": len(policies), "matched_evaluation_pairs": sum(p["evaluated_pairs"] for p in policies),
              "checkpoints": CHECKPOINTS, "policies": policies}
    path = args.output_root / "comparison_audit.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"{result['matched_trainings']} training pairs, {result['matched_evaluation_pairs']} evaluation pairs: {path}")


if __name__ == "__main__":
    main()
