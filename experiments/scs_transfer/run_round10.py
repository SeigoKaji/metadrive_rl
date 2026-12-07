"""Train and evaluate the target-route reward with zero arrival reward."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

from project_paths import OUTPUT_DIR, PROJECT_ROOT

from .from_rest_budget_train import TRIALS, _train
from .round6_settings import N_STEPS, NUM_ENVS
from .round8_settings import CHECKPOINTS, MAP_SEEDS, REQUESTED_TIMESTEPS
from .run_round9 import (
    ARCHIVED_OUTPUTS, DEFAULT_OUTPUT as ROUND9_OUTPUT, NO_LATERAL_OUTPUT, OBSERVATION_DIM,
    ROAD_SPEED_LIMIT_KMH, SPAWN_SPEED_KMH, VEHICLE_MAX_SPEED_KMH, _command, _evaluate_run, _freeze_profile,
)


DEFAULT_OUTPUT = OUTPUT_DIR / "ppo_round10"
NO_ARRIVAL_REWARD_OUTPUT = OUTPUT_DIR / "ppo_round10_no_arrival_reward"
ROUND10_ARCHIVE = PROJECT_ROOT / "docs/round10_artifacts"
ROUND10_PROFILE_ARCHIVE = ROUND10_ARCHIVE / "ppo_round10/input_profile.toml"
ARCHIVED_ROUND10_OUTPUTS = (
    DEFAULT_OUTPUT, OUTPUT_DIR / "ppo_round10_matrix", OUTPUT_DIR / "ppo_round10_time_lookahead", ROUND10_ARCHIVE,
)
PROGRESS_REWARD_MODE = "target_route"


def _overlaps_archive(root: Path) -> bool:
    archives = (path.resolve() for path in ARCHIVED_ROUND10_OUTPUTS)
    return any(root.is_relative_to(archive) or archive.is_relative_to(root) for archive in archives)


def _read_profile(root: Path) -> bytes:
    profile = root / "input_profile.toml"
    return (profile if profile.is_file() else ROUND10_PROFILE_ARCHIVE).read_bytes()


def _prepare_profile(root: Path, baseline: Path) -> Path:
    source = baseline / "input_profile.toml"
    content = source.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    for direction, seed in MAP_SEEDS.items():
        directory = baseline / "roach" / direction
        config = json.loads((directory / "effective_config.json").read_text(encoding="utf-8"))
        summary = json.loads((directory / "training_summary.json").read_text(encoding="utf-8"))
        environment = config["environment"]
        host = environment["host"]
        lookahead = environment["lookahead"]
        ppo = config["ppo"]
        if (config["trial"] != TRIALS[direction] or ppo["rl_seed"] != 0
                or (ppo["num_envs"], ppo["n_steps"]) != (NUM_ENVS, N_STEPS)
                or config["transfer"]["source"] is not None or summary["status"] != "success"
                or summary["checkpoints"] != list(CHECKPOINTS)
                or environment["source"]["sha256"] != digest
                or environment["map_name"] != "X" or environment["scenario_seeds"] != [seed]
                or environment["spawn_speed_kmh"] != SPAWN_SPEED_KMH
                or environment["road_speed_limit_kmh"] != ROAD_SPEED_LIMIT_KMH
                or host["vehicle_config"]["max_speed_km_h"] != VEHICLE_MAX_SPEED_KMH
                or environment["speed_reward_mode"] != "roach" or host["speed_reward"] != 0.1
                or environment["speed_reward_reference_kmh"] != ROAD_SPEED_LIMIT_KMH
                or environment.get("progress_reward_mode", "current_lane") != "current_lane"
                or not environment["start_lane_observation"]
                or environment["observation_space"]["shape"] != [OBSERVATION_DIM]
                or not lookahead["lateral_accel_reward_enabled"] or lookahead["lateral_accel_weight"] != 0.1
                or lookahead["max_lateral_accel"] != 0.8):
            raise ValueError(f"{directory}: expected the completed 280-input Round 9 Roach baseline")
    return _freeze_profile(root, content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=NO_ARRIVAL_REWARD_OUTPUT)
    parser.add_argument("--baseline-root", type=Path, default=ROUND9_OUTPUT)
    parser.add_argument("--phase", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--model", choices=MAP_SEEDS, help="Course to run (default: both in parallel)")
    parser.add_argument("--partial", action="store_true", help="Evaluate checkpoints already published by training")
    parser.add_argument("--smoke", action="store_true", help="Use two 8-step rollouts at a separate output root")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.output_root.resolve()
    baseline = args.baseline_root.resolve()
    protected_roots = (baseline, ROUND9_OUTPUT, NO_LATERAL_OUTPUT, *ARCHIVED_OUTPUTS)
    if any(root.is_relative_to(path.resolve()) or path.resolve().is_relative_to(root) for path in protected_roots):
        parser.error("--output-root must be separate from the Round 9 results")
    if args.phase != "evaluate" and _overlaps_archive(root):
        parser.error("New training requires an output directory separate from the archived Round 10 results.")
    if args.smoke and root in (DEFAULT_OUTPUT.resolve(), NO_ARRIVAL_REWARD_OUTPUT.resolve()):
        parser.error("--smoke requires a separate --output-root")
    if args.partial and args.phase != "evaluate":
        parser.error("--partial requires --phase evaluate")
    if args.worker and (not args.model or args.phase == "all"):
        parser.error("--worker requires one course and phase")

    profile = _prepare_profile(root, baseline)
    if args.worker:
        os.environ["SCS_TRANSFER_PROFILE"] = str(profile)
        if args.phase == "train":
            _train(root / "roach", args.model, REQUESTED_TIMESTEPS, resume=True, smoke=args.smoke,
                   vehicle_max_speed_kmh=VEHICLE_MAX_SPEED_KMH, speed_reward_mode="roach",
                   road_speed_limit_kmh=ROAD_SPEED_LIMIT_KMH, start_lane_observation=True,
                   progress_reward_mode=PROGRESS_REWARD_MODE, arrival_reward_enabled=False)
        else:
            _evaluate_run(root, args.model, "roach", partial=args.partial, smoke=args.smoke,
                          progress_reward_mode=PROGRESS_REWARD_MODE, arrival_reward_enabled=None)
        return

    directions = (args.model,) if args.model else MAP_SEEDS
    phases = ("train", "evaluate") if args.phase == "all" else (args.phase,)
    options = tuple(flag for flag, selected in (("--partial", args.partial), ("--smoke", args.smoke)) if selected)
    with ThreadPoolExecutor(max_workers=len(directions)) as pool:
        for phase in phases:
            jobs = [
                pool.submit(_command, root, profile, f"{direction}-roach-{phase}", "run_round10", "--worker",
                            "--baseline-root", str(baseline), "--phase", phase, "--model", direction, *options)
                for direction in directions
            ]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    main()
