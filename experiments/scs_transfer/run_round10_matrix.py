"""Run the Round 10 direction/trial matrix with zero arrival reward."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from project_paths import OUTPUT_DIR

from .from_rest_budget_train import BUDGETS, TRIALS, _train
from .round8_settings import CHECKPOINTS, MAP_SEEDS
from .run_round9 import TARGET_LANES, _command, _freeze_profile
from .run_round10 import DEFAULT_OUTPUT as ORIGINAL_ROUND10
from .run_round10 import (
    PROGRESS_REWARD_MODE, ROAD_SPEED_LIMIT_KMH, VEHICLE_MAX_SPEED_KMH, _overlaps_archive, _read_profile,
)


DEFAULT_OUTPUT = OUTPUT_DIR / "ppo_round10_matrix"
NO_ARRIVAL_REWARD_OUTPUT = OUTPUT_DIR / "ppo_round10_matrix_no_arrival_reward"


def _check_original(direction: str, profile: bytes) -> None:
    """Verify the existing 600k model and every evaluation before reusing them."""
    root = ORIGINAL_ROUND10
    model_dir = root / "roach" / direction
    config = json.loads((model_dir / "effective_config.json").read_text())
    summary = json.loads((model_dir / "training_summary.json").read_text())
    init = json.loads((model_dir / "initialization.json").read_text())
    env = config["environment"]
    if not (summary["status"] == "success" and summary["checkpoints"] == list(CHECKPOINTS)
            and summary["requested_total_timesteps"] == BUDGETS[0]
            and config["trial"] == summary["trial"] == TRIALS[direction]
            and config["ppo"]["rl_seed"] == init["rl_seed"] == 0
            and env["spawn_speed_kmh"] == init["timesteps"] == init["optimizer_state_entries"] == 0
            and init["source_model_sha256"] is None and env["observation_space"]["shape"] == [280]
            and env["speed_reward_mode"] == "roach" and env["progress_reward_mode"] == PROGRESS_REWARD_MODE
            and env.get("arrival_reward_enabled", True) is True
            and env["host"]["speed_reward"] == env["lookahead"]["lateral_accel_weight"] == 0.1
            and env["road_speed_limit_kmh"] == ROAD_SPEED_LIMIT_KMH
            and env["host"]["vehicle_config"]["max_speed_km_h"] == VEHICLE_MAX_SPEED_KMH
            and env["source"]["sha256"] == hashlib.sha256(profile).hexdigest()):
        raise ValueError(f"{model_dir}: archived run differs from the Round 10 experiment")
    seed = MAP_SEEDS[direction]
    for step in CHECKPOINTS:
        final = step == CHECKPOINTS[-1]
        suffix = "" if final else f"-{step:08d}"
        path = root / "evaluation" / f"{direction}-X-{seed}-roach{suffix}" / "result.json"
        result = json.loads(path.read_text())
        ledger = json.loads((model_dir / "checkpoints" / f"{step:08d}.json").read_text())
        digest = hashlib.sha256((root / result["checkpoint"]).read_bytes()).hexdigest()
        if not (digest == result["model_sha256"] == ledger["model_sha256"]
                and result["x_timesteps"] == step and result["status"] == "success"
                and result["deterministic"] and result["evaluation_episodes"] == 1
                and result["target_lane_number"] == TARGET_LANES[direction]
                and result["episodes"][0]["initial_speed_kmh"] == 0
                and (not final or digest == summary["model_sha256"])):
            raise ValueError(f"{path}: archived evaluation differs from the training record")


def _case_command(root: Path, phase: str, budget: int, trial: str, direction: str) -> None:
    trial_root = root / str(budget) / trial
    options = ("--model", direction, "--budget", str(budget), "--trial", trial)
    module = "round10_matrix_evaluate"
    if phase == "train":
        module = "run_round10_matrix"
        options += ("--train-case",)
    _command(trial_root, trial_root / "input_profile.toml", f"{direction}-{phase}", module, *options)


def _run_case(root: Path, phases: tuple[str, ...], budget: int, trial: str, direction: str) -> None:
    for phase in phases:
        _case_command(root, phase, budget, trial, direction)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=NO_ARRIVAL_REWARD_OUTPUT)
    parser.add_argument("--budget", type=int, choices=BUDGETS, help="Default: 600k, then 1.2M")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--phase", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--train-case", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--trial", choices=("A", "D"), help=argparse.SUPPRESS)
    parser.add_argument("--model", choices=MAP_SEEDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.output_root.resolve()
    if root.is_relative_to(ORIGINAL_ROUND10) or ORIGINAL_ROUND10.is_relative_to(root):
        parser.error("Select a separate directory for the new results.")
    if (args.train_case or args.phase != "evaluate") and _overlaps_archive(root):
        parser.error("New training requires an output directory separate from the archived Round 10 matrix.")
    if args.train_case:
        if args.budget is None or not args.model or not args.trial or root.parts[-2:] != (str(args.budget), args.trial):
            parser.error("The training worker requires its exact budget/trial output directory.")
        _train(root / "roach", args.model, args.budget, resume=True, smoke=False, trial=args.trial,
               vehicle_max_speed_kmh=VEHICLE_MAX_SPEED_KMH, speed_reward_mode="roach",
               road_speed_limit_kmh=ROAD_SPEED_LIMIT_KMH, start_lane_observation=True,
               progress_reward_mode=PROGRESS_REWARD_MODE, arrival_reward_enabled=False)
        return

    profile = _read_profile(ORIGINAL_ROUND10)
    archived_matrix = root == DEFAULT_OUTPUT.resolve()
    if archived_matrix:
        for direction in MAP_SEEDS:
            _check_original(direction, profile)
    phases = ("train", "evaluate") if args.phase == "all" else (args.phase,)
    budgets = (args.budget,) if args.budget else BUDGETS
    for budget in budgets:
        cases = [(trial, direction) for trial in ("A", "D") for direction in MAP_SEEDS
                 if not archived_matrix or budget != BUDGETS[0] or trial != TRIALS[direction]]
        for trial in ("A", "D"):
            _freeze_profile(root / str(budget) / trial, profile)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(_run_case, root, phases, budget, trial, direction)
                       for trial, direction in cases]
            for future in futures:
                future.result()


if __name__ == "__main__":
    main()
