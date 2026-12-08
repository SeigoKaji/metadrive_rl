"""Train and evaluate Round 12③ on the fixed-15-point and heading-reward setup."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import fcntl
from itertools import product
import json
import math
import os
from pathlib import Path

from project_paths import OUTPUT_DIR

from .round8_settings import MAP_SEEDS, REQUESTED_TIMESTEPS
from .round11_followup2_audit import digest, equal, read
from .round12_extension import (
    COMBINED, COMBINED_OUTPUT, CPU_ARCHIVE, DEFAULT_OUTPUT, HEADING_CONDITIONS, HEADING_OPTIONS, HEADING_REWARD,
    ORIGINAL_ROUND12,
    _observation_dim, _profile,
)
from .run_round9 import SPAWN_SPEED_KMH, _command, _freeze_profile
from .run_round10_lookahead import TRIALS, _train_configured_case
from .run_round11 import CONDITIONS, _overlaps
from .run_round12_fixed_points import FIXED_POINT_DISTANCES_M


ARM = "fixed15_heading_asymmetric"
CONTROL = CPU_ARCHIVE / "round12_combined" / "data" / "new"
OUTPUT = OUTPUT_DIR / "round12_asymmetric_speed"
SMOKE_OUTPUT = OUTPUT_DIR / "round12_asymmetric_speed_smoke"
MODE = "roach_asymmetric"
DEFAULT_LAMBDA_OVER = 1.0


def _write_settings(root: Path, smoke: bool, lambda_over: float) -> None:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "experiment.json"
    settings = {
        "arm": ARM, "smoke": smoke, "speed_reward_mode": MODE, "speed_reward_lambda_over": lambda_over,
    }
    with (root / ".experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            if (root / ARM).exists():
                raise ValueError(f"{root}: existing experiment files require a settings receipt")
            pending = path.with_suffix(".json.tmp")
            pending.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            pending.replace(path)
        equal(read(path), settings, path)


def _audit_training(
    root: Path, condition: str, trial: str, direction: str, speed_options: dict, *, smoke: bool,
) -> None:
    from .train import _write_json

    relative = Path("roach") / direction
    control = CONTROL / condition / trial / relative
    run = root / relative
    expected = read(control / "effective_config.json")
    actual_path = run / "effective_config.json"
    actual = read(actual_path)
    profile = root / "input_profile.toml"
    expected["profile"] = str(profile)
    equal(digest(profile), expected["environment"]["source"]["sha256"], profile)
    expected["environment"]["source"]["path"] = str(profile)
    expected["environment"].update(speed_options)
    control_versions = expected.pop("versions")
    actual_versions = actual.pop("versions")
    equal(actual.keys(), expected.keys(), (actual_path, "config sections"))
    keys = ("environment", "condition", "evaluation", "trial", "transfer", "profile") if smoke else expected
    for key in keys:
        equal(actual[key], expected[key], (actual_path, key))
    equal(actual["environment"]["host"]["speed_reward"], 0.1, actual_path)
    control_init_path = control / "initialization.json"
    control_init = read(control_init_path)
    initialization = read(run / "initialization.json")
    control_sha = control_init.pop("policy_sha256")
    actual_sha = initialization.pop("policy_sha256")
    equal(initialization, control_init, (run, "fresh initialization"))
    _write_json(run / "control_config_audit.json", {
        "arm": ARM,
        "condition": condition,
        "trial": trial,
        "direction": direction,
        "effective_config_sha256": digest(actual_path),
        "control_effective_config": str(control / "effective_config.json"),
        "control_effective_config_sha256": digest(control / "effective_config.json"),
        "expected_observation_dim": _observation_dim(COMBINED, condition),
        "route_point_distances_m": list(FIXED_POINT_DISTANCES_M),
        "heading_reward": HEADING_REWARD,
        **speed_options,
        "versions": actual_versions,
        "control_versions": control_versions,
        "versions_match": actual_versions == control_versions,
        "initialization": {
            **initialization,
            "policy_sha256": actual_sha,
            "controls": {"archived_combined": {
                "path": str(control_init_path), "policy_sha256": control_sha, "matches": actual_sha == control_sha,
            }},
        },
    })
    print(f"{condition} {trial} {direction}: initial policy matches archived control: {actual_sha == control_sha}",
          flush=True)


def _evaluate_finished(
    root: Path, condition: str, trial: str, direction: str, speed_options: dict, *, smoke: bool,
) -> None:
    import torch

    from .evaluate import EVALUATION_SEED, _evaluate
    from .round6_report import _require_fields
    from .round10_matrix_evaluate import _cases

    torch.set_num_threads(1)
    with (root / "roach" / direction / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _audit_training(root, condition, trial, direction, speed_options, smoke=smoke)
        for case in _cases(
            root, direction, trial, REQUESTED_TIMESTEPS, comparison_condition=condition,
            training_device="cpu", route_point_distances_m=FIXED_POINT_DISTANCES_M, smoke=smoke, **speed_options,
        ):
            case = replace(case, experiment_round=12)
            record_media = case.stage == "comparison_x"
            result = _evaluate(case, root, record_media=record_media)
            path = root / "evaluation" / case.id / "result.json"
            _require_fields(result, {
                "status": "success", "deterministic": True, "evaluation_seed": EVALUATION_SEED,
                "evaluation_episodes": 1, "vec_observation_normalization": False, "vec_reward_normalization": False,
                "experiment_round": 12, "route_point_distances_m": list(FIXED_POINT_DISTANCES_M),
                "comparison_condition": condition, "prediction_reward_weight": CONDITIONS[condition].prediction_weight,
                "heading_reward": HEADING_REWARD, **speed_options,
            }, path)
            episode, = result["episodes"]
            equal(episode["initial_speed_kmh"], SPAWN_SPEED_KMH, path)
            equal(len(result["initial_observation"]), _observation_dim(COMBINED, condition), path)
            if record_media and not (root / result["gif"]).is_file():
                raise ValueError(f"{path}: final GIF is missing")
            print(f"{case.id} transitions={case.x_timesteps} end={episode['termination_reason']} "
                  f"reward={result['mean_total_reward']:.3f}", flush=True)


def _run_case(root: Path, condition: str, trial: str, direction: str, args: argparse.Namespace) -> None:
    phases = ("train", "evaluate") if args.phase == "all" else (args.phase,)
    options = ("--condition", condition, "--trial", trial, "--model", direction,
               "--lambda-over", str(args.lambda_over))
    if args.smoke:
        options += ("--smoke",)
    if args.resume:
        options += ("--resume",)
    for phase in phases:
        _command(root, root / "input_profile.toml", f"{direction}-{phase}", "run_round12_asymmetric_speed",
                 "--worker", "--phase", phase, *options)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--phase", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--condition", choices=HEADING_CONDITIONS)
    parser.add_argument("--trial", choices=TRIALS)
    parser.add_argument("--model", choices=MAP_SEEDS)
    parser.add_argument("--lambda-over", type=float, default=DEFAULT_LAMBDA_OVER)
    parser.add_argument("--smoke", action="store_true", help="Train and evaluate two short rollouts in a single case")
    parser.add_argument("--resume", action="store_true", help="Resume from the last verified checkpoint")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not math.isfinite(args.lambda_over) or args.lambda_over < 0:
        parser.error("--lambda-over requires a nonnegative finite value.")
    root = (args.output_root or (SMOKE_OUTPUT if args.smoke else OUTPUT)).resolve()
    if _overlaps(root, (CPU_ARCHIVE, COMBINED_OUTPUT, DEFAULT_OUTPUT, ORIGINAL_ROUND12,
                        OUTPUT if args.smoke else SMOKE_OUTPUT)):
        parser.error("Use a separate output directory for Round 12③ and for the smoke run.")
    if args.worker:
        if not (args.output_root and args.condition and args.trial and args.model and args.phase != "all"
                and root.parts[-3:] == (ARM, args.condition, args.trial)):
            parser.error("The worker requires its exact arm/condition/trial directory, direction and phase.")
        _write_settings(root.parents[2], args.smoke, args.lambda_over)
        profile = root / "input_profile.toml"
        equal(profile.read_bytes(), _profile(COMBINED, args.condition, args.trial), profile)
        os.environ["SCS_TRANSFER_PROFILE"] = str(profile)
        speed_options = {"speed_reward_mode": MODE, "speed_reward_lambda_over": args.lambda_over}
        if args.phase == "train":
            _train_configured_case(
                root, args.model, args.trial, _observation_dim(COMBINED, args.condition),
                smoke=args.smoke, resume=args.resume, prediction_weight=CONDITIONS[args.condition].prediction_weight,
                device="cpu", arrival_reward_mode="metadrive", **HEADING_OPTIONS, **speed_options,
            )
        else:
            _evaluate_finished(root, args.condition, args.trial, args.model, speed_options, smoke=args.smoke)
        return

    if args.smoke and not (args.condition and args.trial and args.model and args.jobs == 1):
        parser.error("--smoke requires a single condition, trial and model, and --jobs 1.")
    conditions = (args.condition,) if args.condition else HEADING_CONDITIONS
    trials = (args.trial,) if args.trial else TRIALS
    models = (args.model,) if args.model else MAP_SEEDS
    cases = tuple(product(conditions, trials, models))
    roots = {(condition, trial): root / ARM / condition / trial for condition, trial, _ in cases}
    if any(trial_root.resolve() != trial_root for trial_root in roots.values()):
        parser.error("Use arm, condition and trial directories within the output root.")
    _write_settings(root, args.smoke, args.lambda_over)
    for (condition, trial), trial_root in roots.items():
        profile = _profile(COMBINED, condition, trial)
        if args.phase == "evaluate":
            equal((trial_root / "input_profile.toml").read_bytes(), profile, trial_root)
        else:
            _freeze_profile(trial_root, profile)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(_run_case, roots[condition, trial], condition, trial, model, args):
                   (condition, trial, model) for condition, trial, model in cases}
        try:
            for index, future in enumerate(as_completed(futures), start=1):
                future.result()
                condition, trial, model = futures[future]
                print(f"{index}/{len(futures)} {args.phase} complete: {condition} {trial} {model}", flush=True)
        finally:
            for future in futures:
                future.cancel()


if __name__ == "__main__":
    main()
