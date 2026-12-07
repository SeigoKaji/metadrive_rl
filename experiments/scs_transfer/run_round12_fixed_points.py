"""Compare a denser fixed-distance route observation against the Round 11 CPU run."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path
import tomllib

from lookahead_learning.adapter import PREVIEW_FEATURE_DIM
from lookahead_learning.geometry import ROUTE_POINT_DISTANCES_M
from project_paths import OUTPUT_DIR

from .round8_settings import MAP_SEEDS, REQUESTED_TIMESTEPS
from .run_round9 import SPAWN_SPEED_KMH, _command, _freeze_profile
from .run_round10 import _overlaps_archive
from .run_round10_lookahead import TRIALS, _train_configured_case
from .run_round11 import (
    CONDITIONS, CPU_LOOKAHEAD_OUTPUT, CPU_STANDARD_OUTPUT, LOOKAHEAD_OUTPUT, ROUND11_ARCHIVE,
    STANDARD_OUTPUT, _overlaps, _profile as _round11_profile,
)


DEFAULT_OUTPUT = OUTPUT_DIR / "round12_fixed_points_cpu_metadrive"
SMOKE_OUTPUT = OUTPUT_DIR / "round12_fixed_points_cpu_metadrive_smoke"
CONTROL_ROOT = CPU_LOOKAHEAD_OUTPUT
CONTROL_CONDITION = "multi_1to5s_w005"
FIXED_POINT_DISTANCES_M = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100)
CONDITION = CONDITIONS[CONTROL_CONDITION]
OBSERVATION_DIM = CONDITION.observation_dim + PREVIEW_FEATURE_DIM * (
    len(FIXED_POINT_DISTANCES_M) - len(ROUTE_POINT_DISTANCES_M)
)
PROTECTED = (
    CONTROL_ROOT, CPU_STANDARD_OUTPUT, STANDARD_OUTPUT, LOOKAHEAD_OUTPUT, ROUND11_ARCHIVE,
    OUTPUT_DIR / "round11_followup1_cpu_metadrive", OUTPUT_DIR / "round11_followup2_cpu_metadrive",
)


def _profile(trial: str) -> bytes:
    source = CONTROL_ROOT / CONTROL_CONDITION / trial / "input_profile.toml"
    content = source.read_bytes()
    if content != _round11_profile(CONDITION, "cpu"):
        raise ValueError(f"{source}: saved control profile differs from the Round 11 CPU input")
    expected = tomllib.loads(content.decode("utf-8"))
    expected["lookahead"]["route_point_distances_m"] = list(FIXED_POINT_DISTANCES_M)
    insertion = f"route_point_distances_m = {list(FIXED_POINT_DISTANCES_M)}\n".encode()
    treatment = content.replace(b"route_points_enabled = true\n",
                                b"route_points_enabled = true\n" + insertion, 1)
    if tomllib.loads(treatment.decode("utf-8")) != expected:
        raise ValueError(f"{source}: treatment profile must change only fixed-distance route points")
    return treatment


def _manifest(root: Path, smoke: bool, *, create: bool) -> None:
    marker = root / "experiment.json"
    expected = {
        "experiment": "round12_fixed_points", "device": "cpu", "control_condition": CONTROL_CONDITION,
        "route_point_distances_m": list(FIXED_POINT_DISTANCES_M), "smoke": smoke,
    }
    if create:
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".experiment.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not marker.exists():
                if (root / CONTROL_CONDITION).exists():
                    raise ValueError(f"{root}: existing condition files require a fresh output root")
                pending = marker.with_suffix(".json.tmp")
                pending.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
                pending.replace(marker)
    if json.loads(marker.read_text(encoding="utf-8")) != expected:
        raise ValueError(f"{root}: output root belongs to a different experiment or smoke mode")


def _evaluate_finished(root: Path, model: str, trial: str, *, smoke: bool) -> None:
    import torch

    from .evaluate import EVALUATION_SEED, _evaluate
    from .round6_report import _require_fields
    from .round10_matrix_evaluate import _cases

    torch.set_num_threads(1)
    directory = root / "roach" / model
    with (directory / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for case in _cases(
            root, model, trial, REQUESTED_TIMESTEPS, comparison_condition=CONTROL_CONDITION,
            training_device="cpu", route_point_distances_m=FIXED_POINT_DISTANCES_M, smoke=smoke,
        ):
            case = replace(case, experiment_round=12)
            result = _evaluate(case, root, record_media=not smoke and case.stage == "comparison_x")
            _require_fields(result, {
                "status": "success", "deterministic": True, "evaluation_seed": EVALUATION_SEED,
                "evaluation_episodes": 1, "vec_observation_normalization": False, "vec_reward_normalization": False,
                "experiment_round": 12, "route_point_distances_m": list(FIXED_POINT_DISTANCES_M),
            }, root / "evaluation" / case.id / "result.json")
            episode = result["episodes"][0]
            if (episode["initial_speed_kmh"] != SPAWN_SPEED_KMH
                    or len(result["initial_observation"]) != OBSERVATION_DIM):
                raise ValueError(f"{case.id}: unexpected initial observation or measured speed")
            print(f"{case.id} transitions={case.x_timesteps} end={episode['termination_reason']} "
                  f"reward={result['mean_total_reward']:.3f}", flush=True)


def _run_case(trial_root: Path, trial: str, model: str, args: argparse.Namespace) -> None:
    phases = ("train", "evaluate") if args.phase == "all" else (args.phase,)
    options = ("--trial", trial, "--model", model)
    if args.smoke:
        options += ("--smoke",)
    if args.resume:
        options += ("--resume",)
    for phase in phases:
        _command(
            trial_root, trial_root / "input_profile.toml", f"{model}-{phase}", "run_round12_fixed_points",
            "--worker", "--phase", phase, *options,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--phase", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--trial", choices=TRIALS, help="Select one of trials A and D")
    parser.add_argument("--model", choices=MAP_SEEDS, help="Select one of the two turn directions")
    parser.add_argument("--smoke", action="store_true", help="Train and evaluate two 256-transition rollouts")
    parser.add_argument("--resume", action="store_true", help="Resume or verify an existing Round 12 run")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = (args.output_root or (SMOKE_OUTPUT if args.smoke else DEFAULT_OUTPUT)).resolve()
    if _overlaps(root, PROTECTED) or _overlaps_archive(root):
        parser.error("Select an output root separate from the existing comparisons.")

    if args.worker:
        if not (args.output_root and args.trial and args.model and args.phase != "all"
                and root.parts[-2:] == (CONTROL_CONDITION, args.trial)):
            parser.error("The worker requires its exact condition/trial directory, direction and phase.")
        _manifest(root.parents[1], args.smoke, create=False)
        profile = root / "input_profile.toml"
        if profile.read_bytes() != _profile(args.trial):
            raise ValueError(f"{profile}: expected the 15-distance CPU input profile")
        os.environ["SCS_TRANSFER_PROFILE"] = str(profile)
        if args.phase == "train":
            _train_configured_case(
                root, args.model, args.trial, OBSERVATION_DIM, smoke=args.smoke, resume=args.resume,
                prediction_weight=CONDITION.prediction_weight, device="cpu", arrival_reward_mode="metadrive",
            )
        else:
            _evaluate_finished(root, args.model, args.trial, smoke=args.smoke)
        return

    if args.smoke and root == DEFAULT_OUTPUT.resolve():
        parser.error("Select separate smoke and production output roots.")
    trials = (args.trial,) if args.trial else TRIALS
    models = (args.model,) if args.model else MAP_SEEDS
    profiles = {trial: _profile(trial) for trial in trials}
    trial_roots = {trial: root / CONTROL_CONDITION / trial for trial in trials}
    if any(trial_root.resolve() != trial_root for trial_root in trial_roots.values()):
        parser.error("Select condition and trial directories within the output root.")
    _manifest(root, args.smoke, create=args.phase != "evaluate")
    if args.phase != "evaluate":
        for trial, trial_root in trial_roots.items():
            _freeze_profile(trial_root, profiles[trial])
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(_run_case, trial_root, trial, model, args): (trial, model)
            for trial, trial_root in trial_roots.items() for model in models
        }
        try:
            for count, future in enumerate(as_completed(futures), start=1):
                future.result()
                trial, model = futures[future]
                print(f"{count}/{len(futures)} {args.phase} complete: {trial} {model}", flush=True)
        finally:
            for future in futures:
                future.cancel()


if __name__ == "__main__":
    main()
