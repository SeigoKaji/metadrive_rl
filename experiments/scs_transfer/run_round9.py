"""Train and evaluate the Round 9 reward comparisons on the Round 8 X courses."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tomllib
from zipfile import ZipFile

from project_paths import OUTPUT_DIR, PROJECT_ROOT

from .from_rest_budget_train import TRIALS, _train
from .round8_settings import CHECKPOINTS, MAP_SEEDS, POINTS_VARIANT, REQUESTED_TIMESTEPS


DEFAULT_OUTPUT = OUTPUT_DIR / "ppo_round9_280"
NO_LATERAL_OUTPUT = OUTPUT_DIR / "ppo_round9_280_no_lateral"
ARCHIVED_OUTPUTS = (OUTPUT_DIR / "ppo_round9", OUTPUT_DIR / "ppo_round9_no_lateral")
ROUND8_ARCHIVE = PROJECT_ROOT / "docs/round8_artifacts/round8_report.zip"
SPEED_MODES = ("legacy", "roach")
SPAWN_SPEED_KMH = 0
ROAD_SPEED_LIMIT_KMH = 60.0
VEHICLE_MAX_SPEED_KMH = 80.0
TARGET_LANES = {"X-R": 2, "X-L": 0}
OBSERVATION_DIM = 280


def _prepare_profile(root: Path, *, no_lateral: bool = False) -> Path:
    with ZipFile(ROUND8_ARCHIVE) as archive:
        content = archive.read(f"{POINTS_VARIANT.name}/input_profile.toml")
    if no_lateral:
        baseline = tomllib.loads(content.decode("utf-8"))
        lookahead = baseline["lookahead"]
        if (lookahead["lateral_accel_reward_enabled"], lookahead["lateral_accel_weight"],
                lookahead["max_lateral_accel"]) != (True, 0.1, 0.8):
            raise ValueError("Expected the Round 9 baseline to use lateral acceleration weight 0.1 and limit 0.8")
        content = content.replace(b"\nlateral_accel_weight = 0.1\n", b"\nlateral_accel_weight = 0.0\n")
        lookahead["lateral_accel_weight"] = 0.0
        if tomllib.loads(content.decode("utf-8")) != baseline:
            raise ValueError("The Round 9 comparison profile must change only lateral_accel_weight")
    return _freeze_profile(root, content)


def _freeze_profile(root: Path, content: bytes) -> Path:
    path = root / "input_profile.toml"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".profile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(f"{path}: existing profile differs from the requested comparison condition")
        else:
            pending = path.with_suffix(".toml.tmp")
            pending.write_bytes(content)
            pending.replace(path)
    return path


def _evaluate_run(
    root: Path, direction: str, mode: str, *, partial: bool, smoke: bool, progress_reward_mode: str = "current_lane",
    arrival_reward_enabled: bool | None = True,
) -> None:
    import torch

    from .environment import base_selection
    from .evaluate import Case, _evaluate
    from .train import ROUND6_SMOKE_ROLLOUT_STEPS, ROUND8_CONDITIONS, _read_json, _read_speed_compatible_config
    from .round6_settings import NUM_ENVS

    directory = root / mode / direction
    config_path = directory / "effective_config.json"
    summary_path = directory / "training_summary.json"
    if partial and not (config_path.is_file() and summary_path.is_file()):
        return
    summary = _read_json(summary_path)
    completed = summary["status"] == "success"
    if not completed and not partial:
        raise ValueError(f"{summary_path}: training is {summary['status']}")

    steps = CHECKPOINTS
    requested = REQUESTED_TIMESTEPS
    if smoke:
        rollout_size = NUM_ENVS * ROUND6_SMOKE_ROLLOUT_STEPS
        steps = (rollout_size, 2 * rollout_size)
        requested = steps[-1]
    if (summary["requested_total_timesteps"] != requested or summary["smoke"] != smoke
            or summary["speed_kmh"] != SPAWN_SPEED_KMH or summary["pretrained"]
            or summary["source_model_sha256"] is not None):
        raise ValueError(f"{summary_path}: unexpected training budget, speed, or initialization")
    if completed and (summary["actual_stage_timesteps"] != steps[-1] or summary["checkpoints"] != list(steps)):
        raise ValueError(f"{summary_path}: missing training checkpoints")

    selection = base_selection()
    config = _read_speed_compatible_config(
        config_path, VEHICLE_MAX_SPEED_KMH, mode, ROAD_SPEED_LIMIT_KMH, start_lane_observation=True,
        progress_reward_mode=progress_reward_mode,
        arrival_reward_enabled=arrival_reward_enabled,
    )
    seed = MAP_SEEDS[direction]
    saved = config["environment"]
    ppo = config["ppo"]
    if (saved["source"]["sha256"] != selection.source_sha256
            or saved["lookahead"] != selection.profile.lookahead_config
            or saved["map_name"] != "X" or saved["scenario_seeds"] != [seed]
            or saved["spawn_speed_kmh"] != SPAWN_SPEED_KMH or saved["observation_space"]["shape"] != [OBSERVATION_DIM]
            or config["trial"] != TRIALS[direction] or ppo["rl_seed"] != 0 or ppo["vec_normalize"]
            or config["transfer"]["source"] is not None):
        raise ValueError(f"{config_path}: unexpected five-point input or PPO configuration")

    torch.set_num_threads(1)
    condition = replace(ROUND8_CONDITIONS[direction], speed_kmh=SPAWN_SPEED_KMH)
    with (directory / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for step in steps:
            final = step == steps[-1]
            checkpoint = directory / "checkpoints" / f"{step:08d}.zip"
            ledger_path = checkpoint.with_suffix(".json")
            if not completed and (final or not ledger_path.is_file()):
                continue
            ledger = _read_json(ledger_path)
            digest = ledger["model_sha256"]
            if (ledger["update"]["stage_timesteps"] != step or ledger["update"]["experiment_id"] != direction
                    or final and summary["model_sha256"] != digest):
                raise ValueError(f"{ledger_path}: unexpected checkpoint metadata")
            if final:
                checkpoint = directory / "final.zip"
            case = Case(direction, "X", seed, SPAWN_SPEED_KMH, "comparison_x" if final else "diagnostics",
                        checkpoint, 0, 0, suffix=f"-{mode}" if final else f"-{mode}-{step:08d}",
                        expected_sha256=digest, condition=condition, target_lane_number=TARGET_LANES[direction],
                        profile_sha256=selection.source_sha256, x_timesteps=step)
            result = _evaluate(case, root, record_media=final)
            print(f"{case.id} transitions={step} end={result['episodes'][0]['termination_reason']} "
                  f"reward={result['mean_total_reward']:.3f}", flush=True)


def _command(root: Path, profile: Path, label: str, module: str, *options: str) -> None:
    env = {**os.environ, "SCS_TRANSFER_PROFILE": str(profile), "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "MPLBACKEND": "Agg",
           "MPLCONFIGDIR": str(root / ".mplconfig"), "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy",
           "PYGAME_HIDE_SUPPORT_PROMPT": "1", "PYTHONUNBUFFERED": "1"}
    args = [sys.executable, "-B", "-m", f"experiments.scs_transfer.{module}", "--output-root", str(root), *options]
    path = root / "commands" / f"{label}.log"
    path.parent.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat()
    print(f"{stamp} {path}", flush=True)
    with path.open("a", encoding="utf-8") as stream:
        print(f"\n{stamp} {shlex.join(args)}", file=stream, flush=True)
        status = subprocess.run(args, cwd=PROJECT_ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if status.returncode:
        raise RuntimeError(f"{label} exited with status {status.returncode}. See {path}")


def _evaluations_complete(root: Path, modes: tuple[str, ...]) -> bool:
    for mode in modes:
        for direction, seed in MAP_SEEDS.items():
            summary = root / mode / direction / "training_summary.json"
            if not summary.is_file():
                return False
            training = json.loads(summary.read_text(encoding="utf-8"))
            if training["status"] != "success" or training["checkpoints"] != list(CHECKPOINTS):
                return False
            case_prefix = f"{direction}-X-{seed}-{mode}"
            for step in CHECKPOINTS:
                case_id = case_prefix if step == CHECKPOINTS[-1] else f"{case_prefix}-{step:08d}"
                path = root / "evaluation" / case_id / "result.json"
                if not path.is_file():
                    return False
                result = json.loads(path.read_text(encoding="utf-8"))
                if (result["status"] != "success" or result["x_timesteps"] != step
                        or result.get("start_lane_observation") is not True
                        or len(result["initial_observation"]) != OBSERVATION_DIM):
                    return False
    return True


def _reports(root: Path, profile: Path, *, no_lateral: bool) -> None:
    standard = root == (NO_LATERAL_OUTPUT if no_lateral else DEFAULT_OUTPUT)
    lock_path = OUTPUT_DIR / ".round9_280-report.lock" if standard else root / ".report.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not standard:
            html = root / "report/index.html"
            if no_lateral:
                if _evaluations_complete(DEFAULT_OUTPUT, ("roach",)):
                    _command(root, profile, "report", "round9_lateral_report",
                             "--baseline-root", str(DEFAULT_OUTPUT), "--html", str(html))
            else:
                _command(root, profile, "controls", "round9_controls")
                _command(root, profile, "report", "round9_report", "--html", str(html))
            return

        if not _evaluations_complete(DEFAULT_OUTPUT, SPEED_MODES):
            return
        baseline_profile = DEFAULT_OUTPUT / "input_profile.toml"
        if not no_lateral or not (DEFAULT_OUTPUT / "controls.json").is_file():
            _command(DEFAULT_OUTPUT, baseline_profile, "controls", "round9_controls")
        report_options = (
            "--html", str(PROJECT_ROOT / "docs/round9_report.html"),
            "--gifs", str(PROJECT_ROOT / "docs/round9_gifs.html"),
        )
        if _evaluations_complete(NO_LATERAL_OUTPUT, ("roach",)):
            lateral_profile = NO_LATERAL_OUTPUT / "input_profile.toml"
            _command(NO_LATERAL_OUTPUT, lateral_profile, "report", "round9_lateral_report",
                     "--baseline-root", str(DEFAULT_OUTPUT),
                     "--html", str(PROJECT_ROOT / "docs/round9_no_lateral.html"))
            report_options += ("--lateral-root", str(NO_LATERAL_OUTPUT))
        _command(DEFAULT_OUTPUT, baseline_profile, "report", "round9_report", *report_options)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--phase", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--model", choices=MAP_SEEDS, help="Course to run (default: both)")
    parser.add_argument("--mode", choices=SPEED_MODES, help="Speed reward to run (default: both in parallel)")
    parser.add_argument("--no-lateral", action="store_true",
                        help="Run both Roach courses in parallel with lateral acceleration reward weight zero")
    parser.add_argument("--partial", action="store_true", help="Evaluate checkpoints already published by training")
    parser.add_argument("--smoke", action="store_true", help="Use two 8-step rollouts at a separate output root")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    default_root = NO_LATERAL_OUTPUT if args.no_lateral else DEFAULT_OUTPUT
    root = (args.output_root or default_root).resolve()
    if root in ARCHIVED_OUTPUTS:
        parser.error("The 280-input experiments require an output root separate from archived 277-input runs")
    if args.smoke and root == default_root.resolve():
        parser.error("--smoke requires a separate --output-root")
    if args.no_lateral and (args.mode == "legacy" or root == DEFAULT_OUTPUT.resolve()):
        parser.error("--no-lateral requires Roach and a separate output root from the Round 9 baseline")
    if not args.no_lateral and root == NO_LATERAL_OUTPUT.resolve():
        parser.error("This output root is reserved for --no-lateral")
    if args.partial and args.phase != "evaluate":
        parser.error("--partial requires --phase evaluate")
    profile = _prepare_profile(root, no_lateral=args.no_lateral)
    if args.worker:
        if not args.model or not args.mode or args.phase == "all":
            parser.error("--worker requires one course, speed reward mode, and phase")
        os.environ["SCS_TRANSFER_PROFILE"] = str(profile)
        if args.phase == "train":
            _train(root / args.mode, args.model, REQUESTED_TIMESTEPS, resume=True, smoke=args.smoke,
                   vehicle_max_speed_kmh=VEHICLE_MAX_SPEED_KMH, speed_reward_mode=args.mode,
                   road_speed_limit_kmh=ROAD_SPEED_LIMIT_KMH, start_lane_observation=True)
        else:
            _evaluate_run(root, args.model, args.mode, partial=args.partial, smoke=args.smoke)
        return

    directions = (args.model,) if args.model else MAP_SEEDS
    modes = (args.mode,) if args.mode else SPEED_MODES
    phases = ("train", "evaluate") if args.phase == "all" else (args.phase,)
    options = tuple(flag for flag, selected in (("--partial", args.partial), ("--smoke", args.smoke),
                                                ("--no-lateral", args.no_lateral)) if selected)
    full_run = args.phase == "all" and not (args.model or args.mode or args.smoke)
    if args.no_lateral:
        with ThreadPoolExecutor(max_workers=len(directions)) as pool:
            for phase in phases:
                jobs = [pool.submit(_command, root, profile, f"{direction}-roach-{phase}", "run_round9", "--worker",
                                    "--phase", phase, "--model", direction, "--mode", "roach", *options)
                        for direction in directions]
                for job in jobs:
                    job.result()
        if full_run:
            _reports(root, profile, no_lateral=True)
        return
    with ThreadPoolExecutor(max_workers=len(modes)) as pool:
        for direction in directions:
            for phase in phases:
                jobs = [pool.submit(_command, root, profile, f"{direction}-{mode}-{phase}", "run_round9", "--worker",
                                    "--phase", phase, "--model", direction, "--mode", mode, *options) for mode in modes]
                for job in jobs:
                    job.result()
    if full_run:
        _reports(root, profile, no_lateral=False)


if __name__ == "__main__":
    main()
