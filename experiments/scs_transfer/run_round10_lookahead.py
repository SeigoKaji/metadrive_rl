"""Run the eight Round 10 time-lookahead conditions with CUDA PPO and zero arrival reward."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

from project_paths import OUTPUT_DIR

from .from_rest_budget_train import _train
from .round6_settings import N_STEPS, NUM_ENVS
from .round8_settings import CHECKPOINTS, MAP_SEEDS, REQUESTED_TIMESTEPS
from .run_round9 import OBSERVATION_DIM, _command, _freeze_profile
from .run_round10 import DEFAULT_OUTPUT as ORIGINAL_ROUND10
from .run_round10 import (
    PROGRESS_REWARD_MODE, ROAD_SPEED_LIMIT_KMH, VEHICLE_MAX_SPEED_KMH, _overlaps_archive, _read_profile,
)
from .run_round10_matrix import DEFAULT_OUTPUT as ROUND10_MATRIX


DEFAULT_OUTPUT = OUTPUT_DIR / "ppo_round10_time_lookahead"
NO_ARRIVAL_REWARD_OUTPUT = OUTPUT_DIR / "ppo_round10_time_lookahead_no_arrival_reward"
VARIANT_DIMENSIONS = {"single_5s": OBSERVATION_DIM, "multi_1to5s": OBSERVATION_DIM + 12}
TRIALS = ("A", "D")
ENVIRONMENT_OPTIONS = {
    "vehicle_max_speed_kmh": VEHICLE_MAX_SPEED_KMH,
    "speed_reward_mode": "roach",
    "road_speed_limit_kmh": ROAD_SPEED_LIMIT_KMH,
    "start_lane_observation": True,
    "progress_reward_mode": PROGRESS_REWARD_MODE,
    "arrival_reward_enabled": False,
}


def _variant_profile(source: bytes, variant: str) -> bytes:
    profile = tomllib.loads(source.decode("utf-8"))
    lookahead = profile["lookahead"]
    if (lookahead["lookahead_time_s"] != 1.0 or not lookahead["route_points_enabled"]
            or profile["training"]["device"] != "cpu" or profile["evaluation"]["device"] != "cpu"):
        raise ValueError("Expected the archived Round 10 input profile with the 1 s observation and CPU device")

    lookahead.update(lookahead_time_s=5.0, lateral_lookahead_s=1.0, observation_normalization_m=100.0)
    lookahead_lines = b"lookahead_time_s = 5.0\nlateral_lookahead_s = 1.0\nobservation_normalization_m = 100.0\n"
    if variant == "multi_1to5s":
        lookahead["lookahead_times_s"] = [1.0, 2.0, 3.0, 4.0, 5.0]
        lookahead_lines += b"lookahead_times_s = [1.0, 2.0, 3.0, 4.0, 5.0]\n"
    profile["training"]["device"] = "cuda"

    before_evaluation, separator, evaluation = source.partition(b"\n[evaluation]\n")
    revised = before_evaluation.replace(b"\nlookahead_time_s = 1.0\n", b"\n" + lookahead_lines)
    revised = revised.replace(b'\ndevice = "cpu"\n', b'\ndevice = "cuda"\n')
    content = revised + separator + evaluation
    if tomllib.loads(content.decode("utf-8")) != profile:
        raise ValueError("The new profile differs from the intended time-lookahead and training-device changes")
    return content


def _check_cuda() -> None:
    # Probe in an independent process. The worker forks the CPU environments
    # before it initializes its CUDA policy, and the environments never use CUDA.
    subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import torch; "
            "x = torch.ones(1, device='cuda', requires_grad=True); x.sum().backward(); "
            "torch.cuda.synchronize(); print('CUDA training:', torch.cuda.get_device_name(0), flush=True)",
        ],
        check=True,
    )


def _train_configured_case(
    root: Path, direction: str, trial: str, observation_dim: int, *,
    smoke: bool, resume: bool, prediction_weight: float = 0.6, device: str = "cuda",
    arrival_reward_mode: str | None = None,
    target_speed_observation: bool = False,
    heading_reward_enabled: bool = False,
    heading_weight: float = 0.0,
    speed_reward_mode: str = "roach", speed_reward_lambda_over: float = 0.0,
) -> None:
    os.environ["SCS_TRANSFER_PROFILE"] = str(root / "input_profile.toml")
    from .environment import env_description
    from .train import ROUND6_SMOKE_ROLLOUT_STEPS

    environment_options = {**ENVIRONMENT_OPTIONS, "speed_reward_mode": speed_reward_mode,
                           "speed_reward_lambda_over": speed_reward_lambda_over}
    if arrival_reward_mode is not None:
        environment_options.update(arrival_reward_enabled=True, arrival_reward_mode=arrival_reward_mode)
    if target_speed_observation:
        environment_options["target_speed_observation"] = True
    if heading_reward_enabled or heading_weight != 0.0:
        environment_options.update(heading_reward_enabled=heading_reward_enabled, heading_weight=heading_weight)
    description = env_description("X", (MAP_SEEDS[direction],), 0, **environment_options)
    if description["observation_space"]["shape"] != [observation_dim]:
        raise ValueError(f"{root}: expected {observation_dim} observation values")
    _train(root / "roach", direction, REQUESTED_TIMESTEPS, resume=resume, smoke=smoke, trial=trial,
           require_cuda=device == "cuda", expected_prediction_reward_weight=prediction_weight, **environment_options)

    directory = root / "roach" / direction
    config = json.loads((directory / "effective_config.json").read_text())
    summary = json.loads((directory / "training_summary.json").read_text())
    initialization = json.loads((directory / "initialization.json").read_text())
    n_steps = ROUND6_SMOKE_ROLLOUT_STEPS if smoke else N_STEPS
    rollout = NUM_ENVS * n_steps
    checkpoints = [rollout, 2 * rollout] if smoke else list(CHECKPOINTS)
    if (config["trial"] != trial or config["ppo"]["num_envs"] != NUM_ENVS or config["ppo"]["n_steps"] != n_steps
            or config["ppo"]["rl_seed"] != 0 or config["ppo"]["device"].split(":")[0] != device
            or config["condition"]["pretrained"] or config["condition"]["speed_kmh"] != 0
            or config["condition"]["requested_total_timesteps"] != REQUESTED_TIMESTEPS
            or config["environment"].get("arrival_reward_enabled", True) is not environment_options["arrival_reward_enabled"]
            or config["environment"].get("arrival_reward_mode") != arrival_reward_mode
            or config["environment"].get("target_speed_observation", False) is not target_speed_observation
            or config["environment"].get("heading_reward") != description.get("heading_reward")
            or config["environment"].get("speed_reward_mode") != speed_reward_mode
            or config["environment"].get("speed_reward_lambda_over") != description.get("speed_reward_lambda_over")
            or config["environment"]["observation_space"]["shape"] != [observation_dim]
            or config["environment"]["lookahead"]["prediction_reward_weight"] != prediction_weight
            or initialization["timesteps"] != 0 or initialization["optimizer_state_entries"] != 0
            or initialization["source_model_sha256"] is not None
            or summary["status"] != "success" or summary["checkpoints"] != checkpoints):
        raise RuntimeError(f"{directory}: completed run differs from the requested {device} experiment")
    if device == "cuda":
        devices = json.loads((directory / "training_devices.json").read_text())
        if (devices["adam_moments"] != [devices["policy_parameters"]]
                or not devices["policy_parameters"].startswith("cuda:")):
            raise RuntimeError(f"{directory}: expected CUDA policy parameters and Adam moments")


def _train_case(root: Path, direction: str, trial: str, variant: str, *, smoke: bool, resume: bool) -> None:
    _train_configured_case(root, direction, trial, VARIANT_DIMENSIONS[variant], smoke=smoke, resume=resume)


def _run_case(root: Path, phase: str, variant: str, trial: str, direction: str, *, smoke: bool, resume: bool) -> None:
    trial_root = root / variant / trial
    options = ("--model", direction, "--trial", trial)
    if phase == "train":
        module = "run_round10_lookahead"
        options += ("--variant", variant, "--train-case")
        if smoke:
            options += ("--smoke",)
        if resume:
            options += ("--resume",)
    else:
        module = "round10_matrix_evaluate"
        options += ("--budget", str(REQUESTED_TIMESTEPS), "--lookahead-variant", variant)
    _command(trial_root, trial_root / "input_profile.toml", f"{direction}-{phase}", module, *options)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=NO_ARRIVAL_REWARD_OUTPUT)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--phase", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--variant", choices=VARIANT_DIMENSIONS, help="Run one lookahead variant")
    parser.add_argument("--trial", choices=TRIALS, help="Run one PPO trial")
    parser.add_argument("--model", choices=MAP_SEEDS, help="Run one direction")
    parser.add_argument("--smoke", action="store_true", help="Train two 8-step rollouts at a separate output root")
    parser.add_argument("--resume", action="store_true", help="Resume the same run from its last completed rollout")
    parser.add_argument("--train-case", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.output_root.resolve()
    if any(root.is_relative_to(protected.resolve()) or protected.resolve().is_relative_to(root)
           for protected in (ORIGINAL_ROUND10, ROUND10_MATRIX)):
        parser.error("Select a separate output directory for the time-lookahead results.")
    if (args.train_case or args.phase != "evaluate") and _overlaps_archive(root):
        parser.error("New training requires an output directory separate from the archived Round 10 lookahead runs.")
    if args.smoke and (
        root.is_relative_to(NO_ARRIVAL_REWARD_OUTPUT.resolve()) or args.phase == "evaluate"
    ):
        parser.error("--smoke requires a separate output root and runs only training.")
    if args.train_case:
        if not (args.variant and args.trial and args.model and root.parts[-2:] == (args.variant, args.trial)):
            parser.error("The training worker requires its exact variant/trial output directory.")
        _train_case(root, args.model, args.trial, args.variant, smoke=args.smoke, resume=args.resume)
        return

    phases = ("train",) if args.smoke else (("train", "evaluate") if args.phase == "all" else (args.phase,))
    variants = (args.variant,) if args.variant else VARIANT_DIMENSIONS
    trials = (args.trial,) if args.trial else TRIALS
    directions = (args.model,) if args.model else MAP_SEEDS
    source = _read_profile(ORIGINAL_ROUND10)
    if "train" in phases:
        _check_cuda()
    for variant in variants:
        profile = _variant_profile(source, variant)
        for trial in trials:
            _freeze_profile(root / variant / trial, profile)
    cases = [(variant, trial, direction) for variant in variants for trial in trials for direction in directions]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for phase in phases:
            futures = [pool.submit(_run_case, root, phase, variant, trial, direction,
                                   smoke=args.smoke, resume=args.resume) for variant, trial, direction in cases]
            for future in futures:
                future.result()


if __name__ == "__main__":
    main()
