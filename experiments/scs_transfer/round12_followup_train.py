"""Train one standing-start PPO run in the Round 12 follow-up."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import tomllib
from zipfile import ZipFile

from lookahead_learning.geometry import ROUTE_POINT_DISTANCES_M
from project_paths import OUTPUT_DIR, PROJECT_ROOT

from . import round6_settings
from .round8_settings import MAP_SEEDS, POINTS_VARIANT, REQUESTED_TIMESTEPS
from .round12_heading_calibration import HEADING_WEIGHT
from .run_round9 import _freeze_profile
from .run_round10_lookahead import ENVIRONMENT_OPTIONS
from .run_round12_fixed_points import FIXED_POINT_DISTANCES_M


OUTPUT = OUTPUT_DIR / "round12_followup20"
SMOKE_OUTPUT = OUTPUT_DIR / "round12_followup20_smoke"
SEEDS = (0, 1, 2)
GOAL_REWARD = 10.0
CONTROL_DT = 0.1
PHYSICAL_DT = 0.02
HIDDEN_WIDTH = POINTS_VARIANT.hidden_width
_ARCHIVE = PROJECT_ROOT / "docs/cpu_metadrive_artifacts"
_STANDARD_PROFILE = _ARCHIVE / "ppo_round10_cpu_metadrive/standard_1s/D/input_profile.toml"
_PHOTO_PROFILE = _ARCHIVE / "round12_combined/data/new/multi_1to5s_w005/D/input_profile.toml"


@dataclass(frozen=True)
class Arm:
    condition: str = "standard_1s"
    device: str = "cpu"
    trial: str | None = "D"
    observation_dim: int = 280
    route_point_distances_m: tuple[float, ...] = ROUTE_POINT_DISTANCES_M
    prediction_horizons_s: tuple[float, ...] = (1.0,)
    prediction_weight: float = 0.6
    heading_weight: float = 0.0
    speed_reward_mode: str = "roach"
    speed_reward_lambda_over: float = 0.0
    num_envs: int = round6_settings.NUM_ENVS
    n_steps: int = round6_settings.N_STEPS
    batch_size: int = round6_settings.TRIALS["D"].batch_size
    n_epochs: int = round6_settings.TRIALS["D"].n_epochs
    learning_rate_final: float = round6_settings.TRIALS["D"].final_learning_rate
    smoke_n_steps: int = 8

    @property
    def environment_options(self) -> dict:
        return {
            **ENVIRONMENT_OPTIONS,
            "arrival_reward_enabled": True,
            "arrival_reward_mode": "metadrive",
            "heading_reward_enabled": self.heading_weight > 0.0,
            "heading_weight": self.heading_weight,
            "speed_reward_mode": self.speed_reward_mode,
            "speed_reward_lambda_over": self.speed_reward_lambda_over,
        }

    def rollout_size(self, smoke: bool) -> int:
        return self.num_envs * (self.smoke_n_steps if smoke else self.n_steps)

    def checkpoints(self, smoke: bool) -> tuple[int, ...]:
        rollout_size = self.rollout_size(smoke)
        requested = 2 * rollout_size if smoke else REQUESTED_TIMESTEPS
        return tuple(range(rollout_size, requested + rollout_size, rollout_size))


ARMS = {
    "photo15": Arm(
        condition="multi_1to5s_w005", device="cuda", trial=None, observation_dim=322,
        route_point_distances_m=FIXED_POINT_DISTANCES_M,
        prediction_horizons_s=(1.0, 2.0, 3.0, 4.0, 5.0), prediction_weight=0.05,
        heading_weight=HEADING_WEIGHT, num_envs=4, n_steps=4096, batch_size=64, n_epochs=10,
        learning_rate_final=round6_settings.INITIAL_LEARNING_RATE, smoke_n_steps=16,
    ),
    "base5": Arm(),
    "heading5": Arm(heading_weight=HEADING_WEIGHT),
    "asymmetric5": Arm(
        heading_weight=HEADING_WEIGHT, speed_reward_mode="roach_asymmetric", speed_reward_lambda_over=1.0,
    ),
}


def case_root(output_root: Path, arm: str, seed: int, direction: str) -> Path:
    return output_root / arm / f"seed_{seed}" / direction


def profile_bytes(arm: str, seed: int, smoke: bool) -> bytes:
    plan = ARMS[arm]
    source = _PHOTO_PROFILE if arm == "photo15" else _STANDARD_PROFILE
    content = source.read_bytes().decode("utf-8")
    parsed = tomllib.loads(content)
    lookahead = parsed["lookahead"]
    if (
        tuple(lookahead.get("route_point_distances_m", ROUTE_POINT_DISTANCES_M)) != plan.route_point_distances_m
        or tuple(lookahead.get("lookahead_times_s", [lookahead["lookahead_time_s"]])) != plan.prediction_horizons_s
        or lookahead["prediction_reward_weight"] != plan.prediction_weight
    ):
        raise ValueError(f"{source}: unexpected Round 12 lookahead settings")

    before, marker, after = content.partition("\n[training]\n")
    training, end_marker, rest = after.partition("\n[evaluation]\n")
    options = {
        "seed": seed,
        "num_envs": plan.num_envs,
        "n_steps": plan.smoke_n_steps if smoke else plan.n_steps,
        "total_timesteps": 2 * plan.rollout_size(smoke) if smoke else REQUESTED_TIMESTEPS,
        "device": plan.device,
        "batch_size": plan.batch_size,
        "n_epochs": plan.n_epochs,
    }
    for key, value in options.items():
        old_value = parsed["training"][key]
        training = training.replace(f"{key} = {json.dumps(old_value)}\n", f"{key} = {json.dumps(value)}\n", 1)
    revised = before + marker + training + end_marker + rest
    parsed["training"].update(options)
    if tomllib.loads(revised) != parsed:
        raise ValueError(f"{source}: unexpected training settings while freezing profile")
    return revised.encode("utf-8")


def _contract(arm: str, seed: int, direction: str, smoke: bool) -> dict:
    plan = ARMS[arm]
    return {
        "experiment": OUTPUT.name,
        "schema_version": 1,
        "arm": arm,
        "rl_seed": seed,
        "direction": direction,
        "map_seed": MAP_SEEDS[direction],
        "smoke": smoke,
        "profile_sha256": sha256(profile_bytes(arm, seed, smoke)).hexdigest(),
        "trial": plan.trial,
        "net_arch": {"pi": [HIDDEN_WIDTH, HIDDEN_WIDTH], "vf": [HIDDEN_WIDTH, HIDDEN_WIDTH]},
        "environment_options": plan.environment_options,
        "control_dt": CONTROL_DT,
        "physical_dt": PHYSICAL_DT,
        "goal_reward": GOAL_REWARD,
        "learning_rate_final": plan.learning_rate_final,
        "checkpoints": list(plan.checkpoints(smoke)),
    }


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_effective(config: dict, arm: str, seed: int, direction: str, smoke: bool) -> None:
    plan = ARMS[arm]
    contract = _contract(arm, seed, direction, smoke)
    ppo = config["ppo"]
    environment = config["environment"]
    lookahead = environment["lookahead"]
    heading = {"enabled": True, "weight": plan.heading_weight} if plan.heading_weight else None
    lambda_over = plan.speed_reward_lambda_over if plan.speed_reward_mode == "roach_asymmetric" else None
    if (
        config.get("trial") != plan.trial or config["smoke"] is not smoke
        or config["requested_total_timesteps"] != (2 * plan.rollout_size(smoke) if smoke else REQUESTED_TIMESTEPS)
        or config["condition"]["id"] != direction or config["condition"]["pretrained"]
        or environment["source"]["sha256"] != contract["profile_sha256"]
        or environment["scenario_seeds"] != [MAP_SEEDS[direction]] or environment["spawn_speed_kmh"] != 0
        or environment["arrival_reward_mode"] != "metadrive" or not environment.get("arrival_reward_enabled", True)
        or environment["host"]["success_reward"] != GOAL_REWARD
        or (environment["control_dt"], environment["physical_dt"]) != (CONTROL_DT, PHYSICAL_DT)
        or environment.get("heading_reward") != heading
    ):
        raise ValueError(f"{arm} seed {seed} {direction}: effective environment differs from the run plan")
    if (
        environment["speed_reward_mode"] != plan.speed_reward_mode
        or environment.get("speed_reward_lambda_over") != lambda_over
        or environment["observation_space"]["shape"] != [plan.observation_dim]
        or tuple(environment["route_points"]["distances_m"]) != plan.route_point_distances_m
        or lookahead["prediction_reward_weight"] != plan.prediction_weight
        or tuple(lookahead.get("lookahead_times_s", [lookahead["lookahead_time_s"]])) != plan.prediction_horizons_s
    ):
        raise ValueError(f"{arm} seed {seed} {direction}: effective lookahead or reward differs from the run plan")
    if (
        ppo["rl_seed"] != seed or ppo["ppo_seed_argument"] != seed
        or ppo["device"].split(":")[0] != plan.device or ppo["net_arch"] != contract["net_arch"]
        or ppo["num_envs"] != plan.num_envs or ppo["n_steps"] != (plan.smoke_n_steps if smoke else plan.n_steps)
        or ppo["batch_size"] != plan.batch_size or ppo["n_epochs"] != plan.n_epochs
        or ppo["checkpoint_interval_transitions"] != plan.rollout_size(smoke)
        or ppo["learning_rate"] != round6_settings.INITIAL_LEARNING_RATE
        or ppo.get("learning_rate_final", ppo["learning_rate"]) != plan.learning_rate_final
        or ppo["learning_rate_schedule"] != ("constant" if plan.trial is None else "linear_by_rollout")
        or ppo["vec_normalize"]
    ):
        raise ValueError(f"{arm} seed {seed} {direction}: effective PPO settings differ from the run plan")


def validate_run(output_root: Path, arm: str, seed: int, direction: str, smoke: bool) -> dict:
    """Verify a run's saved contract, effective settings, and fresh initialization."""
    root = case_root(output_root, arm, seed, direction)
    contract = _contract(arm, seed, direction, smoke)
    if _read_json(root / "run_plan.json") != contract or sha256((root / "input_profile.toml").read_bytes()).hexdigest() != contract["profile_sha256"]:
        raise ValueError(f"{root}: saved run plan or profile differs from the requested run")
    directory = root / "roach" / direction
    config = _read_json(directory / "effective_config.json")
    _check_effective(config, arm, seed, direction, smoke)
    initialization = _read_json(directory / "initialization.json")
    if (
        initialization["rl_seed"] != seed or initialization["ppo_seed"] != seed
        or initialization["timesteps"] != 0 or initialization["optimizer_state_entries"] != 0
        or initialization["source_model_sha256"] is not None
    ):
        raise ValueError(f"{directory}: expected a fresh seeded PPO initialization")
    return config


def _train(output_root: Path, arm: str, seed: int, direction: str, *, smoke: bool, resume: bool) -> None:
    import pickle
    import random

    import numpy as np
    import torch

    from .environment import BASE_PROFILE
    from .train import ROUND8_CONDITIONS, TrainingRun, _sha256_file, _weights_sha256, _write_json

    root = case_root(output_root, arm, seed, direction)
    if BASE_PROFILE != root / "input_profile.toml":
        raise RuntimeError("Load the frozen SCS_TRANSFER_PROFILE before importing the training environment")
    plan = ARMS[arm]

    class FollowupRun(TrainingRun):
        def _create_model(self, env, source):
            model = super()._create_model(env, source)
            if model.device.type != plan.device or model.rollout_buffer.device.type != plan.device:
                raise RuntimeError(f"Expected policy and rollout samples on {plan.device}")
            if self.history:
                if model.seed != seed:
                    raise ValueError(f"Checkpoint SB3 seed is {model.seed}, expected {seed}")
                return model

            # TrainingRun seeds global RNGs before creating the policy. Seed the
            # live SB3 model afterward so the seed is persisted in its archives.
            model.seed = seed
            model.set_random_seed(seed)
            optimizer = model.policy.optimizer
            std = model.policy.log_std.detach().exp().cpu().tolist()
            if (
                source is not None or model.num_timesteps != 0 or optimizer.state or std != [1.0, 1.0]
                or not model.policy.log_std.requires_grad or model.action_space.low.tolist() != [-1.0, -1.0]
                or model.action_space.high.tolist() != [1.0, 1.0]
            ):
                raise RuntimeError("Expected fresh PPO and Adam, and trainable unit action standard deviations")
            receipt = {
                "source_model_sha256": None,
                "rl_seed": seed,
                "ppo_seed": model.seed,
                "timesteps": int(model.num_timesteps),
                "policy_sha256": _weights_sha256(model.policy),
                "optimizer": type(optimizer).__name__,
                "optimizer_state_entries": len(optimizer.state),
                "steer_std": std[0],
                "pedal_std": std[1],
                "log_std_trainable": model.policy.log_std.requires_grad,
                "action_low": model.action_space.low.tolist(),
                "action_high": model.action_space.high.tolist(),
                "rng_sha256": {
                    "python": sha256(pickle.dumps(random.getstate())).hexdigest(),
                    "numpy": sha256(pickle.dumps(np.random.get_state())).hexdigest(),
                    "torch": sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                },
            }
            path = self.run_dir / "initialization.json"
            if path.exists():
                if _read_json(path) != receipt:
                    raise ValueError(f"{path}: initialization differs from the previous attempt")
            else:
                _write_json(path, receipt)
            return model

        def _effective(self, model, environment, source):
            config = super()._effective(model, environment, source)
            config["ppo"]["ppo_seed_argument"] = model.seed
            _check_effective(config, arm, seed, direction, smoke)
            return config

        def _record(self, model):
            if plan.device == "cuda" and not self.history:
                optimizer_states = model.policy.optimizer.state.values()
                moment_devices = {str(state[key].device) for state in optimizer_states for key in ("exp_avg", "exp_avg_sq")}
                parameter_device = str(next(model.policy.parameters()).device)
                if not parameter_device.startswith("cuda:") or moment_devices != {parameter_device}:
                    raise RuntimeError(f"Expected CUDA policy parameters and Adam moments, got {moment_devices}")
                _write_json(self.run_dir / "training_devices.json", {
                    "policy_parameters": parameter_device,
                    "sampled_rollout_batches": str(model.rollout_buffer.device),
                    "adam_moments": sorted(moment_devices),
                    "adam_step_counters": sorted({str(state["step"].device) for state in optimizer_states}),
                    "first_verified_transitions": int(model.num_timesteps),
                })
            super()._record(model)

    torch.set_num_threads(1)
    condition = replace(ROUND8_CONDITIONS[direction], speed_kmh=0)
    run = FollowupRun(condition, root / "roach", resume, smoke, plan.trial, HIDDEN_WIDTH,
                      expected_prediction_reward_weight=plan.prediction_weight, **plan.environment_options)
    if smoke and plan.trial is None:
        run.n_steps = plan.smoke_n_steps
        run.ppo_kwargs["n_steps"] = run.n_steps
        run.rollout_size = plan.rollout_size(smoke)
        run.expected_rollouts = 2
        run.requested = run.expected_steps = plan.checkpoints(smoke)[-1]
    if (run.seed, run.n_envs, run.rollout_size) != (seed, plan.num_envs, plan.rollout_size(smoke)):
        raise RuntimeError("TrainingRun parameters differ from the frozen run plan")
    if run.config_path.exists():
        validate_run(output_root, arm, seed, direction, smoke)
    run.run()
    validate_run(output_root, arm, seed, direction, smoke)
    summary = _read_json(run.summary_path)
    if (
        summary["status"] != "success" or tuple(summary["checkpoints"]) != plan.checkpoints(smoke)
        or summary["model_sha256"] != _sha256_file(run.final_model)
    ):
        raise ValueError(f"{run.run_dir}: final checkpoint does not match the training summary")
    with ZipFile(run.final_model) as archive:
        if json.loads(archive.read("data"))["seed"] != seed:
            raise ValueError(f"{run.final_model}: SB3 archive has an unexpected seed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--direction", choices=MAP_SEEDS, required=True)
    parser.add_argument("--smoke", action="store_true", help="Train two short rollouts")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest completed rollout")
    args = parser.parse_args()
    output_root = (args.output_root or (SMOKE_OUTPUT if args.smoke else OUTPUT)).resolve()
    other_root = OUTPUT if args.smoke else SMOKE_OUTPUT
    if output_root.is_relative_to(other_root) or other_root.is_relative_to(output_root):
        parser.error("Use separate output roots for smoke and production runs")
    root = case_root(output_root, args.arm, args.seed, args.direction)
    if root.resolve() != root:
        parser.error("Run directories must stay inside the experiment root")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = _contract(args.arm, args.seed, args.direction, args.smoke)
        path = root / "run_plan.json"
        if path.exists():
            if _read_json(path) != contract:
                raise ValueError(f"{path}: saved run plan differs from the requested run")
        elif (root / "roach").exists():
            raise ValueError(f"{root}: training data exists without a run plan")
        else:
            pending = path.with_suffix(".json.tmp")
            pending.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
            pending.replace(path)
        profile = _freeze_profile(root, profile_bytes(args.arm, args.seed, args.smoke))
        os.environ.update(SCS_TRANSFER_PROFILE=str(profile), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                          MKL_NUM_THREADS="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(root / ".mplconfig"),
                          SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1")
        _train(output_root, args.arm, args.seed, args.direction, smoke=args.smoke, resume=args.resume)


if __name__ == "__main__":
    main()
