"""Evaluate one completed Round 10 or Round 11 course and PPO trial."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import fcntl
from pathlib import Path

import torch

from lookahead_learning.geometry import ROUTE_POINT_DISTANCES_M

from .environment import BASE_PROFILE, env_description
from .evaluate import EVALUATION_SEED, Case, _evaluate
from .from_rest_budget_evaluate import _checkpoint, _initial_policy_digest
from .from_rest_budget_train import BUDGETS
from .round6_report import _require_fields
from .round6_settings import INITIAL_LEARNING_RATE, N_STEPS, NUM_ENVS, TRIALS
from .round8_settings import MAP_SEEDS, POINTS_VARIANT
from .run_round9 import OBSERVATION_DIM, ROAD_SPEED_LIMIT_KMH, SPAWN_SPEED_KMH, TARGET_LANES, VEHICLE_MAX_SPEED_KMH
from .run_round10 import PROGRESS_REWARD_MODE
from .run_round11 import CONDITIONS as COMPARISON_CONDITIONS
from .train import ROUND6_SMOKE_ROLLOUT_STEPS, ROUND8_CONDITIONS, _read_json


LOOKAHEAD_VARIANTS = {
    "single_5s": (5.0,),
    "multi_1to5s": (1.0, 2.0, 3.0, 4.0, 5.0),
}
PREDICTION_HORIZONS = {"standard_1s": (1.0,), **LOOKAHEAD_VARIANTS}


@dataclass(frozen=True, kw_only=True)
class MatrixCase(Case):
    trial: str
    budget: int
    lookahead_variant: str | None = None
    comparison_condition: str | None = None
    training_device: str = "cuda"
    route_point_distances_m: tuple[float, ...] | None = None
    experiment_round: int | None = None

    def metadata(self, root: Path) -> dict:
        metadata = {**super().metadata(root), "trial": self.trial, "requested_total_timesteps": self.budget}
        if self.lookahead_variant is not None:
            metadata.update(
                lookahead_variant=self.lookahead_variant,
                prediction_horizons_s=list(PREDICTION_HORIZONS[self.lookahead_variant]),
                training_device=self.training_device,
                evaluation_device="cpu",
            )
        if self.comparison_condition is not None:
            condition = COMPARISON_CONDITIONS[self.comparison_condition]
            metadata.update(comparison_condition=self.comparison_condition,
                            experiment_round=self.experiment_round or condition.experiment_round,
                            prediction_reward_weight=condition.prediction_weight)
        if self.route_point_distances_m is not None:
            metadata["route_point_distances_m"] = list(self.route_point_distances_m)
        return metadata


def _cases(
    root: Path, model: str, trial: str, budget: int, lookahead_variant: str | None = None, *,
    comparison_condition: str | None = None, training_device: str = "cuda",
    target_speed_observation: bool = False,
    speed_reward_mode: str = "roach", speed_reward_lambda_over: float = 0.0,
    route_point_distances_m: tuple[float, ...] | None = None, smoke: bool = False,
) -> list[MatrixCase]:
    directory = root / "roach" / model
    summary_path = directory / "training_summary.json"
    summary = _read_json(summary_path)
    n_steps = ROUND6_SMOKE_ROLLOUT_STEPS if smoke else N_STEPS
    rollout_size = NUM_ENVS * n_steps
    requested = 2 * rollout_size if smoke else budget
    steps = list(range(rollout_size, requested + rollout_size, rollout_size))
    condition = replace(ROUND8_CONDITIONS[model], speed_kmh=SPAWN_SPEED_KMH, requested_total_timesteps=budget)
    condition_fields = {**asdict(condition), "map_seeds": list(condition.map_seeds)}
    _require_fields(summary, {
        **condition_fields, "requested_total_timesteps": requested,
        "status": "success", "trial": trial, "smoke": smoke, "checkpoints": steps,
        "actual_stage_timesteps": steps[-1], "rollout_updates": len(steps), "source_model_sha256": None,
    }, summary_path)

    path = directory / "effective_config.json"
    config = _read_json(path)
    _require_fields(config, {
        "condition": condition_fields, "trial": trial, "smoke": smoke, "requested_total_timesteps": requested,
    }, path)
    _require_fields(config["transfer"], {"source": None, "source_model_sha256": None}, path)
    _require_fields(config["evaluation"], {"deterministic": True, "episodes_per_condition": 1}, path)
    _initial_policy_digest(directory / "initialization.json")

    seed = MAP_SEEDS[model]
    saved = config["environment"]
    prediction_weight = 0.6
    if comparison_condition is not None:
        selected = COMPARISON_CONDITIONS[comparison_condition]
        lookahead_variant = selected.variant
        prediction_weight = selected.prediction_weight
        if training_device == "cpu":
            _require_fields(saved, {"arrival_reward_mode": "metadrive"}, path)
        else:
            _require_fields(saved, {"arrival_reward_enabled": False}, path)
    elif training_device != "cuda":
        raise ValueError("CPU lookahead evaluation requires a Round 10/11 comparison condition")
    heading = saved.get("heading_reward")
    heading_options = (
        {"heading_reward_enabled": heading["enabled"], "heading_weight": heading["weight"]}
        if heading is not None else {}
    )
    runtime = env_description(
        "X", (seed,), SPAWN_SPEED_KMH, vehicle_max_speed_kmh=VEHICLE_MAX_SPEED_KMH,
        speed_reward_mode=speed_reward_mode, speed_reward_lambda_over=speed_reward_lambda_over,
        road_speed_limit_kmh=ROAD_SPEED_LIMIT_KMH,
        start_lane_observation=True, progress_reward_mode=PROGRESS_REWARD_MODE,
        arrival_reward_enabled=saved.get("arrival_reward_enabled", True),
        arrival_reward_mode=saved.get("arrival_reward_mode"),
        target_speed_observation=target_speed_observation,
        **heading_options,
    )
    runtime["source"]["path"] = saved["source"]["path"]
    if runtime != saved:
        raise ValueError(f"{path}: saved environment differs from the evaluation environment ({BASE_PROFILE})")
    horizons = (1.0,) if lookahead_variant is None else PREDICTION_HORIZONS[lookahead_variant]
    distances = ROUTE_POINT_DISTANCES_M if route_point_distances_m is None else route_point_distances_m
    added_points = len(distances) - len(ROUTE_POINT_DISTANCES_M)
    observation_dim = OBSERVATION_DIM + 3 * (len(horizons) - 1 + added_points) + int(target_speed_observation)
    _require_fields(saved["observation_space"], {"type": "Box", "shape": [observation_dim]}, path)
    _require_fields(saved["host"], {"speed_reward": 0.1}, path)
    _require_fields(saved["route_points"], {"distances_m": list(distances)}, path)
    _require_fields(saved["lookahead"], {
        "lateral_accel_reward_enabled": True, "lateral_accel_weight": 0.1, "max_lateral_accel": 0.8,
        "prediction_reward_enabled": True, "prediction_reward_weight": prediction_weight,
        "lookahead_time_s": horizons[-1],
    }, path)
    if lookahead_variant is not None:
        if lookahead_variant == "standard_1s":
            if (saved["lookahead"].get("lateral_lookahead_s", 1.0) != 1.0
                    or saved["lookahead"].get("observation_normalization_m", 10.0) != 10.0):
                raise ValueError(f"{path}: unexpected standard observation or lateral lookahead")
        else:
            _require_fields(saved["lookahead"], {"lateral_lookahead_s": 1.0, "observation_normalization_m": 100.0},
                            path)
        configured_horizons = saved["lookahead"].get("lookahead_times_s", [horizons[-1]])
        if configured_horizons != list(horizons) or config["ppo"]["device"].split(":")[0] != training_device:
            raise ValueError(f"{path}: training horizons or device does not match {lookahead_variant}")

    settings = TRIALS[trial]
    arch = {head: [POINTS_VARIANT.hidden_width] * 2 for head in ("pi", "vf")}
    _require_fields(config["ppo"], {
        "rl_seed": 0, "vec_normalize": False, "n_steps": n_steps, "num_envs": NUM_ENVS, "net_arch": arch,
        "batch_size": settings.batch_size, "n_epochs": settings.n_epochs, "learning_rate": INITIAL_LEARNING_RATE,
        "learning_rate_final": settings.final_learning_rate,
        "learning_rate_schedule": "linear_by_rollout" if trial == "D" else "constant",
        "planned_rollouts": len(steps), "checkpoint_interval_transitions": rollout_size,
    }, path)

    cases = []
    for step in steps:
        checkpoint, _, ledger = _checkpoint(directory, model, step, summary, config)
        final = step == steps[-1]
        cases.append(MatrixCase(
            model, "X", seed, SPAWN_SPEED_KMH, "comparison_x" if final else "diagnostics", checkpoint, 0, 0,
            suffix="-roach" if final else f"-roach-{step:08d}", expected_sha256=ledger["model_sha256"],
            condition=condition, target_lane_number=TARGET_LANES[model],
            profile_sha256=saved["source"]["sha256"], x_timesteps=step, trial=trial, budget=requested,
            lookahead_variant=lookahead_variant, comparison_condition=comparison_condition,
            training_device=training_device, route_point_distances_m=route_point_distances_m,
        ))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set SCS_TRANSFER_PROFILE to the input profile saved with the training run.",
    )
    parser.add_argument("--output-root", type=Path, required=True, help="Output directory for this budget and trial")
    parser.add_argument("--model", choices=MAP_SEEDS, required=True)
    parser.add_argument("--budget", type=int, choices=BUDGETS, required=True)
    parser.add_argument("--trial", choices=("A", "D"), required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--lookahead-variant", choices=LOOKAHEAD_VARIANTS)
    group.add_argument("--comparison-condition", choices=COMPARISON_CONDITIONS)
    parser.add_argument("--training-device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if (args.lookahead_variant is not None or args.comparison_condition is not None) and args.budget != BUDGETS[0]:
        parser.error("Lookahead comparisons use the 600000-step budget")
    root = args.output_root.resolve()
    torch.set_num_threads(1)

    directory = root / "roach" / args.model
    with (directory / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for case in _cases(root, args.model, args.trial, args.budget, args.lookahead_variant,
                           comparison_condition=args.comparison_condition, training_device=args.training_device):
            result = _evaluate(case, root, record_media=case.stage == "comparison_x")
            _require_fields(result, {
                "status": "success", "deterministic": True, "evaluation_seed": EVALUATION_SEED,
                "evaluation_episodes": 1, "vec_observation_normalization": False, "vec_reward_normalization": False,
            }, root / "evaluation" / case.id / "result.json")
            episode = result["episodes"][0]
            if episode["initial_speed_kmh"] != SPAWN_SPEED_KMH:
                raise ValueError(f"{case.id}: unexpected measured reset speed")
            print(f"{case.id} transitions={case.x_timesteps} end={episode['termination_reason']} "
                  f"reward={result['mean_total_reward']:.3f}", flush=True)


if __name__ == "__main__":
    main()
