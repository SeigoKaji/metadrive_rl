"""Evaluate one Round 12 follow-up run with its unmodified deterministic PPO policy."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import fcntl
import json
import math
import os
from pathlib import Path
from zipfile import ZipFile

import torch

from lookahead_learning.adapter import PREVIEW_FEATURE_DIM

from . import environment
from .evaluate import Case, EVALUATION_SEED, _evaluate, _read_step_trace
from .roach_speed import roach_speed_quality
from .round6_report import _require_fields
from .round8_settings import MAP_SEEDS, REQUESTED_TIMESTEPS, ROLLOUT_SIZE
from .round12_followup_train import ARMS, GOAL_REWARD, OUTPUT, SEEDS, SMOKE_OUTPUT, case_root, validate_run
from .run_round9 import SPAWN_SPEED_KMH, TARGET_LANES
from .train import ROUND8_CONDITIONS, _read_json


def evaluation_checkpoints(arm: str, smoke: bool = False) -> tuple[int, ...]:
    """End each series at its own final update, with a common transition grid beforehand."""
    checkpoints = ARMS[arm].checkpoints(smoke)
    if smoke:
        return tuple(checkpoints)
    return (*range(ROLLOUT_SIZE, REQUESTED_TIMESTEPS, ROLLOUT_SIZE), checkpoints[-1])


@dataclass(frozen=True, kw_only=True)
class FollowupCase(Case):
    arm: str
    rl_seed: int
    smoke: bool
    budget: int

    def make_env(self):
        from stable_baselines3.common.utils import set_random_seed

        # PPO.load restores the model's training seed. Use the common evaluation seed for the rollout.
        set_random_seed(EVALUATION_SEED)
        return super().make_env()

    def metadata(self, root: Path) -> dict:
        plan = ARMS[self.arm]
        return {
            **super().metadata(root),
            "algorithm": "PPO",
            "controller": "ordinary_ppo",
            "arm": self.arm,
            "rl_seed": self.rl_seed,
            "smoke": self.smoke,
            "trial": plan.trial,
            "requested_total_timesteps": self.budget,
            "experiment_round": 12,
            "comparison_condition": plan.condition,
            "training_device": plan.device,
            "evaluation_device": "cpu",
            "target_speed_observation": False,
            "route_point_distances_m": list(plan.route_point_distances_m),
            "prediction_horizons_s": list(plan.prediction_horizons_s),
            "prediction_reward_weight": plan.prediction_weight,
            "heading_reward": {"enabled": plan.heading_weight > 0, "weight": plan.heading_weight},
            "speed_reward_mode": plan.speed_reward_mode,
            "speed_reward_lambda_over": plan.speed_reward_lambda_over,
            "arrival_reward_mode": "metadrive",
            "arrival_reward_enabled": True,
            "success_reward": GOAL_REWARD,
            "gif_source": "metadrive_render" if self.stage == "comparison_x" else None,
        }


def _cases(output: Path, arm: str, seed: int, direction: str, smoke: bool) -> tuple[list[FollowupCase], dict]:
    plan = ARMS[arm]
    run = case_root(output, arm, seed, direction) / "roach" / direction
    checkpoints = plan.checkpoints(smoke)
    budget = checkpoints[-1] if smoke else REQUESTED_TIMESTEPS
    condition = replace(ROUND8_CONDITIONS[direction], speed_kmh=SPAWN_SPEED_KMH)
    map_seed = MAP_SEEDS[direction]
    summary_path = run / "training_summary.json"
    summary = _read_json(summary_path)
    _require_fields(summary, {
        "id": direction, "status": "success", "smoke": smoke, "trial": plan.trial,
        "map_name": "X", "map_seeds": [map_seed], "speed_kmh": SPAWN_SPEED_KMH,
        "requested_total_timesteps": budget, "actual_stage_timesteps": checkpoints[-1],
        "rollout_updates": len(checkpoints), "checkpoints": list(checkpoints),
        "pretrained": False, "source_model_sha256": None,
    }, summary_path)
    config_path = run / "effective_config.json"
    config = validate_run(output, arm, seed, direction, smoke)
    env = config["environment"]
    profile_sha = environment.base_selection().source_sha256
    _require_fields(config["transfer"], {"source": None, "source_model_sha256": None}, config_path)
    _require_fields(config["evaluation"], {"deterministic": True, "episodes_per_condition": 1}, config_path)
    ppo = config["ppo"]
    runtime = environment.env_description("X", (map_seed,), SPAWN_SPEED_KMH, **plan.environment_options)
    runtime["source"]["path"] = env["source"]["path"]
    if runtime != env:
        raise ValueError(f"{config_path}: saved environment differs from the evaluation environment")
    _require_fields(env["source"], {"sha256": profile_sha}, config_path)
    _require_fields(env["observation_space"], {"type": "Box"}, config_path)
    _require_fields(env["action_space"], {"type": "Box", "shape": [2], "low": [-1.0, -1.0],
                                          "high": [1.0, 1.0]}, config_path)
    _require_fields(env["host"], {"speed_reward": 0.1, "out_of_road_penalty": 200.0}, config_path)
    _require_fields(env["lookahead"], {"prediction_reward_enabled": True}, config_path)

    cases = []
    for step in evaluation_checkpoints(arm, smoke):
        ledger_path = run / "checkpoints" / f"{step:08d}.json"
        ledger = _read_json(ledger_path)
        _require_fields(ledger["update"], {"experiment_id": direction, "stage_timesteps": step,
                                          "rollout_updates": step // plan.rollout_size(smoke)}, ledger_path)
        final = step == checkpoints[-1]
        digest = ledger["model_sha256"]
        if final:
            _require_fields(summary, {"model_sha256": digest}, summary_path)
        checkpoint = run / "final.zip" if final else ledger_path.with_suffix(".zip")
        with ZipFile(checkpoint) as archive:
            model = json.loads(archive.read("data"))
        _require_fields(model, {
            "num_timesteps": step, "n_envs": ppo["num_envs"], "n_steps": ppo["n_steps"],
            "seed": seed, "batch_size": ppo["batch_size"], "n_epochs": ppo["n_epochs"],
            "lookahead_config": env["lookahead"], "route_points_spec": env["route_points"],
        }, checkpoint)
        cases.append(FollowupCase(
            direction, "X", map_seed, SPAWN_SPEED_KMH, "comparison_x" if final else "diagnostics", checkpoint, 0, 0,
            suffix="-roach" if final else f"-roach-{step:08d}", expected_sha256=digest, condition=condition,
            target_lane_number=TARGET_LANES[direction], profile_sha256=profile_sha, x_timesteps=step,
            arm=arm, rl_seed=seed, smoke=smoke, budget=budget,
        ))
    return cases, env


def _validate_result(root: Path, case: FollowupCase, result: dict, env: dict) -> None:
    plan = ARMS[case.arm]
    folder = root / "evaluation" / case.id
    path = folder / "result.json"
    _require_fields(result, {
        **case.metadata(root), "status": "success", "deterministic": True, "evaluation_seed": EVALUATION_SEED,
        "evaluation_episodes": 1, "vec_observation_normalization": False, "vec_reward_normalization": False,
        "action_space_type": "Box", "model_sha256": case.expected_sha256, "control_dt_s": env["control_dt"],
        "physics_dt_s": env["physical_dt"], "step_trace": (folder / "steps.jsonl.gz").relative_to(root).as_posix(),
    }, path)
    episode, = result["episodes"]
    reset = result["initial_observation"]
    rows = _read_step_trace(root, result)
    point_dim = PREVIEW_FEATURE_DIM * len(plan.route_point_distances_m)
    if (len(rows) != episode["episode_length"] + 1 or len(reset) != plan.observation_dim
            or episode["initial_speed_kmh"] != SPAWN_SPEED_KMH or rows[0]["speed_kmh"] != SPAWN_SPEED_KMH
            or not rows[0]["in_target_lane"] or rows[0]["route_point_observation"] != reset[-point_dim:]):
        raise ValueError(f"{path}: inconsistent trace, reset or route-point observation")
    for step, row in enumerate(rows):
        if (row["step"] != step or row["map_seed"] != case.map_seed
                or len(row["route_point_observation"]) != point_dim or "target_speed_observation" in row
                or ("reward_heading" in row) != (plan.heading_weight > 0)):
            raise ValueError(f"{path}, step {step}: observation or reward terms differ from the evaluation settings")
        details = row["speed_reward_details"]
        if (details.get("speed_reward_mode", "roach") != plan.speed_reward_mode
                or details.get("speed_reward_lambda_over", 0.0) != plan.speed_reward_lambda_over):
            raise ValueError(f"{path}, step {step}: speed reward mode differs from the experiment arm")
        if details["skip_reason"] is None:
            quality = roach_speed_quality(details["actual_speed_mps"], details["desired_speed_mps"],
                                          env["speed_reward_reference_kmh"] / 3.6,
                                          lambda_over=plan.speed_reward_lambda_over)
            if not math.isclose(row["reward_speed"], env["host"]["speed_reward"] * quality, abs_tol=1e-12):
                raise ValueError(f"{path}, step {step}: recorded speed reward differs from the configured formula")
    last = rows[-1]
    if (episode["termination_reason"] in {"success", "wrong_lane_arrival"}
            and not (last["crash"] or last["out_of_road"]) and last["reward_terminal"] != GOAL_REWARD):
        raise ValueError(f"{path}: clean arrival did not produce the +10 terminal reward")
    if case.stage == "comparison_x":
        gif = folder / "episode_0001.gif"
        if result["gif"] != gif.relative_to(root).as_posix() or not gif.is_file():
            raise ValueError(f"{path}: final evaluation GIF is missing")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--direction", choices=MAP_SEEDS, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = (args.output_root or (SMOKE_OUTPUT if args.smoke else OUTPUT)).resolve()
    root = case_root(output, args.arm, args.seed, args.direction)
    profile = root / "input_profile.toml"
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("MPLBACKEND", "Agg")
    torch.set_num_threads(1)
    environment.BASE_PROFILE = profile
    environment.base_selection.cache_clear()
    with (root / "roach" / args.direction / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cases, env = _cases(output, args.arm, args.seed, args.direction, args.smoke)
        reset = None
        for case in cases:
            result = _evaluate(case, root, record_media=case.stage == "comparison_x")
            _validate_result(root, case, result, env)
            if reset is not None and reset != result["initial_observation"]:
                raise ValueError(f"{case.id}: reset observation differs across checkpoints")
            reset = result["initial_observation"]
            episode, = result["episodes"]
            print(f"{case.id} transitions={case.x_timesteps} end={episode['termination_reason']} "
                  f"reward={result['mean_total_reward']:.3f}", flush=True)


if __name__ == "__main__":
    main()
