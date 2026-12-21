"""Train and evaluate one direction of the Round 13 PPO reconstruction."""

from __future__ import annotations

import argparse
from dataclasses import replace
import fcntl
import math
import os
from pathlib import Path

from project_paths import OUTPUT_DIR

from .heading import HEADING_MODES, heading_reward_config
from .round12_followup_train import ARMS, HIDDEN_WIDTH, profile_bytes
from .round8_settings import MAP_SEEDS, REQUESTED_TIMESTEPS
from .run_round9 import SPAWN_SPEED_KMH, TARGET_LANES, _freeze_profile


BASE_ARM = "photo15"
RL_SEED = 0
DEFAULT_SPEED_WEIGHT = 0.1
DEFAULT_START_LANE_CENTER_COEF = 0.0
PLAN = replace(ARMS[BASE_ARM], speed_reward_mode="roach_asymmetric", speed_reward_lambda_over=0.5)
TRAINING_ARMS = {None: BASE_ARM, "D": "base5"}


def _environment_options(heading_mode: str, heading_weight: float) -> dict:
    return {
        **PLAN.environment_options,
        "heading_mode": heading_mode, "heading_reward_enabled": heading_mode != "off", "heading_weight": heading_weight,
    }


def _profile(
    smoke: bool, speed_weight: float = DEFAULT_SPEED_WEIGHT, *,
    trial: str | None = None, prediction_weight: float = PLAN.prediction_weight,
    start_lane_center_coef: float = DEFAULT_START_LANE_CENTER_COEF,
    rl_seed: int = RL_SEED, photo15_h1000: bool = False,
) -> bytes:
    source = profile_bytes(BASE_ARM, rl_seed, smoke)
    if trial is not None:
        training_header, evaluation_header = b"\n[training]\n", b"\n[evaluation]\n"
        before_training, training_section = source.split(training_header, 1)
        _, evaluation = training_section.split(evaluation_header, 1)
        trial_profile = profile_bytes(TRAINING_ARMS[trial], rl_seed, smoke)
        _, trial_section = trial_profile.split(training_header, 1)
        trial_training, _ = trial_section.split(evaluation_header, 1)
        source = before_training + training_header + trial_training + evaluation_header + evaluation
    enabled = b"\nlateral_accel_reward_enabled = true\n"
    if source.count(enabled) != 1:
        raise ValueError("Expected one lateral acceleration reward switch in the Round 12 profile")
    if photo15_h1000:
        horizon = b"\nhorizon = 500\n"
        if source.count(horizon) != 1:
            raise ValueError("Expected one 500-step horizon in the Round 12 profile")
        profile = source.replace(horizon, b"\nhorizon = 1000\n")
    else:
        profile = source.replace(enabled, b"\nlateral_accel_reward_enabled = false\n")
    if prediction_weight != PLAN.prediction_weight:
        default = f"\nprediction_reward_weight = {PLAN.prediction_weight}\n".encode("ascii")
        if profile.count(default) != 1:
            raise ValueError("Expected one prediction reward weight in the Round 12 profile")
        profile = profile.replace(default, f"\nprediction_reward_weight = {prediction_weight}\n".encode("ascii"), 1)
    if speed_weight != DEFAULT_SPEED_WEIGHT:
        table = b"\n[environment.common]\n"
        if profile.count(table) != 1:
            raise ValueError("Expected one common environment table in the Round 12 profile")
        profile = profile.replace(table, table + f"speed_reward = {speed_weight}\n".encode("ascii"), 1)
    if start_lane_center_coef != DEFAULT_START_LANE_CENTER_COEF:
        original = b"\nstart_lane_center_coef = 0.25\nstart_lane_wrong_coef = 0.10\n"
        if profile.count(original) != 1:
            raise ValueError("Expected start-lane reward settings in the Round 12 profile")
        revised = f"\nstart_lane_center_coef = {start_lane_center_coef}\nstart_lane_wrong_coef = 0.0\n"
        profile = profile.replace(original, revised.encode("ascii"), 1)
    return profile


def _check_config(
    config: dict, direction: str, smoke: bool, speed_weight: float = DEFAULT_SPEED_WEIGHT, *,
    trial: str | None = None, prediction_weight: float = PLAN.prediction_weight,
    heading_mode: str = "current", heading_weight: float = PLAN.heading_weight,
    start_lane_center_coef: float = DEFAULT_START_LANE_CENTER_COEF,
    rl_seed: int = RL_SEED, photo15_h1000: bool = False,
) -> None:
    from .environment import base_selection

    selection = base_selection()
    training = selection.profile.training_config
    training_plan = ARMS[TRAINING_ARMS[trial]]
    budget = training_plan.checkpoints(smoke)[-1] if smoke else REQUESTED_TIMESTEPS
    environment = config["environment"]
    lookahead = environment["lookahead"]
    ppo = config["ppo"]
    expected_ppo = {key: training[key] for key in (
        "policy", "num_envs", "n_steps", "batch_size", "n_epochs", "learning_rate",
    )}
    expected_ppo.update(
        rl_seed=rl_seed, ppo_seed_argument=rl_seed, vec_normalize=False,
        learning_rate_schedule="constant" if trial is None else "linear_by_rollout",
        net_arch={"pi": [HIDDEN_WIDTH, HIDDEN_WIDTH], "vf": [HIDDEN_WIDTH, HIDDEN_WIDTH]},
        checkpoint_interval_transitions=training_plan.rollout_size(smoke),
    )
    if (
        config["experiment_round"] != 13 or config["base_recipe"] != f"round12_followup20/{BASE_ARM}"
        or config.get("trial") != trial or config["smoke"] != smoke
        or config["requested_total_timesteps"] != budget or config["transfer"]["source"] is not None
        or config["condition"]["id"] != direction or config["condition"]["pretrained"]
        or any(ppo[key] != value for key, value in expected_ppo.items())
        or ppo["device"].split(":")[0] != training_plan.device
        or ppo.get("learning_rate_final", ppo["learning_rate"]) != training_plan.learning_rate_final
    ):
        raise ValueError(f"{direction}: effective PPO settings differ from the Round 13 plan")
    if (
        environment["source"]["sha256"] != selection.source_sha256
        or lookahead != selection.profile.lookahead_config
        or lookahead["lateral_accel_reward_enabled"] is not photo15_h1000
        or environment["host"]["horizon"] != (1000 if photo15_h1000 else 500)
        or lookahead["prediction_reward_enabled"] is not True
        or lookahead["prediction_reward_weight"] != prediction_weight
        or tuple(lookahead["lookahead_times_s"]) != PLAN.prediction_horizons_s
        or tuple(lookahead["route_point_distances_m"]) != PLAN.route_point_distances_m
        or environment["scenario_seeds"] != [MAP_SEEDS[direction]] or environment["spawn_speed_kmh"] != SPAWN_SPEED_KMH
        or environment["observation_space"]["shape"] != [PLAN.observation_dim]
        or environment["speed_reward_mode"] != PLAN.speed_reward_mode
        or environment["speed_reward_lambda_over"] != PLAN.speed_reward_lambda_over
        or environment["host"]["speed_reward"] != speed_weight
        or environment["host"]["start_lane_center_coef"] != start_lane_center_coef
        or environment["host"]["start_lane_wrong_coef"] != 0.0
        or environment["host"]["use_lateral_reward"]
        or environment.get("heading_reward") != heading_reward_config(heading_mode, heading_weight)
    ):
        raise ValueError(f"{direction}: effective environment differs from the Round 13 plan")


def _train(
    root: Path, direction: str, smoke: bool, resume: bool, *,
    speed_weight: float = DEFAULT_SPEED_WEIGHT, trial: str | None = None,
    prediction_weight: float = PLAN.prediction_weight,
    heading_mode: str = "current", heading_weight: float = PLAN.heading_weight,
    start_lane_center_coef: float = DEFAULT_START_LANE_CENTER_COEF,
    rl_seed: int = RL_SEED, photo15_h1000: bool = False,
) -> None:
    import torch

    from .train import ROUND8_CONDITIONS, TrainingRun, _write_json

    training_plan = ARMS[TRAINING_ARMS[trial]]

    class Round13Run(TrainingRun):
        def _create_model(self, env, source):
            if source is not None:
                raise RuntimeError("Round 13 starts from a fresh policy")
            model = super()._create_model(env, source)
            if model.device.type != training_plan.device or model.rollout_buffer.device.type != training_plan.device:
                raise RuntimeError(f"The Round 13 training plan requires PPO on {training_plan.device}")
            if not self.history:
                if model.num_timesteps or model.policy.optimizer.state:
                    raise RuntimeError("Expected a fresh PPO model and optimizer")
                model.seed = self.seed
                model.set_random_seed(self.seed)
            if model.seed != self.seed:
                raise RuntimeError("PPO checkpoint seed differs from the Round 13 plan")
            return model

        def _effective(self, model, environment, source):
            config = super()._effective(model, environment, source)
            config.update(experiment_round=13, base_recipe=f"round12_followup20/{BASE_ARM}")
            config["ppo"]["ppo_seed_argument"] = model.seed
            _check_config(
                config, direction, smoke, speed_weight, trial=trial, prediction_weight=prediction_weight,
                heading_mode=heading_mode, heading_weight=heading_weight,
                start_lane_center_coef=start_lane_center_coef, rl_seed=rl_seed, photo15_h1000=photo15_h1000,
            )
            return config

        def _record(self, model):
            if not self.history:
                parameter_device = str(next(model.policy.parameters()).device)
                moments = {str(state[key].device) for state in model.policy.optimizer.state.values()
                           for key in ("exp_avg", "exp_avg_sq")}
                if torch.device(parameter_device).type != training_plan.device or moments != {parameter_device}:
                    raise RuntimeError(f"Expected policy parameters and Adam moments on {training_plan.device}")
                _write_json(self.run_dir / "training_devices.json", {
                    "policy_parameters": parameter_device,
                    "sampled_rollout_batches": str(model.rollout_buffer.device),
                    "adam_moments": sorted(moments),
                    "first_verified_transitions": int(model.num_timesteps),
                })
            super()._record(model)

    torch.set_num_threads(1)
    condition = replace(ROUND8_CONDITIONS[direction], speed_kmh=SPAWN_SPEED_KMH)
    run = Round13Run(condition, root / "roach", resume, smoke, trial=trial, hidden_width=HIDDEN_WIDTH,
                     expected_prediction_reward_weight=prediction_weight, start_lane_center_coef=start_lane_center_coef,
                     **_environment_options(heading_mode, heading_weight))
    if smoke and trial is None:
        run.n_steps = training_plan.smoke_n_steps
        run.ppo_kwargs["n_steps"] = run.n_steps
        run.rollout_size = training_plan.rollout_size(smoke)
        run.expected_rollouts = len(training_plan.checkpoints(smoke))
        run.requested = run.expected_steps = training_plan.checkpoints(smoke)[-1]
    run.run()


def _evaluate_final(
    root: Path, direction: str, smoke: bool, *, speed_weight: float = DEFAULT_SPEED_WEIGHT, trial: str | None = None,
    prediction_weight: float = PLAN.prediction_weight,
    heading_mode: str = "current", heading_weight: float = PLAN.heading_weight,
    start_lane_center_coef: float = DEFAULT_START_LANE_CENTER_COEF,
    rl_seed: int = RL_SEED, photo15_h1000: bool = False,
) -> None:
    import torch
    from stable_baselines3.common.utils import set_random_seed

    from .environment import env_description
    from .evaluate import Case, EVALUATION_SEED, _evaluate
    from .train import ROUND8_CONDITIONS, _read_json

    class Round13Case(Case):
        def make_env(self):
            # PPO.load reinstates the training seed before the environment is created.
            set_random_seed(EVALUATION_SEED)
            return super().make_env()

    torch.set_num_threads(1)
    directory = root / "roach" / direction
    config = _read_json(directory / "effective_config.json")
    _check_config(
        config, direction, smoke, speed_weight, trial=trial, prediction_weight=prediction_weight,
        heading_mode=heading_mode, heading_weight=heading_weight,
        start_lane_center_coef=start_lane_center_coef, rl_seed=rl_seed, photo15_h1000=photo15_h1000,
    )
    summary = _read_json(directory / "training_summary.json")
    checkpoints = ARMS[TRAINING_ARMS[trial]].checkpoints(smoke)
    if summary["status"] != "success" or summary.get("trial") != trial or summary["checkpoints"] != list(checkpoints):
        raise ValueError(f"{directory}: expected completed Round 13 training")
    map_seed = MAP_SEEDS[direction]
    runtime = env_description("X", (map_seed,), SPAWN_SPEED_KMH, start_lane_center_coef=start_lane_center_coef,
                              **_environment_options(heading_mode, heading_weight))
    if runtime != config["environment"]:
        raise ValueError(f"{directory}: evaluation environment differs from the saved training environment")
    case = Round13Case(
        direction, "X", map_seed, SPAWN_SPEED_KMH, "comparison_x", directory / "final.zip", 0, 0,
        suffix="-roach", expected_sha256=summary["model_sha256"],
        condition=replace(ROUND8_CONDITIONS[direction], speed_kmh=SPAWN_SPEED_KMH),
        target_lane_number=TARGET_LANES[direction], profile_sha256=runtime["source"]["sha256"],
        x_timesteps=checkpoints[-1],
    )
    result = _evaluate(case, root, record_media=True)
    episode, = result["episodes"]
    print(f"{case.id} end={episode['termination_reason']} reward={result['mean_total_reward']:.3f} "
          f"gif={root / result['gif']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--direction", choices=MAP_SEEDS, required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=RL_SEED,
                        help="PPO training seed (default: %(default)s)")
    parser.add_argument("--phase", choices=("all", "train", "evaluate"), default="all")
    recipe = parser.add_mutually_exclusive_group()
    recipe.add_argument("--trial", choices=("D",), help="Use the Round 6 trial D PPO settings on CPU")
    recipe.add_argument("--photo15-h1000", action="store_true",
                        help="Keep the photo15 lateral acceleration penalty and set a 1000-step horizon")
    parser.add_argument("--speed-weight", type=float, default=DEFAULT_SPEED_WEIGHT,
                        help="Weight of the Roach speed reward (default: %(default)s)")
    parser.add_argument("--prediction-weight", type=float, default=PLAN.prediction_weight,
                        help="Weight of the prediction reward (default: %(default)s)")
    parser.add_argument("--heading-mode", choices=HEADING_MODES, default="current",
                        help="Fixed-route heading reward (default: %(default)s)")
    parser.add_argument("--heading-weight", type=float, default=PLAN.heading_weight,
                        help="Heading reward weight in points per radian (default: %(default)s)")
    parser.add_argument("--start-lane-center-coef", type=float, default=DEFAULT_START_LANE_CENTER_COEF,
                        help="Coefficient of the start-lane centering penalty (default: %(default)s)")
    parser.add_argument("--smoke", action="store_true", help="Train two short rollouts")
    parser.add_argument("--resume", action="store_true", help="Continue from the last complete rollout")
    args = parser.parse_args()
    if not math.isfinite(args.speed_weight) or args.speed_weight < 0.0:
        parser.error("--speed-weight must be finite and non-negative")
    if not math.isfinite(args.prediction_weight) or args.prediction_weight < 0.0:
        parser.error("--prediction-weight must be finite and non-negative")
    if not math.isfinite(args.heading_weight) or args.heading_weight < 0.0:
        parser.error("--heading-weight must be finite and non-negative")
    if not math.isfinite(args.start_lane_center_coef) or args.start_lane_center_coef < 0.0:
        parser.error("--start-lane-center-coef must be finite and non-negative")

    output_name = "round13_smoke" if args.smoke else "round13"
    if args.photo15_h1000:
        output_name += "_photo15_h1000"
    if args.trial is not None:
        output_name += f"_trial_{args.trial}"
    if args.speed_weight != DEFAULT_SPEED_WEIGHT:
        output_name += f"_speed_weight_{args.speed_weight}"
    if args.prediction_weight != PLAN.prediction_weight:
        output_name += f"_prediction_weight_{args.prediction_weight}"
    if args.heading_mode != "current":
        output_name += f"_heading_{args.heading_mode}"
    if args.heading_mode != "off" and args.heading_weight != PLAN.heading_weight:
        output_name += f"_heading_weight_{args.heading_weight}"
    if args.start_lane_center_coef != DEFAULT_START_LANE_CENTER_COEF:
        output_name += f"_start_lane_center_coef_{args.start_lane_center_coef}"
    if args.seed != RL_SEED:
        output_name += f"_seed_{args.seed}"
    output = args.output_root or OUTPUT_DIR / output_name
    root = output.resolve() / args.direction
    if root.resolve() != root:
        parser.error("Run directories must stay inside the output root")
    if args.phase == "evaluate" and not (root / "input_profile.toml").is_file():
        parser.error(f"No training profile at {root / 'input_profile.toml'}")
    root.mkdir(parents=True, exist_ok=True)
    options = dict(
        speed_weight=args.speed_weight, trial=args.trial, prediction_weight=args.prediction_weight,
        start_lane_center_coef=args.start_lane_center_coef, rl_seed=args.seed, photo15_h1000=args.photo15_h1000,
    )
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        profile = _freeze_profile(root, _profile(args.smoke, **options))
        options.update(heading_mode=args.heading_mode, heading_weight=args.heading_weight)
        os.environ.update(
            SCS_TRANSFER_PROFILE=str(profile), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
            MPLBACKEND="Agg", MPLCONFIGDIR=str(root / ".mplconfig"), SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
            PYGAME_HIDE_SUPPORT_PROMPT="1",
        )
        if args.phase in {"all", "train"}:
            _train(root, args.direction, args.smoke, args.resume, **options)
        if args.phase in {"all", "evaluate"}:
            _evaluate_final(root, args.direction, args.smoke, **options)


if __name__ == "__main__":
    main()
