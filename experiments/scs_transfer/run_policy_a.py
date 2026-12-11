"""Train fresh PPO and evaluate it on the same scene with a fixed or Zhang reference."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict, dataclass, replace
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import time
import tomllib
from typing import TYPE_CHECKING

from configs.experiment_config import PPO_COMMON_SCALAR_KEYS
from project_paths import OUTPUT_DIR

from . import round6_settings
from . import run_round13 as round13
from .round12_followup_train import ARMS, GOAL_REWARD, HIDDEN_WIDTH, Arm
from .round8_settings import MAP_SEEDS, REQUESTED_TIMESTEPS
from .run_round9 import SPAWN_SPEED_KMH, _freeze_profile

if TYPE_CHECKING:
    from .train import Condition, TrainingRun


DEFAULT_OUTPUT = OUTPUT_DIR / "policy_a_current_lane"
RL_SEED = 0
EVALUATION_SEED = 0
RECIPE = "round13-base"
RECIPE_5S = "round13-base-5s-p002"
RECIPE_OVER1 = "round13-base-5s-p002-over1"
RECIPE_TRIAL_A = "round13-A-5s-p002"
RECIPE_TRIAL_D = "round13-D-5s-p002"
RECIPE_TRIAL_D_OVER1 = "round13-D-5s-p002-over1"
RECIPE_ZHANG = "zhang-D-5s-p002"
PLAN = round13.PLAN
_PLAN_5S = replace(
    PLAN, condition="single_5s_w002", observation_dim=310, prediction_horizons_s=(5.0,), prediction_weight=0.02,
)


def _trial_plan(trial: str) -> Arm:
    settings = round6_settings.TRIALS[trial]
    return replace(
        _PLAN_5S, trial=trial, num_envs=round6_settings.NUM_ENVS, n_steps=round6_settings.N_STEPS,
        batch_size=settings.batch_size, n_epochs=settings.n_epochs, learning_rate_final=settings.final_learning_rate,
        smoke_n_steps=ARMS["base5"].smoke_n_steps,
    )


_PLAN_TRIAL_D = _trial_plan("D")
RECIPES = {
    RECIPE: PLAN,
    RECIPE_5S: _PLAN_5S,
    RECIPE_OVER1: replace(_PLAN_5S, speed_reward_lambda_over=1.0),
    RECIPE_TRIAL_A: _trial_plan("A"),
    RECIPE_TRIAL_D: _PLAN_TRIAL_D,
    RECIPE_TRIAL_D_OVER1: replace(_PLAN_TRIAL_D, speed_reward_lambda_over=1.0),
    RECIPE_ZHANG: _PLAN_TRIAL_D,
}


def environment_options(recipe: str = RECIPE) -> dict:
    return {
        **RECIPES[recipe].environment_options, "progress_reward_mode": "current_lane", "use_lateral_reward": True,
        **({"avoidance_reference": "zhang"} if recipe == RECIPE_ZHANG else {}),
    }


ENVIRONMENT_OPTIONS = environment_options()


@dataclass(frozen=True)
class Scene:
    map_name: str
    map_seed: int
    participant_scene: str | None = None


STATIC_MAPS = ("S", "SSS")
DEFAULT_STATIC_MAP = STATIC_MAPS[0]
STATIC_GIF_NAME = "episode.gif"

SCENES = {
    **{f"C-{seed}": Scene("C", seed) for seed in (1, 5, 10)},
    **{direction: Scene("X", seed) for direction, seed in MAP_SEEDS.items()},
    **{scene: Scene(DEFAULT_STATIC_MAP, 0, scene) for scene in ("01", "02", "07")},
}

PARTICIPANT_COLLISION_KEYS = {
    "01": "crash_vehicle_penalty",
    "02": "crash_human_penalty",
    "07": "crash_vehicle_penalty",
}


def scene_spec(scene_id: str, static_map: str = DEFAULT_STATIC_MAP) -> Scene:
    scene = SCENES[scene_id]
    if scene.participant_scene is None:
        return scene
    if static_map not in STATIC_MAPS:
        raise ValueError(f"{scene_id}: expected a static map from {STATIC_MAPS}, got {static_map}")
    return replace(scene, map_name=static_map)


def default_output(recipe: str = RECIPE) -> Path:
    return {
        RECIPE: DEFAULT_OUTPUT,
        RECIPE_5S: OUTPUT_DIR / "policy_a_current_lane_5s_p002",
        RECIPE_OVER1: OUTPUT_DIR / "policy_a_current_lane_5s_p002_over1",
        RECIPE_TRIAL_A: OUTPUT_DIR / "policy_a_current_lane_5s_p002_A",
        RECIPE_TRIAL_D: OUTPUT_DIR / "policy_a_current_lane_5s_p002_D",
        RECIPE_TRIAL_D_OVER1: OUTPUT_DIR / "policy_a_current_lane_5s_p002_D_over1",
        RECIPE_ZHANG: OUTPUT_DIR / "policy_b_zhang",
    }[recipe]


def _update_common_environment(profile: bytes, updates: dict, *, additions: dict | None = None) -> bytes:
    """Edit the generated TOML while preserving the frozen profile's bytes elsewhere."""
    additions = additions or {}
    sections = list(re.finditer(rb"(?m)^\[environment\.common\]\n", profile))
    if len(sections) != 1:
        raise ValueError("Expected one [environment.common] section in the Round 13 profile")
    section, = sections
    before, tail = profile[:section.start()], profile[section.end():]
    common, *following = re.split(rb"(?m)(?=^[ \t]*\[)", tail, maxsplit=1)
    for key, value in updates.items():
        assignment = rb"(?m)^([ \t]*" + key.encode("ascii") + rb"[ \t]*=[ \t]*)[^#\r\n]*?([ \t]*(?:#[^\r\n]*)?)$"
        literal = json.dumps(value).encode("ascii")
        common, count = re.subn(assignment, rb"\g<1>" + literal + rb"\g<2>", common)
        if count != 1:
            raise ValueError(f"Expected one assignment for [environment.common].{key} in the Round 13 profile")

    expected = tomllib.loads(profile.decode("utf-8"))
    environment = expected["environment"]
    duplicates = additions.keys() & environment["common"].keys()
    if duplicates:
        raise ValueError(f"[environment.common] already defines settings to add: {', '.join(sorted(duplicates))}")
    settings = {**updates, **additions}
    for stage in ("train", "evaluation"):
        overrides = settings.keys() & environment.get(stage, {}).keys()
        if overrides:
            raise ValueError(f"[environment.{stage}] overrides common settings: {', '.join(sorted(overrides))}")
    environment["common"].update(settings)
    added = "".join(f"{key} = {json.dumps(value)}\n" for key, value in additions.items()).encode("ascii")
    result = before + section.group() + added + common + b"".join(following)
    if tomllib.loads(result.decode("utf-8")) != expected:
        raise ValueError("Participant settings must update only [environment.common]")
    return result


def _profile(
    smoke: bool, recipe: str = RECIPE, *,
    participant_scene: str | None = None, participant_collision_penalty: float | None = None,
) -> bytes:
    plan = RECIPES[recipe]
    profile = round13._profile(smoke, rl_seed=RL_SEED, prediction_weight=plan.prediction_weight)
    if plan.prediction_horizons_s == (5.0,):
        timings = f"\nlookahead_times_s = {list(PLAN.prediction_horizons_s)}\n".encode("ascii")
        if profile.count(timings) != 1:
            raise ValueError("Expected one list of prediction times in the Round 13 profile")
        profile = profile.replace(timings, b"\n", 1)
    if plan.trial is not None:
        before, training_header, rest = profile.partition(b"\n[training]\n")
        training, evaluation_header, evaluation = rest.partition(b"\n[evaluation]\n")
        if not training_header or not evaluation_header:
            raise ValueError("Expected training and evaluation sections in the Round 13 profile")
        updates = {
            "num_envs": plan.num_envs,
            "n_steps": plan.smoke_n_steps if smoke else plan.n_steps,
            "total_timesteps": plan.checkpoints(smoke)[-1] if smoke else REQUESTED_TIMESTEPS,
            "batch_size": plan.batch_size,
            "n_epochs": plan.n_epochs,
        }
        for key, value in updates.items():
            pattern = f"^{key} = [0-9]+$".encode("ascii")
            training, count = re.subn(pattern, f"{key} = {value}".encode("ascii"), training, flags=re.MULTILINE)
            if count != 1:
                raise ValueError(f"Expected one training setting for {key} in the Round 13 profile")
        profile = before + training_header + training + evaluation_header + evaluation
    previous = (
        b"# MetaDrive's built-in lateral reward follows the dynamically localized lane,\n"
        b"# so this task uses the project-local reset-lane target reward instead.\n"
        b"use_lateral_reward = false\n"
    )
    if profile.count(previous) != 1:
        raise ValueError("Expected the archived current-lane lateral reward setting in the Round 13 profile")
    profile = profile.replace(
        previous, b"# Scale progress by the lateral offset from the current lane center.\nuse_lateral_reward = true\n",
    )
    if participant_scene in PARTICIPANT_COLLISION_KEYS:
        profile = _update_common_environment(profile, {"out_of_road_penalty": 5.0, "start_lane_objective": "off"})
    if participant_collision_penalty is not None:
        if participant_scene not in PARTICIPANT_COLLISION_KEYS:
            raise ValueError("A participant collision penalty requires scene 01, 02 or 07")
        if not math.isfinite(participant_collision_penalty) or participant_collision_penalty <= 0:
            raise ValueError("The participant collision penalty must be positive and finite")
        key = PARTICIPANT_COLLISION_KEYS[participant_scene]
        common = b"\n[environment.common]\n"
        if profile.count(common) != 1:
            raise ValueError("Expected one common environment section in the Round 13 profile")
        settings = f"{key} = {float(participant_collision_penalty)!r}\n".encode("ascii")
        profile = profile.replace(common, common + settings, 1)
    return profile


def run_directory(output: Path, scene_id: str, smoke: bool, recipe: str = RECIPE) -> Path:
    return output.resolve() / ("smoke" if smoke else "full") / recipe / scene_id


def _check_config(config: dict, condition: Condition, smoke: bool, profile_sha256: str, recipe: str = RECIPE) -> None:
    from .environment import base_selection

    scene = scene_spec(condition.id, condition.map_name)
    plan = RECIPES[recipe]
    profile = base_selection().profile
    training = profile.training_config
    expected_ppo = {key: training[key] for key in (*PPO_COMMON_SCALAR_KEYS, "policy", "num_envs", "n_steps")}
    schedule = "linear_by_rollout" if plan.learning_rate_final != training["learning_rate"] else "constant"
    expected_ppo.update(
        rl_seed=RL_SEED, ppo_seed_argument=RL_SEED, vec_normalize=False,
        learning_rate_schedule=schedule,
        net_arch={"pi": [HIDDEN_WIDTH, HIDDEN_WIDTH], "vf": [HIDDEN_WIDTH, HIDDEN_WIDTH]},
        checkpoint_interval_transitions=plan.rollout_size(smoke),
    )
    if plan.trial is not None:
        expected_ppo.update(
            planned_rollouts=len(plan.checkpoints(smoke)),
            planned_gradient_updates_per_rollout=plan.rollout_size(smoke) // plan.batch_size * plan.n_epochs,
        )
    ppo = config["ppo"]
    if (
        config["recipe"] != recipe
        or config["condition"] != {**asdict(condition), "map_seeds": [scene.map_seed]}
        or config["smoke"] is not smoke or config.get("trial") != plan.trial
        or config["requested_total_timesteps"] != training["total_timesteps"]
        or config["transfer"]["source"] is not None or config["transfer"]["source_model_sha256"] is not None
        or ppo["device"].split(":")[0] != plan.device
        or ppo.get("learning_rate_final", ppo["learning_rate"]) != plan.learning_rate_final
        or any(ppo[key] != value for key, value in expected_ppo.items())
    ):
        raise ValueError(f"{condition.id}: effective PPO settings differ from the {recipe} plan")

    environment = config["environment"]
    host = environment["host"]
    penalty_key = PARTICIPANT_COLLISION_KEYS.get(condition.id)
    if penalty_key is not None and penalty_key in profile.train_env_config and (
        host.get(penalty_key) != profile.train_env_config[penalty_key]
        or host.get(penalty_key.removesuffix("_penalty") + "_done") is not True
    ):
        raise ValueError(f"{condition.id}: effective participant collision penalty differs from the profile")
    if (
        environment["source"]["sha256"] != profile_sha256 or environment["lookahead"] != profile.lookahead_config
        or environment["map_name"] != scene.map_name or environment["scenario_seeds"] != [scene.map_seed]
        or environment.get("participant_scene") != scene.participant_scene
        or environment.get("avoidance_reference") != environment_options(recipe).get("avoidance_reference")
        or environment["spawn_speed_kmh"] != SPAWN_SPEED_KMH
        or environment["observation_space"]["shape"] != [plan.observation_dim]
        or environment["heading_reward"] != {"enabled": True, "weight": plan.heading_weight}
        or environment["speed_reward_mode"] != plan.speed_reward_mode
        or environment.get("speed_reward_lambda_over", 0.0) != plan.speed_reward_lambda_over
        or not current_lane_progress(environment)
        or environment["arrival_reward_mode"] != "metadrive" or host["success_reward"] != GOAL_REWARD
    ):
        raise ValueError(f"{condition.id}: effective environment differs from the {recipe} plan")


def current_lane_progress(environment: dict) -> bool:
    return (
        environment.get("progress_reward_mode") == "current_lane"
        and environment.get("use_lateral_reward") is True
        and environment["host"].get("use_lateral_reward") is True
    )


def _train(
    run_root: Path, condition: Condition, smoke: bool, resume: bool, profile_sha256: str, options: dict,
    recipe: str = RECIPE, *, evaluate_only: bool = False,
) -> TrainingRun:
    from .train import TrainingRun, _read_json, _weights_sha256, _write_json

    plan = RECIPES[recipe]

    class PolicyARun(TrainingRun):
        def _create_model(self, env, source):
            if source is not None:
                raise RuntimeError("These scene-specific runs require independent initialization")
            model = super()._create_model(env, source)
            if model.device.type != plan.device or model.rollout_buffer.device.type != plan.device:
                raise RuntimeError(f"{recipe} requires PPO and its rollout buffer on {plan.device}, got {model.device}")
            if self.history:
                if model.seed != RL_SEED:
                    raise RuntimeError("PPO checkpoint seed differs from the run plan")
                return model

            # TrainingRun seeds the global RNGs before allocating the policy.
            # Persist the seed in the new SB3 model, as in the Round 12 follow-up.
            model.seed = self.seed
            model.set_random_seed(self.seed)
            optimizer = model.policy.optimizer
            std = model.policy.log_std.detach().exp().cpu().tolist()
            if (
                model.num_timesteps != 0 or optimizer.state or type(optimizer).__name__ != "Adam"
                or std != [1.0, 1.0] or not model.policy.log_std.requires_grad
            ):
                raise RuntimeError("Expected fresh PPO with empty Adam state and trainable unit action deviations")
            receipt = {
                "rl_seed": self.seed,
                "ppo_seed": model.seed,
                "timesteps": int(model.num_timesteps),
                "optimizer": type(optimizer).__name__,
                "optimizer_state_entries": len(optimizer.state),
                "source_model_sha256": None,
                "policy_sha256": _weights_sha256(model.policy),
                "action_std": std,
            }
            path = self.run_dir / "initialization.json"
            if path.exists() and _read_json(path) != receipt:
                raise ValueError(f"{path}: initialization differs from the previous attempt")
            _write_json(path, receipt)
            return model

        def _effective(self, model, environment, source):
            config = super()._effective(model, environment, source)
            config["recipe"] = recipe
            config["ppo"]["ppo_seed_argument"] = model.seed
            config["condition"]["map_seeds"] = list(self.condition.map_seeds)
            config["evaluation"]["basis"] = "One deterministic episode in the same scene with the final policy."
            _check_config(config, condition, smoke, profile_sha256, recipe)
            return config

    run = PolicyARun(
        condition, run_root / "training", resume, smoke, trial=plan.trial, hidden_width=HIDDEN_WIDTH,
        expected_prediction_reward_weight=plan.prediction_weight, **options,
    )
    if smoke and plan.trial is None:
        # Use the same two-rollout CUDA smoke configuration as run_round13.
        run.n_steps = plan.smoke_n_steps
        run.ppo_kwargs["n_steps"] = run.n_steps
        run.rollout_size = plan.rollout_size(smoke)
        run.expected_rollouts = len(plan.checkpoints(smoke))
        run.requested = run.expected_steps = plan.checkpoints(smoke)[-1]
    if run.rollout_size != plan.rollout_size(smoke) or run.expected_steps != plan.checkpoints(smoke)[-1]:
        raise ValueError(f"{condition.id}: training rollout budget differs from the {recipe} plan")
    if run.config_path.exists():
        _check_config(_read_json(run.config_path), condition, smoke, profile_sha256, recipe)
    if not evaluate_only:
        run.run()
    return run


def _evaluate(
    run: TrainingRun, smoke: bool, profile_sha256: str, options: dict, recipe: str = RECIPE, *,
    gif_path: Path | None = None,
) -> dict:
    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import set_random_seed

    from lookahead_learning.checkpoint import validate_lookahead_model_metadata

    from .environment import env_description, make_env
    from .policy_a_evaluate import evaluate_policy_a
    from .train import _read_json, _sha256_file

    condition = run.condition
    scene = scene_spec(condition.id, condition.map_name)
    plan = RECIPES[recipe]
    checkpoints = list(plan.checkpoints(smoke))
    config = _read_json(run.config_path)
    _check_config(config, condition, smoke, profile_sha256, recipe)
    summary = _read_json(run.summary_path)
    if (
        summary["status"] != "success" or summary["id"] != condition.id
        or summary["map_name"] != scene.map_name or summary["map_seeds"] != [scene.map_seed]
        or summary["smoke"] is not smoke or summary.get("trial") != plan.trial
        or summary["actual_stage_timesteps"] != checkpoints[-1] or summary["checkpoints"] != checkpoints
        or summary["source_model_sha256"] is not None or summary["model_sha256"] != _sha256_file(run.final_model)
    ):
        raise ValueError(f"{run.run_dir}: expected the completed final model for this scene")
    initialization = _read_json(run.run_dir / "initialization.json")
    if (
        initialization["timesteps"] != 0 or initialization["optimizer_state_entries"] != 0
        or initialization["source_model_sha256"] is not None or initialization["ppo_seed"] != RL_SEED
    ):
        raise ValueError(f"{run.run_dir}: expected fresh PPO initialization for this scene")

    environment_args = (scene.map_name, (scene.map_seed,), SPAWN_SPEED_KMH)
    evaluation_config = env_description(*environment_args, **options)
    saved_environment = config["environment"]
    # A copied run can have a different profile location. The digest and every
    # effective field still have to match.
    evaluation_source = {**evaluation_config["source"], "path": saved_environment["source"]["path"]}
    if {**evaluation_config, "source": evaluation_source} != saved_environment:
        raise ValueError(f"{run.run_dir}: effective evaluation and training environments differ")

    model = PPO.load(run.final_model, device="cpu")
    validate_lookahead_model_metadata(model, evaluation_config["lookahead"])
    if model.seed != RL_SEED or model.num_timesteps != checkpoints[-1]:
        raise ValueError(f"{run.final_model}: model seed or transition count differs from the run plan")
    # PPO.load seeds the global RNGs. Set the evaluation seed after loading.
    set_random_seed(EVALUATION_SEED)
    started_at = time.perf_counter()
    with closing(make_env(*environment_args, **options)) as env:
        if model.observation_space != env.observation_space or model.action_space != env.action_space:
            raise ValueError(f"{run.final_model}: model and evaluation environment use different spaces")
        result = evaluate_policy_a(model, env, seed=scene.map_seed, gif_path=gif_path)
    return {
        **result,
        **asdict(scene),
        "scene_id": condition.id,
        "recipe": recipe,
        "smoke": smoke,
        "evaluation_rl_seed": EVALUATION_SEED,
        "environment": saved_environment,
        "training_config_sha256": _sha256_file(run.config_path),
        "model_sha256": summary["model_sha256"],
        "actual_training_transitions": checkpoints[-1],
        "training_elapsed_seconds": summary["elapsed_seconds"],
        "evaluation_elapsed_seconds": time.perf_counter() - started_at,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--recipe", choices=RECIPES, default=RECIPE)
    parser.add_argument("--output-root", type=Path, help="Output root (default depends on recipe)")
    parser.add_argument(
        "--participant-collision-penalty", type=float,
        help="Positive magnitude of the terminal collision penalty for the participant in scene 01, 02 or 07",
    )
    parser.add_argument("--smoke", action="store_true", help="Train two short rollouts, then evaluate one full episode")
    parser.add_argument("--resume", action="store_true", help="Reuse checkpoints from the same saved run")
    parser.add_argument("--static-map", choices=STATIC_MAPS,
                        help=f"Map for scenes 01, 02, and 07 (default: {DEFAULT_STATIC_MAP})")
    parser.add_argument("--evaluate-only", action="store_true", help="Evaluate a completed run without training")
    args = parser.parse_args()
    scene = scene_spec(args.scene, args.static_map or DEFAULT_STATIC_MAP)
    if args.recipe == RECIPE_ZHANG and scene.participant_scene is None:
        parser.error(f"{RECIPE_ZHANG} requires a static participant scene (01, 02 or 07)")
    if args.static_map is not None and scene.participant_scene is None:
        parser.error("--static-map requires a static participant scene")
    try:
        profile_content = _profile(
            args.smoke, args.recipe,
            participant_scene=scene.participant_scene,
            participant_collision_penalty=args.participant_collision_penalty,
        )
    except ValueError as error:
        parser.error(str(error))
    output_root = args.output_root
    if output_root is None:
        output_root = default_output(args.recipe)
        if args.recipe == RECIPE_ZHANG or (scene.participant_scene is not None and scene.map_name == DEFAULT_STATIC_MAP):
            output_root /= f"static_{scene.map_name.lower()}"
        if args.participant_collision_penalty is not None:
            output_root /= f"participant_collision_penalty_{args.participant_collision_penalty!r}"
    root = run_directory(output_root, args.scene, args.smoke, args.recipe)
    if root.resolve() != root:
        parser.error("Run directories must stay inside the output root")
    path = root / "run_plan.json"
    if args.evaluate_only and not path.is_file():
        parser.error(f"--evaluate-only requires a saved run: {path}")
    root.mkdir(parents=True, exist_ok=True)
    profile_sha256 = sha256(profile_content).hexdigest()
    plan = RECIPES[args.recipe]
    options = {**environment_options(args.recipe), "participant_scene": scene.participant_scene}
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        profile = _freeze_profile(root, profile_content)
        os.environ.update(
            SCS_TRANSFER_PROFILE=str(profile), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
            MPLBACKEND="Agg", MPLCONFIGDIR=str(root / ".mplconfig"), SDL_VIDEODRIVER="dummy",
            SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1",
        )
        import torch

        from .environment import BASE_PROFILE
        from .train import Condition, _read_json, _write_json

        if BASE_PROFILE != profile:
            raise RuntimeError("Load the frozen experiment profile before importing the training environment")
        torch.set_num_threads(1)
        contract = {
            **asdict(scene), "scene_id": args.scene, "recipe": args.recipe, "smoke": args.smoke,
            "rl_seed": RL_SEED, "spawn_speed_kmh": SPAWN_SPEED_KMH, "profile_sha256": profile_sha256,
            "checkpoints": list(plan.checkpoints(args.smoke)), "environment_options": options,
        }
        if path.exists() and _read_json(path) != contract:
            raise ValueError(f"{path}: saved plan differs from the requested run. Select the original settings or a new --output-root.")
        if not path.exists():
            _write_json(path, contract)

        condition = Condition(args.scene, scene.map_name, (scene.map_seed,), SPAWN_SPEED_KMH, REQUESTED_TIMESTEPS)
        run = _train(root, condition, args.smoke, args.resume, profile_sha256, options, args.recipe,
                     evaluate_only=args.evaluate_only)
        gif_path = root / STATIC_GIF_NAME if scene.participant_scene is not None else None
        result = _evaluate(run, args.smoke, profile_sha256, options, args.recipe, gif_path=gif_path)
        evaluation_path = root / "evaluation.json"
        _write_json(evaluation_path, result)
        print(f"{args.scene} passed={result['passed']} goal={result['goal_reached']} "
              f"end={result['termination_reason']} evaluation={evaluation_path}", flush=True)


if __name__ == "__main__":
    main()
