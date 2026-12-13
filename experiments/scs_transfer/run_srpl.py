"""Compare trial-D PPO with and without learned steps-to-cost observations on one static scene."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import tomllib

import numpy as np

from project_paths import PROJECT_ROOT

from .run_policy_a import (
    EVALUATION_SEED, HIDDEN_WIDTH, PARTICIPANT_COLLISION_KEYS, RECIPE_TRIAL_D, RECIPES, RL_SEED, SPAWN_SPEED_KMH,
    STATIC_GIF_NAME, scene_spec,
)
from .run_round9 import _freeze_profile


PLAN = RECIPES[RECIPE_TRIAL_D]
DEFAULT_ROLLOUTS = len(PLAN.checkpoints(False))


def _profile(scene: str, num_envs: int, n_steps: int, rollouts: int, device: str) -> tuple[bytes, dict]:
    from .train_sac_lag import stage_environment

    content, options = stage_environment(1, scene)
    # The historical request for 600,000 transitions runs to the end of rollout 19.
    expected = tomllib.loads(content.decode())
    changes = {"num_envs": num_envs, "n_steps": n_steps, "device": device}
    if (num_envs, n_steps, rollouts) != (PLAN.num_envs, PLAN.n_steps, DEFAULT_ROLLOUTS):
        changes["total_timesteps"] = num_envs * n_steps * rollouts
    prefix, header, body = content.partition(b"\n[training]\n")
    training, end, suffix = body.partition(b"\n[evaluation]\n")
    for key, value in changes.items():
        old = json.dumps(expected["training"][key])
        training = training.replace(f"{key} = {old}\n".encode(), f"{key} = {json.dumps(value)}\n".encode(), 1)
    expected["training"].update(changes)
    updated = prefix + header + training + end + suffix
    if tomllib.loads(updated.decode()) != expected:
        raise ValueError("Unexpected trial-D profile layout")
    return updated, options


def _train(root: Path, args: argparse.Namespace, options: dict):
    from .environment import base_selection
    from .train import Condition, TrainingRun, _sha256_file, _weights_sha256, _write_json

    class ComparisonRun(TrainingRun):
        predictor = None

        def _create_model(self, env, source):
            if source is not None or self.history:
                raise RuntimeError("Each arm must start from scratch")
            model = super()._create_model(env, None)
            shared_digest = _weights_sha256(model.policy)
            if args.arm == "srpl":
                from .srpl import SRPLVecEnv, initialize_augmented_policy

                augmented = SRPLVecEnv(env, seed=self.seed)
                self.predictor = augmented.predictor
                base_policy = model.policy
                model = super()._create_model(augmented, None)
                initialize_augmented_policy(base_policy, model.policy)
            # Match run_policy_a. Creating the extended policy must not advance the training RNG.
            model.seed = self.seed
            model.set_random_seed(self.seed)
            optimizer = model.policy.optimizer
            std = model.policy.log_std.detach().exp().cpu().tolist()
            if (model.device.type != args.device or model.rollout_buffer.device.type != args.device
                    or model.num_timesteps or optimizer.state or type(optimizer).__name__ != "Adam"
                    or std != [1.0, 1.0] or not model.policy.log_std.requires_grad):
                raise RuntimeError("Expected fresh trial-D PPO on the requested device with an empty Adam state")
            _write_json(root / "initialization.json", {
                "rl_seed": self.seed, "ppo_seed": model.seed, "timesteps": int(model.num_timesteps),
                "optimizer": type(optimizer).__name__, "optimizer_state_entries": len(optimizer.state),
                "source_model_sha256": None, "action_std": std,
                "shared_policy_sha256": shared_digest, "policy_sha256": _weights_sha256(model.policy),
                "predictor": self.predictor.stats() if self.predictor is not None else None,
            })
            return model

        def _effective(self, model, environment, source):
            config = super()._effective(model, environment, source)
            config["ppo"]["ppo_seed_argument"] = model.seed
            config["ppo"]["planned_gradient_updates_per_rollout"] = (
                math.ceil(self.rollout_size / model.batch_size) * model.n_epochs
            )
            config["evaluation"]["basis"] = "One deterministic same-scene episode with the reloaded final policy."
            config.update(
                arm=args.arm, recipe=RECIPE_TRIAL_D, policy_observation_dim=model.observation_space.shape[0],
                repo_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
                code_sha256={name: _sha256_file(Path(__file__).with_name(name)) for name in (
                    "run_srpl.py", "run_policy_a.py", "train.py", "environment.py", "policy_a_evaluate.py",
                )},
            )
            expected_dim = PLAN.observation_dim
            if self.predictor is not None:
                from .srpl import N_BINS, describe

                expected_dim += N_BINS
                config["srpl"] = describe()
                config["code_sha256"]["srpl.py"] = _sha256_file(Path(__file__).with_name("srpl.py"))
            key = PARTICIPANT_COLLISION_KEYS[args.scene]
            if (environment["observation_space"]["shape"] != [PLAN.observation_dim]
                    or config["policy_observation_dim"] != expected_dim or environment["host"][key] != 20.0
                    or not environment["host"][key.replace("_penalty", "_done")] or self.seed != RL_SEED):
                raise RuntimeError("Unexpected observation, collision or seed settings")
            return config

        def _record(self, model):
            super()._record(model)
            if self.predictor is not None:
                step = int(model.num_timesteps)
                if self.predictor.stats()["transitions"] != step:
                    raise RuntimeError("Predictor and policy transition counts disagree")
                path = self.checkpoints / f"{step:08d}.s2c.pt"
                self.predictor.save(path)
                self.history[-1].update(predictor_sha256=_sha256_file(path), predictor=self.predictor.stats())
                _write_json(self.checkpoints / f"{step:08d}.json", self.history[-1])

        def _write_summary(self, status, **extra):
            if self.predictor is not None:
                extra["predictor"] = self.predictor.stats()
                if status == "success":
                    path = root / "s2c.pt"
                    shutil.copyfile(self.checkpoints / f"{self.expected_steps:08d}.s2c.pt", path)
                    extra["predictor_sha256"] = self.history[-1]["predictor_sha256"]
            super()._write_summary(status, arm=args.arm, **extra)

    scene = scene_spec(args.scene)
    requested = base_selection().profile.training_config["total_timesteps"]
    condition = Condition(args.scene, scene.map_name, (scene.map_seed,), SPAWN_SPEED_KMH, requested)
    run = ComparisonRun(
        condition, root.parent, resume=False, smoke=False, trial=PLAN.trial, hidden_width=HIDDEN_WIDTH,
        expected_prediction_reward_weight=PLAN.prediction_weight, **options,
    )
    # TrainingRun defaults to the historical trial's rollout geometry. Apply the explicit CLI budget.
    run.n_envs, run.n_steps = args.num_envs, args.n_steps
    run.ppo_kwargs["n_steps"] = run.n_steps
    run.rollout_size = run.n_envs * run.n_steps
    run.expected_rollouts, run.expected_steps = args.rollouts, run.rollout_size * args.rollouts
    # The exclusively created directory already contains its frozen input profile.
    run.checkpoints.mkdir()
    run._write_summary("running")
    try:
        run._learn(None)
    except (Exception, KeyboardInterrupt) as error:
        run._write_summary("failed", error=f"{type(error).__name__}: {error}")
        raise
    return run


class _FrozenPolicy:
    def __init__(self, model, predictor):
        self.model = model
        self.predictor = predictor
        self.predictions = []

    def predict(self, observation, *, deterministic):
        augmented = self.predictor.augment(observation)
        self.predictions.append(augmented[len(observation):].tolist())
        return self.model.predict(augmented, deterministic=deterministic)


def _evaluate(run, options: dict) -> dict:
    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import set_random_seed

    from lookahead_learning.checkpoint import validate_lookahead_model_metadata

    from .environment import make_env
    from .policy_a_evaluate import evaluate_policy_a
    from .train import _read_json, _sha256_file, _weights_sha256

    root = run.run_dir
    config = _read_json(run.config_path)
    summary = _read_json(run.summary_path)
    expected_updates = run.expected_rollouts * config["ppo"]["planned_gradient_updates_per_rollout"]
    if (summary["status"] != "success" or summary["actual_stage_timesteps"] != run.expected_steps
            or summary["gradient_updates"] != expected_updates or summary["model_sha256"] != _sha256_file(run.final_model)):
        raise RuntimeError("PPO training budget or final model does not match the saved run")
    model = PPO.load(run.final_model, device="cpu")
    validate_lookahead_model_metadata(model, config["environment"]["lookahead"])
    if model.seed != RL_SEED or model.num_timesteps != run.expected_steps:
        raise RuntimeError("Unexpected final PPO seed or step count")
    if config["arm"] == "srpl":
        from .srpl import S2CPredictor

        path = root / "s2c.pt"
        if summary["predictor_sha256"] != _sha256_file(path):
            raise RuntimeError("Predictor digest does not match the saved run")
        predictor = S2CPredictor.load(path)
        probe = np.zeros(PLAN.observation_dim, dtype=np.float32)
        np.testing.assert_array_equal(predictor.augment(probe), run.predictor.augment(probe))
        model = _FrozenPolicy(model, predictor)
    scene = scene_spec(run.condition.id)
    set_random_seed(EVALUATION_SEED)
    started = time.perf_counter()
    gif = root / STATIC_GIF_NAME
    with closing(make_env(scene.map_name, (scene.map_seed,), SPAWN_SPEED_KMH, **options)) as env:
        result = evaluate_policy_a(model, env, seed=scene.map_seed, gif_path=gif)
    if result["initial_speed_kmh"] != SPAWN_SPEED_KMH or _sha256_file(gif) != result["gif_metadata"]["sha256"]:
        raise RuntimeError("Evaluation speed or GIF digest differs from the recorded episode")
    if isinstance(model, _FrozenPolicy):
        result.update(predictor_sha256=summary["predictor_sha256"], s2c_before_action=model.predictions)
        model = model.model
    return {
        **result, "scene_id": run.condition.id, "arm": config["arm"], "recipe": config["recipe"],
        "evaluation_rl_seed": EVALUATION_SEED, "environment": config["environment"],
        "policy_observation_dim": config["policy_observation_dim"],
        "training_config_sha256": _sha256_file(run.config_path), "model_sha256": summary["model_sha256"],
        "policy_sha256": _weights_sha256(model.policy), "actual_training_transitions": model.num_timesteps,
        "gradient_updates": summary["gradient_updates"], "training_elapsed_seconds": summary["elapsed_seconds"],
        "evaluation_elapsed_seconds": time.perf_counter() - started,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=PARTICIPANT_COLLISION_KEYS, required=True)
    parser.add_argument("--arm", choices=("ppo", "srpl"), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=PLAN.num_envs)
    parser.add_argument("--n-steps", type=int, default=PLAN.n_steps)
    parser.add_argument("--rollouts", type=int, default=DEFAULT_ROLLOUTS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=PLAN.device)
    args = parser.parse_args(argv)
    if min(args.num_envs, args.n_steps, args.rollouts) <= 0 or args.num_envs * args.n_steps < 2:
        parser.error("Budget values must be positive with at least two transitions per rollout")
    root = args.output_root.resolve() / args.arm / args.scene
    if root.resolve() != root:
        parser.error("Run directories must stay inside the output root")
    root.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg",
        MPLCONFIGDIR=str(root / ".mplconfig"), SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
        PYGAME_HIDE_SUPPORT_PROMPT="1",
    )
    content, options = _profile(args.scene, args.num_envs, args.n_steps, args.rollouts, args.device)
    profile = _freeze_profile(root, content)
    os.environ["SCS_TRANSFER_PROFILE"] = str(profile)
    import torch

    from .environment import BASE_PROFILE
    from .train import _write_json

    if BASE_PROFILE != profile:
        raise RuntimeError("Load the frozen experiment profile before importing the training environment")
    torch.set_num_threads(1)
    run = _train(root, args, options)
    result = _evaluate(run, options)
    _write_json(root / "evaluation.json", result)
    print(f"{args.arm} {args.scene} accepted={result['acceptance_passed']} "
          f"end={result['termination_reason']} evaluation={root / 'evaluation.json'}", flush=True)


if __name__ == "__main__":
    main()
