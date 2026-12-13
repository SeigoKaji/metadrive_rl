"""Train one fresh TD3 policy with generated training placements and fixed evaluation."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import fcntl
from importlib import import_module
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import time

from project_paths import PROJECT_ROOT
from .run_sr_crpo import SCENES, EVALUATION_SEED


METHODS = {
    "curricuvlm": {
        "label": "CurricuVLM", "steps": 1_000_000, "learning_rate": 3e-4, "learning_starts": 10_000,
        "batch_size": 256, "net_arch": [256, 256], "exploration_sigma": 0.1,
        "sources": ["https://github.com/zihaosheng/CurricuVLM/blob/main/gpt_RLtrain.py",
                    "https://github.com/zihaosheng/CurricuVLM/blob/main/saferl_algo/TD3.py"],
        "environment": "WaymoEnv, horizon 50, no_static_vehicles=True, lidar 30 rays / 50 m, "
                       "3 surrounding vehicles, 30 side rays, 12 lane-line rays, crash_vehicle_done=True in test.",
    },
    "scene_streamer": {
        "label": "SceneStreamer", "steps": 2_000_000, "learning_rate": 1e-4, "learning_starts": 200,
        "batch_size": 1024, "net_arch": [400, 300], "exploration_sigma": None,
        "sources": ["https://openreview.net/pdf?id=IWt4ERrdYp#page=28",
                    "https://github.com/VAIL-UCLA/SceneStreamer/blob/main/scenestreamer/rl/entrypoints.py"],
        "environment": "ScenarioEnv, 161 observations, 100-step paper horizon, GT trajectory progress, "
                       "no_static_vehicles=True in the official runner, crash_vehicle_done=False in evaluation.",
    },
}


def _versions(method: str) -> dict:
    from train import _runtime_versions, _sha256_file

    directory = Path(__file__).parent
    sources = [directory / name for name in (
        "run_static_td3.py", "static_td3.py", "run_sr_crpo.py", "sr_crpo_env.py", "environment.py",
        "geometry.py", "static_pedestrian.py", "policy_a_evaluate.py", "policy_a_visuals.py",
    )]
    sources.extend(directory.glob(f"{method}*.py"))
    sources.append(PROJECT_ROOT / "lead_vehicle_env.py")
    return {
        "repo_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "code_sha256": {str(path.relative_to(PROJECT_ROOT)): _sha256_file(path) for path in sources},
        "runtime_versions": _runtime_versions(),
    }


def _evaluate_checkpoint(directory: Path, metadata: dict, gif_lock: Path) -> dict:
    """This worker never constructs a generator or inherits a live simulator."""
    import numpy as np
    from stable_baselines3 import TD3
    from stable_baselines3.common.utils import set_random_seed

    from evaluation_results import _json_value, _write_json
    from train import _sha256_file
    from .sr_crpo_env import _StaticSafeEnv, evaluate
    from .static_td3 import FIXED, ORIGIN, TOLERANCE

    started = time.monotonic()
    scene = metadata["scene_id"]
    model = directory / "model.zip"
    gif = directory / "episode.gif"
    if _sha256_file(model) != metadata["model_sha256"]:
        raise RuntimeError("Checkpoint digest mismatch")
    policy = TD3.load(model, device="cpu")
    if (policy.device.type != "cpu" or policy.seed != metadata["rl_seed"]
            or policy.num_timesteps != metadata["actual_training_transitions"]
            or policy._n_updates != metadata["critic_updates"]):
        raise RuntimeError("Checkpoint seed or training progress mismatch")

    def drive(record: bool) -> dict:
        set_random_seed(EVALUATION_SEED)
        # Only the title in the GIF is method-specific. Preserve the shared evaluator.
        previous = _StaticSafeEnv.evaluation_label
        try:
            _StaticSafeEnv.evaluation_label = METHODS[metadata["method"]]["label"] + " / TD3"
            return evaluate(policy, scene, gif_path=gif if record else None)
        finally:
            _StaticSafeEnv.evaluation_label = previous

    result = None if metadata["final"] else drive(False)
    if result is None or result["acceptance_passed"]:
        with gif_lock.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            recorded = drive(True)
        if result is not None and (not recorded["acceptance_passed"]
                                   or _json_value(recorded["step_trace"]) != _json_value(result["step_trace"])):
            raise RuntimeError("Recording changed the accepted trajectory")
        result = recorded
        if _sha256_file(gif) != result["gif_metadata"]["sha256"]:
            raise RuntimeError("GIF digest mismatch")
    if (result["participant_scene"] != scene or result["map_seed"] != 0 or result["initial_speed_kmh"] != 0
            or not result["deterministic"] or len(result["step_trace"]) != result["episode_length"] + 1
            or len(result["participants"]) != len(FIXED[scene])):
        raise RuntimeError("Unexpected evaluation scene, initial state or trajectory")
    for actor, (x, y) in zip(result["participants"], FIXED[scene], strict=True):
        center = (actor["rear_s_m"] + actor["front_s_m"]) / 2
        if (actor["distance_from_spawn_m"] != x or abs(center - ORIGIN[0] - x) > TOLERANCE
                or actor["lane_index"][2] != int(y < 0)
                or (scene == "02" and not np.allclose(actor["position_xy_m"], np.add(ORIGIN, [x, y]),
                                                       atol=TOLERANCE, rtol=0))):
            raise RuntimeError("Fixed evaluation placement mismatch")
    result.update(**metadata, evaluation_rl_seed=EVALUATION_SEED, evaluation_elapsed_seconds=time.monotonic() - started)
    _write_json(directory / "evaluation.json", result)
    return {
        **{key: result[key] for key in (
            "episode_length", "total_reward", "total_cost", "termination_reason", "goal_reached", "ever_contact",
            "out_of_road", "passed_all_participants", "acceptance_passed", "evaluation_elapsed_seconds",
        )},
        "pass_steps": [actor["pass_step"] for actor in result["participants"]],
        "gif_sha256": result.get("gif_metadata", {}).get("sha256"),
    }


def _build_generator(root, args):
    from .static_td3 import isolated_rng

    output = root / "generator"
    output.mkdir()
    with isolated_rng():
        module = import_module(f".{args.method}", __package__)
        options = {"learning_starts": args.learning_starts} if args.method == "curricuvlm" else {}
        return module.build_generator(scene=args.scene, seed=args.seed, steps=args.steps,
                                      assets=args.assets.resolve(), output_dir=output, **options)


def _train(root: Path, args: argparse.Namespace) -> None:
    from stable_baselines3 import TD3
    from stable_baselines3.common.utils import set_random_seed
    import torch

    from evaluation_results import _write_json, _write_jsonl_record
    from train import _sha256_file
    from .sr_crpo_env import env_description
    from .static_td3 import ExplorationNoise, FIXED, ORIGIN, TrainingEnv, learner_stats

    reference = METHODS[args.method]
    sigma = reference["exploration_sigma"]
    td3 = {
        "learning_rate": reference["learning_rate"], "learning_starts": args.learning_starts,
        "batch_size": args.batch_size, "buffer_size": args.buffer_size,
        "policy_kwargs": {"net_arch": reference["net_arch"]},
        "tau": 0.005, "gamma": 0.99, "train_freq": args.train_freq, "gradient_steps": args.gradient_steps,
        "policy_delay": 2, "target_policy_noise": 0.2, "target_noise_clip": 0.5,
    }
    summary = {
        "status": "running", "method": args.method, "scene_id": args.scene, "rl_seed": args.seed,
        "planned_transitions": args.steps, "epochs_completed": 0, "actual_training_transitions": 0,
        "accepted_intermediate_steps": [],
    }
    gif_lock = args.gif_lock or args.output_root.resolve() / ".static_td3_gif.lock"
    started = time.monotonic()
    summary_path = root / "training_summary.json"
    _write_json(summary_path, summary)
    try:
        # Fork before generator initialization, learner allocation and simulator startup.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("fork")) as evaluator:
            environment = evaluator.submit(env_description, args.scene).result()
            if args.device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("The requested CUDA training device is unavailable")
            set_random_seed(args.seed)
            noise = ExplorationNoise(sigma, args.learning_starts) if sigma else None
            with (
                closing(_build_generator(root, args)) as generator,
                (root / "history.jsonl").open("x", encoding="utf-8") as history,
                (root / "placements.jsonl").open("x", encoding="utf-8") as placements,
                (root / "training_episodes.jsonl").open("x", encoding="utf-8") as episodes,
                closing(TrainingEnv(args.scene, generator=generator, steps=args.steps, noise=noise,
                                    placements=placements, episodes=episodes)) as env,
            ):
                if (list(env.observation_space.shape) != environment["observation_space"]["shape"]
                        or list(env.action_space.shape) != environment["action_space"]["shape"]):
                    raise RuntimeError("Training and evaluation spaces differ")
                config = {
                    **_versions(args.method), "algorithm": "TD3", "method": args.method,
                    "scene_id": args.scene, "rl_seed": args.seed, "reference": reference,
                    "adaptations": [
                        "One independent SB3 TD3 policy on map S, with native SafeMetaDrive observation and reward.",
                        "Replace the original no_static_vehicles=True filter with static participants. "
                        "Only training varies their placement.",
                        "Both phases use 259 observations, 240 lidar rays at 50 m, no separate surrounding-vehicle "
                        "features, no side or lane-line rays, and a 1000-step horizon.",
                        "The map S goal zone begins about 111 m from spawn. Log its position at reset. "
                        "Vehicle impact alone does not stop a drive. Pedestrian impact ends it. "
                        "Any contact disqualifies the evaluation even if the vehicle reaches the goal.",
                        ("Use SB3 for TD3. The source WaymoEnv uses a 50-step horizon, 30 lidar rays, "
                         "3 surrounding vehicles, 30 side rays and 12 lane-line rays." if args.method == "curricuvlm"
                         else "Use the SB3 default MLP and current-lane progress on S without a WOMD trajectory."),
                        "The run budget, replay capacity and evaluation interval are local settings.",
                    ],
                    "training": {"total_transitions": args.steps, "num_envs": 1, "device": args.device,
                                 "cuda_device": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                                 "torch_threads": torch.get_num_threads(), "origin_xy_m": ORIGIN,
                                 "coordinates": "initial ego frame, x forward and y left in meters"},
                    "evaluation": {"deterministic": True, "seed": EVALUATION_SEED, "map_seed": 0, "device": "cpu",
                                   "every_steps": args.eval_every, "episodes": 1, "separate_process": True,
                                   "positions": FIXED[args.scene], "gif": "accepted and final"},
                    "td3": {**td3, "policy": "MlpPolicy", "exploration_sigma": sigma,
                            "warmup": "uniform random actions", "optimizer": "Adam"},
                    "generator": generator.description(), "environment": environment,
                }
                if torch.get_num_threads() != 1:
                    raise RuntimeError("TD3 requires a single CPU thread")
                _write_json(root / "effective_config.json", config)
                summary["training_config_sha256"] = _sha256_file(root / "effective_config.json")
                learner = TD3("MlpPolicy", env, seed=args.seed, device=args.device, action_noise=noise, **td3)
                if learner.device.type != args.device:
                    raise RuntimeError("The training device differs from the requested device")
                initial = learner_stats(learner)
                counters = ("num_timesteps", "actor_updates", "critic_updates", "replay_size",
                            "actor_optimizer_state_entries", "critic_optimizer_state_entries")
                if any(initial[key] for key in counters):
                    raise RuntimeError("Expected a fresh learner at transition zero")
                _write_json(root / "initialization.json", {
                    "rl_seed": args.seed, "source_model_sha256": None, **initial,
                })
                # Re-enter learn only at exact rollout boundaries. No simulator, optimizer or replay reset.
                while learner.num_timesteps < args.steps:
                    remaining = args.steps - learner.num_timesteps
                    count = min(remaining, args.eval_every)
                    expected = learner.num_timesteps + count
                    before = time.monotonic()
                    learner.learn(count, reset_num_timesteps=False, log_interval=None)
                    duration = time.monotonic() - before
                    stats = learner_stats(learner)
                    step = stats["num_timesteps"]
                    updates = max(0, step // args.train_freq - args.learning_starts // args.train_freq)
                    if (step != expected or env.transitions != step
                            or stats["replay_size"] != min(step, args.buffer_size)
                            or stats["critic_updates"] != updates * args.gradient_steps):
                        raise RuntimeError("Training steps, replay occupancy or gradient updates disagree")
                    epoch = summary["epochs_completed"] + 1
                    summary.update(epochs_completed=epoch, actual_training_transitions=step, learner=stats,
                                   **env.generation_stats())
                    checkpoint = root / "checkpoints" / f"{step:08d}"
                    checkpoint.mkdir(parents=True)
                    model = checkpoint / "model.zip"
                    learner.save(model)
                    record = {
                        "method": args.method, "scene_id": args.scene, "rl_seed": args.seed, "epoch": epoch,
                        "actual_training_transitions": step, "final": step == args.steps,
                        "critic_updates": stats["critic_updates"], "model_sha256": _sha256_file(model),
                        "training_config_sha256": summary["training_config_sha256"],
                    }
                    evaluation = evaluator.submit(_evaluate_checkpoint, checkpoint, record, gif_lock).result()
                    losses = {key: float(value) for key, value in learner.logger.name_to_value.items()
                              if key in ("train/actor_loss", "train/critic_loss")}
                    _write_jsonl_record(history, {
                        **record, "evaluation": evaluation, "training_elapsed_seconds": duration, "learner": stats,
                        "training": {**env.generation_stats(), "steps": count, "steps_per_second": count / duration,
                                     "last_losses": losses},
                    })
                    if record["final"]:
                        summary.update(final_passed=evaluation["acceptance_passed"],
                                       model_sha256=record["model_sha256"])
                    elif evaluation["acceptance_passed"]:
                        summary["accepted_intermediate_steps"].append(step)
                    summary.update(last_evaluation=evaluation, last_evaluation_step=step,
                                   elapsed_seconds=time.monotonic() - started)
                    _write_json(summary_path, summary)
                    print(f"method={args.method} scene={args.scene} steps={step}/{args.steps} "
                          f"changed={env.changed} accepted={evaluation['acceptance_passed']} "
                          f"goal={evaluation['goal_reached']} end={evaluation['termination_reason']} "
                          f"train_s={duration:.2f}", flush=True)

        if not summary["changed_generated_episodes"]:
            raise RuntimeError("No generated episode changed the fixed placement")
        if not stats["actor_updates"]:
            raise RuntimeError("The TD3 actor was never updated")
        for source, target, digest in (("model.zip", "final.zip", summary["model_sha256"]),
                                       ("evaluation.json", "evaluation.json", _sha256_file(checkpoint / "evaluation.json")),
                                       ("episode.gif", "episode.gif", evaluation["gif_sha256"])):
            shutil.copyfile(checkpoint / source, root / target)
            if _sha256_file(root / target) != digest:
                raise RuntimeError(f"Final artifact differs from evaluated checkpoint: {target}")
        summary.update(status="success")
    except (Exception, KeyboardInterrupt) as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        summary["elapsed_seconds"] = time.monotonic() - started
        _write_json(summary_path, summary)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--eval-every", type=int, default=20_000)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--gif-lock", type=Path, help="Optional common lock file for concurrent GIF encoders")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="TD3 only. Evaluation uses CPU.")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--buffer-size", type=int)
    parser.add_argument("--learning-starts", type=int)
    parser.add_argument("--train-freq", type=int, default=1, help="Environment steps between TD3 training calls")
    parser.add_argument("--gradient-steps", type=int, default=1, help="Critic updates per training call")
    args = parser.parse_args(argv)
    for field in ("batch_size", "learning_starts"):
        if getattr(args, field) is None:
            setattr(args, field, METHODS[args.method][field])
    if args.buffer_size is None:
        args.buffer_size = min(args.steps, 1_000_000)
    if (not 0 <= args.seed < 2**32 or args.learning_starts < 0
            or min(args.steps, args.eval_every, args.batch_size, args.buffer_size,
                   args.train_freq, args.gradient_steps) < 1):
        parser.error("Invalid training seed, budget or TD3 settings")
    if args.steps % args.train_freq or (args.eval_every < args.steps and args.eval_every % args.train_freq):
        parser.error("The training and intermediate evaluation boundaries must be multiples of --train-freq")
    if (args.steps // args.train_freq - args.learning_starts // args.train_freq) * args.gradient_steps < 2:
        parser.error("Allow at least two critic updates for one delayed actor update. Check --learning-starts.")
    if not args.assets.is_dir():
        parser.error("--assets must be the shared assets directory")
    root = args.output_root.resolve() / args.method / f"seed{args.seed}" / args.scene
    if root.resolve() != root:
        parser.error("Run directories must stay inside the output root")
    root.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg",
        MPLCONFIGDIR=str(root / ".mplconfig"), SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
        PYGAME_HIDE_SUPPORT_PROMPT="1",
    )
    import torch

    torch.set_num_threads(1)
    _train(root, args)


if __name__ == "__main__":
    main()
