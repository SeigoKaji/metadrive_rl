"""Train LPPO from scratch on one fixed scene and evaluate its saved checkpoints."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import fcntl
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import time

from project_paths import PROJECT_ROOT

from .run_sr_crpo import EVALUATION_SEED, SCENES


ROLLOUT_STEPS = 2_000
PAPER = "https://iiia.csic.es/media/filer_public/b0/e5/b0e53ef5-91b2-4822-8589-8fa48a836886/modem_2025_paper_10.pdf"


def _versions() -> dict:
    from train import _runtime_versions, _sha256_file

    sources = [
        Path(__file__).with_name(name) for name in (
            "run_lppo.py", "lppo.py", "lppo_env.py", "lppo_scenes.py", "sr_crpo_env.py", "run_sr_crpo.py",
            "environment.py", "static_pedestrian.py", "policy_a_evaluate.py", "policy_a_visuals.py", "geometry.py",
        )
    ]
    sources.append(PROJECT_ROOT / "lead_vehicle_env.py")
    return {
        "repo_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "code_sha256": {str(path.relative_to(PROJECT_ROOT)): _sha256_file(path) for path in sources},
        "runtime_versions": _runtime_versions(),
    }


def _evaluate_checkpoint(directory: Path, metadata: dict, gif_lock: Path) -> dict:
    """Reload the policy in a separate process. Keep the full trace on disk."""
    from stable_baselines3.common.utils import set_random_seed

    from evaluation_results import _json_value, _write_json
    from train import _sha256_file
    from .lppo import LPPO
    from .lppo_env import evaluate

    started = time.monotonic()
    scene = metadata["scene_id"]
    model = directory / "model.pt"
    gif = directory / "episode.gif"
    if _sha256_file(model) != metadata["model_sha256"]:
        raise RuntimeError("Checkpoint digest mismatch")
    policy = LPPO.load(model)
    stats = policy.stats()
    if (stats["seed"] != metadata["rl_seed"] or stats["epochs_completed"] != metadata["epoch"]
            or stats["num_timesteps"] != metadata["actual_training_transitions"]):
        raise RuntimeError("Checkpoint seed or training progress mismatch")

    set_random_seed(EVALUATION_SEED)
    result = None if metadata["final"] else evaluate(policy, scene)
    if result is None or result["acceptance_passed"]:
        # Serialize memory-intensive GIF encoding among jobs sharing the output root.
        with gif_lock.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            set_random_seed(EVALUATION_SEED)
            recorded = evaluate(policy, scene, gif_path=gif)
        if result is not None and (not recorded["acceptance_passed"]
                                   or _json_value(recorded["step_trace"]) != _json_value(result["step_trace"])):
            raise RuntimeError("Recording changed the accepted trajectory")
        result = recorded
        if _sha256_file(gif) != result["gif_metadata"]["sha256"]:
            raise RuntimeError("GIF digest mismatch")
    if (result["participant_scene"] != scene or result["map_seed"] != 0 or result["initial_speed_kmh"] != 0
            or not result["deterministic"] or len(result["step_trace"]) != result["episode_length"] + 1
            or len(result["participants"]) != (2 if scene == "07" else 1)):
        raise RuntimeError("Unexpected scene, initial state or trajectory")
    result.update(**metadata, evaluation_rl_seed=EVALUATION_SEED, evaluation_elapsed_seconds=time.monotonic() - started)
    _write_json(directory / "evaluation.json", result)
    return {
        **{key: result[key] for key in (
            "episode_length", "total_task_reward", "total_safety_reward", "total_cost", "termination_reason",
            "goal_reached", "ever_contact", "out_of_road", "passed_all_participants", "acceptance_passed",
            "evaluation_elapsed_seconds",
        )},
        "pass_steps": [actor["pass_step"] for actor in result["participants"]],
        "gif_sha256": result.get("gif_metadata", {}).get("sha256"),
    }


def _train(root: Path, args: argparse.Namespace) -> None:
    from stable_baselines3.common.utils import set_random_seed

    from evaluation_results import _write_json, _write_jsonl_record
    from train import _sha256_file
    from . import lppo_env
    from .lppo import LPPO

    summary = {
        "status": "running", "scene_id": args.scene, "rl_seed": args.seed, "planned_transitions": args.steps,
        "epochs_completed": 0, "actual_training_transitions": 0, "accepted_intermediate_steps": [],
    }
    started = time.monotonic()
    summary_path = root / "training_summary.json"
    _write_json(summary_path, summary)
    try:
        # Start the worker before constructing a training simulator or policy.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("fork")) as evaluator:
            environment = evaluator.submit(lppo_env.env_description, args.scene).result()
            set_random_seed(args.seed)
            with (
                closing(lppo_env.make_env(args.scene)) as env,
                (root / "history.jsonl").open("x", encoding="utf-8") as history,
            ):
                if (list(env.observation_space.shape) != environment["observation_space"]["shape"]
                        or list(env.action_space.shape) != environment["action_space"]["shape"]):
                    raise RuntimeError("Training and evaluation spaces differ")
                learner = LPPO(seed=args.seed, obs_dim=env.observation_space.shape[0],
                               rollout_steps=ROLLOUT_STEPS, total_timesteps=args.steps)
                config = {
                    **_versions(), "algorithm": "LPPO", "scene_id": args.scene, "rl_seed": args.seed,
                    "paper": PAPER, "paper_scope": "Reference LPPO policy only. The paper trained for 45M steps "
                    "on a different track with three seeds and assessed 100 episodes per seed.",
                    "training": {"total_transitions": args.steps, "rollout_steps": ROLLOUT_STEPS, "num_envs": 1,
                                 "shorten_rollout_at": "evaluation and final budgets", "device": "cpu", "torch_threads": 1},
                    "evaluation": {"deterministic": True, "seed": EVALUATION_SEED, "map_seed": 0,
                                   "every_steps": args.eval_every, "episodes": 1, "separate_process": True,
                                   "gif": "accepted and final"},
                    "environment": environment, "lppo": learner.describe(),
                }
                _write_json(root / "effective_config.json", config)
                summary["training_config_sha256"] = _sha256_file(root / "effective_config.json")
                initial = learner.stats()
                counters = ("num_timesteps", "epochs_completed", "actor_updates", "critic_updates",
                            "actor_optimizer_state_entries", "loss_history_size", "normalizer_count")
                if any(initial[key] for key in counters) or any(initial["critic_optimizer_state_entries"]):
                    raise RuntimeError("Expected a fresh learner at transition zero")
                _write_json(root / "initialization.json", {"rl_seed": args.seed, "source_model_sha256": None, **initial})
                step = 0
                epoch = 0
                while step < args.steps:
                    before = time.monotonic()
                    count = min(ROLLOUT_STEPS, args.eval_every - step % args.eval_every, args.steps - step)
                    metrics = learner.train_epoch(env, steps=count)
                    duration = time.monotonic() - before
                    stats = learner.stats()
                    step += count
                    epoch += 1
                    if stats["num_timesteps"] != step or stats["epochs_completed"] != epoch:
                        raise RuntimeError("Unexpected epoch or transition count")
                    summary.update(epochs_completed=epoch, actual_training_transitions=step, learner=stats)
                    record = {
                        "scene_id": args.scene, "rl_seed": args.seed, "epoch": epoch,
                        "actual_training_transitions": step, "final": step == args.steps,
                        "training_config_sha256": summary["training_config_sha256"],
                    }
                    if step % args.eval_every == 0 or step == args.steps:
                        checkpoint = root / "checkpoints" / f"{step:08d}"
                        checkpoint.mkdir(parents=True)
                        model = checkpoint / "model.pt"
                        learner.save(model)
                        record["model_sha256"] = _sha256_file(model)
                        evaluation = evaluator.submit(
                            _evaluate_checkpoint, checkpoint, record, root.parents[1] / ".lppo_gif.lock",
                        ).result()
                        record["evaluation"] = evaluation
                        if step == args.steps:
                            summary.update(final_passed=evaluation["acceptance_passed"], model_sha256=record["model_sha256"])
                        elif evaluation["acceptance_passed"]:
                            summary["accepted_intermediate_steps"].append(step)
                        summary.update(last_evaluation=evaluation, last_evaluation_step=step)
                        print(f"scene={args.scene} steps={step}/{args.steps} accepted={evaluation['acceptance_passed']} "
                              f"goal={evaluation['goal_reached']} end={evaluation['termination_reason']}", flush=True)
                    _write_jsonl_record(history, {**record, "training_elapsed_seconds": duration,
                                                  "training": metrics, "learner": stats})
                    summary.update(elapsed_seconds=time.monotonic() - started)
                    _write_json(summary_path, summary)

        for source, target in (("model.pt", "final.pt"), ("evaluation.json", "evaluation.json"),
                               ("episode.gif", "episode.gif")):
            shutil.copyfile(checkpoint / source, root / target)
        if (_sha256_file(root / "final.pt") != summary["model_sha256"]
                or _sha256_file(root / "episode.gif") != evaluation["gif_sha256"]):
            raise RuntimeError("Final artifacts differ from the evaluated checkpoint")
        summary.update(status="success")
    except (Exception, KeyboardInterrupt) as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        summary["elapsed_seconds"] = time.monotonic() - started
        _write_json(summary_path, summary)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--eval-every", type=int, default=20_000,
                        help="Evaluate every N steps. Shorten the current rollout to hit this boundary.")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32 or args.steps < 1 or args.eval_every < 1:
        parser.error("Expected an unsigned 32-bit seed and positive step and evaluation budgets")
    root = args.output_root.resolve() / f"seed{args.seed}" / args.scene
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
