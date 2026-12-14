"""Train one LPPO policy across static scenes and evaluate it on 01, 02 and 07."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import multiprocessing
import os
from pathlib import Path
import shutil
import time

from project_paths import PROJECT_ROOT

from .run_lppo import PAPER, ROLLOUT_STEPS, _versions
from .run_sr_crpo import EVALUATION_SEED, SCENES


BUDGETS = {"B": 1_000_000, "C": 1_000_000, "D": 10_000_000}


def _scene_steps(env, previous: dict, step: int, horizon: int) -> dict:
    """Snapshot the mutable counters, including the current unfinished episode."""
    counts = dict(env.scene_steps)
    if (counts.keys() != previous.keys() or sum(counts.values()) != step
            or any(counts[s] < previous[s] for s in counts)
            or max(counts.values()) - min(counts.values()) > horizon
            or (step and env.participant_scene not in counts)):
        raise RuntimeError(f"Unexpected scene steps at {step}: {counts}, previous {previous}")
    return counts


def _checkpoint(root: Path, learner, evaluator, metadata: dict) -> dict:
    from train import _sha256_file
    from .lppo_joint_evaluate import evaluate_checkpoint

    step = metadata["actual_training_transitions"]
    directory = root / "checkpoints" / f"{step:08d}"
    directory.mkdir(parents=True)
    model = directory / "model.pt"
    learner.save(model)
    digest = _sha256_file(model)
    result = evaluator.submit(evaluate_checkpoint, directory, {**metadata, "model_sha256": digest}).result()
    scenes = result["evaluations"]
    if (set(scenes) != set(SCENES) or any(type(row["acceptance_passed"]) is not bool for row in scenes.values())
            or result["all_passed"] is not all(row["acceptance_passed"] for row in scenes.values())):
        raise RuntimeError("Expected consistent acceptance results on all three evaluation scenes")
    if metadata["final"]:
        shutil.copyfile(model, root / "final.pt")
        if _sha256_file(root / "final.pt") != digest:
            raise RuntimeError("Final model differs from the evaluated checkpoint")
    return {"model_sha256": digest, "evaluation": result}


def _train(root: Path, args: argparse.Namespace) -> None:
    import torch
    from stable_baselines3.common.utils import set_random_seed

    from evaluation_results import _write_json, _write_jsonl_record
    from train import _sha256_file
    from . import lppo_env, lppo_joint_env
    from .lppo import LPPO

    scenes = list(lppo_joint_env.TRAIN_SCENES[args.arm])
    run = {"arm": args.arm, "training_scenes": scenes, "rl_seed": args.seed}
    summary = {
        **run, "status": "running", "planned_transitions": args.steps, "epochs_completed": 0,
        "actual_training_transitions": 0, "scene_steps": dict.fromkeys(scenes, 0),
        "accepted_intermediate_steps": [],
    }
    started = time.monotonic()
    summary_path = root / "training_summary.json"
    _write_json(summary_path, summary)
    try:
        # Fork before the first training reset. Simulators and RNG states stay process-local.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("fork")) as evaluator:
            descriptions = dict(zip(SCENES, evaluator.map(lppo_env.env_description, SCENES), strict=True))
            set_random_seed(args.seed)
            with (
                closing(lppo_joint_env.make_env(args.arm)) as env,
                (root / "history.jsonl").open("x", encoding="utf-8") as history,
            ):
                for scene, description in descriptions.items():
                    if (list(env.observation_space.shape) != description["observation_space"]["shape"]
                            or list(env.action_space.shape) != description["action_space"]["shape"]):
                        raise RuntimeError(f"Training and evaluation spaces differ on {scene}")
                learner = LPPO(seed=args.seed, obs_dim=env.observation_space.shape[0],
                               rollout_steps=ROLLOUT_STEPS, total_timesteps=args.steps)
                versions = _versions()
                for name in ("run_lppo_joint.py", "lppo_joint_env.py", "lppo_joint_evaluate.py"):
                    path = Path(__file__).with_name(name)
                    versions["code_sha256"][str(path.relative_to(PROJECT_ROOT))] = _sha256_file(path)
                config = {
                    **versions, **run, "algorithm": "LPPO", "paper": PAPER,
                    "paper_scope": "Reference policy adapted to joint training on fixed static scenes.",
                    "training": {
                        "total_transitions": args.steps, "rollout_steps": ROLLOUT_STEPS, "num_envs": 1,
                        "shorten_rollout_at": "evaluation and final budgets",
                        "device": learner.describe()["device"], "torch_threads": torch.get_num_threads(),
                        "scene_selection": "At reset, choose the fewest transitions. Break ties in training_scenes order.",
                        "max_scene_step_difference": lppo_env.HORIZON,
                    },
                    "evaluation": {
                        "scenes": list(SCENES), "deterministic": True, "seed": EVALUATION_SEED, "map_seed": 0,
                        "every_steps": args.eval_every, "episodes_per_scene": 1, "separate_process": True,
                        "gif": "separate replay",
                    },
                    "environments": descriptions, "lppo": learner.describe(),
                }
                if config["training"]["device"] != "cpu" or torch.get_num_threads() != 1:
                    raise RuntimeError("Expected LPPO on CPU with one Torch thread")
                _write_json(root / "effective_config.json", config)
                summary["training_config_sha256"] = _sha256_file(root / "effective_config.json")
                initial = learner.stats()
                counters = ("num_timesteps", "epochs_completed", "actor_updates", "critic_updates",
                            "actor_optimizer_state_entries", "loss_history_size", "normalizer_count", "lambda_safety")
                if (initial["seed"] != args.seed or any(initial[key] for key in counters)
                        or any(initial["critic_optimizer_state_entries"])):
                    raise RuntimeError("Expected a fresh learner at transition zero")
                initial_counts = _scene_steps(env, summary["scene_steps"], 0, lppo_env.HORIZON)
                _write_json(root / "initialization.json", {
                    **run, **initial, "source_model_sha256": None, "scene_steps": initial_counts,
                })
                step = epoch = 0
                while step < args.steps:
                    count = min(ROLLOUT_STEPS, args.eval_every - step % args.eval_every, args.steps - step)
                    before = time.monotonic()
                    metrics = learner.train_epoch(env, steps=count)
                    duration = time.monotonic() - before
                    step += count
                    epoch += 1
                    stats = learner.stats()
                    if stats["num_timesteps"] != step or stats["epochs_completed"] != epoch:
                        raise RuntimeError("Unexpected epoch or transition count")
                    counts = _scene_steps(env, summary["scene_steps"], step, lppo_env.HORIZON)
                    summary.update(epochs_completed=epoch, actual_training_transitions=step, learner=stats,
                                   scene_steps=counts, participant_scene=env.participant_scene)
                    record = {
                        **run, "epoch": epoch, "actual_training_transitions": step, "final": step == args.steps,
                        "training_config_sha256": summary["training_config_sha256"], "scene_steps": counts,
                    }
                    if step % args.eval_every == 0 or record["final"]:
                        record.update(_checkpoint(root, learner, evaluator, record))
                        evaluation = record["evaluation"]
                        if record["final"]:
                            summary.update(final_passed=evaluation["all_passed"], model_sha256=record["model_sha256"])
                        elif evaluation["all_passed"]:
                            summary["accepted_intermediate_steps"].append(step)
                        summary.update(last_evaluation=evaluation, last_evaluation_step=step)
                        print(f"arm={args.arm} seed={args.seed} steps={step}/{args.steps} "
                              f"scene_steps={counts} all_passed={evaluation['all_passed']}", flush=True)
                    _write_jsonl_record(history, {**record, "training_elapsed_seconds": duration,
                                                  "participant_scene": env.participant_scene,
                                                  "training": metrics, "learner": stats})
                    summary["elapsed_seconds"] = time.monotonic() - started
                    _write_json(summary_path, summary)
        summary.update(status="success")
    except (Exception, KeyboardInterrupt) as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        summary["elapsed_seconds"] = time.monotonic() - started
        _write_json(summary_path, summary)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=BUDGETS, required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--eval-every", type=int, default=20_000)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= BUDGETS[args.arm] or args.eval_every < 1:
        parser.error(f"Expected 1 to {BUDGETS[args.arm]} training steps and a positive evaluation interval")
    root = args.output_root.resolve() / args.arm / f"seed{args.seed}"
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
