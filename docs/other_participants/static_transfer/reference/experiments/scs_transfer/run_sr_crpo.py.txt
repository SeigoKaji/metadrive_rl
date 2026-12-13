"""Train SR-CRPO on one fixed scene or replay a completed run's final checkpoint."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import fcntl
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import time

from project_paths import PROJECT_ROOT


SCENES = ("01", "02", "07")
EVALUATION_SEED = 0


def _versions() -> dict:
    from train import _runtime_versions, _sha256_file

    sources = [
        Path(__file__).with_name(name) for name in (
            "run_sr_crpo.py", "sr_crpo.py", "srpl.py", "sr_crpo_env.py", "environment.py",
            "static_pedestrian.py", "policy_a_evaluate.py", "policy_a_visuals.py",
        )
    ]
    sources.append(PROJECT_ROOT / "lead_vehicle_env.py")
    return {
        "repo_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "code_sha256": {str(path.relative_to(PROJECT_ROOT)): _sha256_file(path) for path in sources},
        "runtime_versions": _runtime_versions(),
    }


def _evaluate_checkpoint(model: Path, destination: Path, metadata: dict, record: bool, gif_lock: Path) -> dict:
    """Load on CPU in the evaluator. Only a compact result crosses the process boundary."""
    from stable_baselines3.common.utils import set_random_seed

    from evaluation_results import _json_value, _write_json
    from train import _sha256_file
    from .sr_crpo import SRCRPO
    from .sr_crpo_env import evaluate

    started = time.monotonic()
    scene = metadata["scene_id"]
    gif = destination / "episode.gif"

    def drive(render: bool) -> dict:
        set_random_seed(EVALUATION_SEED)
        policy = SRCRPO.load(model)
        saved = policy.stats()
        if (saved["seed"] != metadata["rl_seed"] or saved["epochs_completed"] != metadata["epoch"]
                or saved["transitions"] != metadata["actual_training_transitions"]):
            raise RuntimeError("Checkpoint seed or training progress mismatch")
        if not render:
            return evaluate(policy, scene)
        # GIF encoding holds all frames in memory. Only recording jobs sharing
        # an output root need to wait for one another.
        with gif_lock.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return evaluate(policy, scene, gif_path=gif)

    if _sha256_file(model) != metadata["model_sha256"]:
        raise RuntimeError("Checkpoint digest mismatch")
    result = drive(record)
    if result["acceptance_passed"] and not record:
        # Avoid the cost of encoding every failed intermediate policy.
        replay = drive(True)
        if not replay["acceptance_passed"] or _json_value(replay["step_trace"]) != _json_value(result["step_trace"]):
            raise RuntimeError("Recording changed the accepted trajectory")
        result = replay
    if (record or result["acceptance_passed"]) and _sha256_file(gif) != result["gif_metadata"]["sha256"]:
        raise RuntimeError("GIF digest mismatch")
    if (result["participant_scene"] != scene or result["map_seed"] != 0 or result["initial_speed_kmh"] != 0
            or not result["deterministic"] or len(result["step_trace"]) != result["episode_length"] + 1
            or len(result["participants"]) != (2 if scene == "07" else 1)):
        raise RuntimeError("Unexpected evaluation scene, initial state or trajectory")
    result.update(**metadata, evaluation_rl_seed=EVALUATION_SEED, evaluation_elapsed_seconds=time.monotonic() - started)
    _write_json(destination / "evaluation.json", result)
    return {
        **{key: result[key] for key in (
            "episode_length", "total_reward", "total_cost", "termination_reason", "goal_reached",
            "ever_contact", "out_of_road", "passed_all_participants", "acceptance_passed", "evaluation_elapsed_seconds",
        )},
        "pass_steps": [p["pass_step"] for p in result["participants"]],
        "gif_sha256": result.get("gif_metadata", {}).get("sha256"),
    }


def _train(root: Path, args: argparse.Namespace) -> None:
    from stable_baselines3.common.utils import set_random_seed
    from stable_baselines3.common.vec_env import DummyVecEnv

    from evaluation_results import _write_json, _write_jsonl_record
    from train import _sha256_file
    from . import sr_crpo, sr_crpo_env

    steps = sr_crpo.STEPS_PER_EPOCH
    gif_lock = args.output_root.resolve() / ".sr_crpo_gif.lock"
    summary = {
        "status": "running", "scene_id": args.scene, "rl_seed": args.seed, "planned_epochs": args.epochs,
        "planned_transitions": steps * args.epochs, "epochs_completed": 0, "actual_training_transitions": 0,
        "accepted_epochs": [],
    }
    started = time.monotonic()
    summary_path = root / "training_summary.json"
    _write_json(summary_path, summary)
    try:
        # Fork before allocating training state or starting MetaDrive. One resident CPU evaluator
        # shares the imported libraries but has a separate simulator and separate random streams.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("fork")) as evaluator:
            environment = evaluator.submit(sr_crpo_env.env_description, args.scene).result()
            config = {
                **_versions(), "algorithm": "SR-CRPO", "scene_id": args.scene, "rl_seed": args.seed,
                "training": {"epochs": args.epochs, "steps_per_epoch": steps, "num_envs": args.num_envs,
                             "total_transitions": steps * args.epochs, "device": "cpu", "torch_threads": 1},
                "evaluation": {"deterministic": True, "seed": EVALUATION_SEED, "map_seed": 0,
                               "every_epoch": True, "separate_process": True, "gif": "accepted and final"},
                "sr_crpo": sr_crpo.describe(), "environment": environment,
            }
            _write_json(root / "effective_config.json", config)
            summary["training_config_sha256"] = _sha256_file(root / "effective_config.json")
            set_random_seed(args.seed)
            with (
                closing(DummyVecEnv([partial(sr_crpo_env.make_env, args.scene)])) as venv,
                (root / "history.jsonl").open("x", encoding="utf-8") as history,
            ):
                venv.seed(args.seed)
                if (list(venv.observation_space.shape) != environment["observation_space"]["shape"]
                        or list(venv.action_space.shape) != environment["action_space"]["shape"]):
                    raise RuntimeError("Training and evaluation spaces differ")
                learner = sr_crpo.SRCRPO(seed=args.seed, device="cpu", obs_dim=venv.observation_space.shape[0],
                                          epochs=args.epochs)
                initial = learner.stats()
                counters = ("transitions", "epochs_completed", "actor_updates", "critic_updates", "s2c_updates",
                            "s2c_replay_size", "s2c_optimizer_state_entries")
                if any(initial[key] for key in counters) or any(initial["critic_optimizer_state_entries"]):
                    raise RuntimeError("Expected a fresh learner at transition zero")
                _write_json(root / "initialization.json", {
                    "rl_seed": args.seed, "source_model_sha256": None, **initial,
                })
                for epoch in range(1, args.epochs + 1):
                    before = time.monotonic()
                    metrics = learner.train_epoch(venv)
                    duration = time.monotonic() - before
                    stats = learner.stats()
                    if stats["transitions"] != epoch * steps or stats["epochs_completed"] != epoch:
                        raise RuntimeError("Unexpected epoch or transition count")
                    checkpoint = root / "checkpoints" / f"{epoch:04d}"
                    checkpoint.mkdir(parents=True)
                    model = checkpoint / "model.pt"
                    learner.save(model)
                    metadata = {
                        "scene_id": args.scene, "rl_seed": args.seed, "epoch": epoch,
                        "actual_training_transitions": stats["transitions"], "model_sha256": _sha256_file(model),
                        "training_config_sha256": summary["training_config_sha256"],
                    }
                    evaluation = evaluator.submit(
                        _evaluate_checkpoint, model, checkpoint, metadata, epoch == args.epochs, gif_lock,
                    ).result()
                    _write_jsonl_record(history, {
                        **metadata, "training_elapsed_seconds": duration, "training": metrics,
                        "learner": stats, "evaluation": evaluation,
                    })
                    if evaluation["acceptance_passed"]:
                        summary["accepted_epochs"].append(epoch)
                    summary.update(epochs_completed=epoch, actual_training_transitions=stats["transitions"],
                                   learner=stats, last_evaluation=evaluation, elapsed_seconds=time.monotonic() - started)
                    _write_json(summary_path, summary)
                    print(f"scene={args.scene} epoch={epoch}/{args.epochs} steps={stats['transitions']} "
                          f"accepted={evaluation['acceptance_passed']} goal={evaluation['goal_reached']} "
                          f"end={evaluation['termination_reason']} train_s={duration:.2f}", flush=True)

        for source, target in (("model.pt", "final.pt"), ("evaluation.json", "evaluation.json"),
                               ("episode.gif", "episode.gif")):
            shutil.copyfile(checkpoint / source, root / target)
        if (_sha256_file(root / "final.pt") != metadata["model_sha256"]
                or _sha256_file(root / "episode.gif") != evaluation["gif_sha256"]):
            raise RuntimeError("Final artifacts differ from the evaluated checkpoint")
        summary.update(status="success", model_sha256=metadata["model_sha256"])
    except (Exception, KeyboardInterrupt) as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        summary["elapsed_seconds"] = time.monotonic() - started
        _write_json(summary_path, summary)


def _reevaluate(root: Path, source: Path, summary: dict) -> None:
    from evaluation_results import _write_json
    from train import _sha256_file

    config = source / "effective_config.json"
    if _sha256_file(config) != summary["training_config_sha256"]:
        raise RuntimeError("Stored training configuration digest mismatch")
    effective = json.loads(config.read_text(encoding="utf-8"))
    if (effective["scene_id"] != summary["scene_id"] or effective["rl_seed"] != summary["rl_seed"]
            or effective["training"]["epochs"] != summary["epochs_completed"]
            or effective["training"]["total_transitions"] != summary["actual_training_transitions"]):
        raise RuntimeError("Training summary does not match the stored configuration")
    metadata = {key: summary[key] for key in (
        "scene_id", "rl_seed", "actual_training_transitions", "model_sha256", "training_config_sha256",
    )}
    metadata.update(epoch=summary["epochs_completed"], reevaluation=_versions())
    _evaluate_checkpoint(source / "final.pt", root, metadata, True, root.parents[1] / ".sr_crpo_gif.lock")
    original = json.loads((source / "evaluation.json").read_text(encoding="utf-8"))
    replay = json.loads((root / "evaluation.json").read_text(encoding="utf-8"))
    matches = original["step_trace"] == replay["step_trace"]
    _write_json(root / "comparison.json", {
        "source": str(source), "same_step_trace": matches,
        "same_gif": original["gif_metadata"]["sha256"] == replay["gif_metadata"]["sha256"],
        "same_acceptance": original["acceptance_passed"] == replay["acceptance_passed"],
    })
    print(f"reevaluated={root} same_step_trace={matches} accepted={replay['acceptance_passed']}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scene", choices=SCENES)
    mode.add_argument("--reevaluate", type=Path, metavar="RUN_DIR")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--num-envs", type=int, choices=(1,), default=1)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.reevaluate is None:
        args.seed = 0 if args.seed is None else args.seed
        if args.epochs is None or args.epochs <= 0:
            parser.error("Training requires --epochs >= 1")
    else:
        if args.epochs is not None or args.seed is not None:
            parser.error("Replay uses the recorded epoch and seed")
        args.reevaluate = args.reevaluate.resolve()
        summary = json.loads((args.reevaluate / "training_summary.json").read_text(encoding="utf-8"))
        if summary["status"] != "success":
            parser.error("Replay requires a completed run")
        args.scene, args.seed = summary["scene_id"], summary["rl_seed"]
    if args.scene not in SCENES or not isinstance(args.seed, int) or not 0 <= args.seed < 2**32:
        parser.error("Expected a supported scene and an unsigned 32-bit training seed")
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
    if args.reevaluate is None:
        _train(root, args)
    else:
        _reevaluate(root, args.reevaluate, summary)


if __name__ == "__main__":
    main()
