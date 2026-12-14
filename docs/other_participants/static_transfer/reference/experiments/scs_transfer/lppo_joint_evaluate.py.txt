"""Evaluate one LPPO checkpoint on all three fixed scenes, import arm A or record a replay."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

from .run_lppo import EVALUATION_SEED, ROLLOUT_STEPS, SCENES


BASELINE_STEPS = 1_000_000
BASELINE_INTERVAL = 20_000
IDENTITY = ("arm", "training_scenes", "rl_seed", "epoch", "actual_training_transitions",
            "training_config_sha256", "model_sha256", "final")
METRICS = ("episode_length", "total_task_reward", "total_safety_reward", "total_cost", "termination_reason",
           "goal_reached", "ever_contact", "out_of_road", "passed_all_participants", "acceptance_passed")


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _load_checked(directory: Path, metadata: dict):
    from train import _sha256_file
    from .lppo import LPPO

    model = directory / "model.pt"
    if _sha256_file(model) != metadata["model_sha256"]:
        raise RuntimeError("Checkpoint digest mismatch")
    policy = LPPO.load(model)
    stats = policy.stats()
    if (stats["seed"] != metadata["rl_seed"] or stats["epochs_completed"] != metadata["epoch"]
            or stats["num_timesteps"] != metadata["actual_training_transitions"]):
        raise RuntimeError("Checkpoint seed or training progress mismatch")
    return policy


def _drive(policy, scene: str, gif: Path | None = None) -> dict:
    from stable_baselines3.common.utils import set_random_seed
    from .lppo_env import evaluate

    set_random_seed(EVALUATION_SEED)
    result = evaluate(policy, scene, gif_path=gif)
    actors = result["participants"]
    if (result["participant_scene"] != scene or result["map_seed"] != 0 or result["initial_speed_kmh"] != 0
            or not result["deterministic"] or len(result["step_trace"]) != result["episode_length"] + 1
            or len(actors) != (2 if scene == "07" else 1)):
        raise RuntimeError("Unexpected scene, initial state or trajectory")
    for index, actor in enumerate(actors):
        distance = (30, 80)[index]
        center = (actor["rear_s_m"] + actor["front_s_m"]) / 2
        if (actor["distance_from_spawn_m"] != distance or actor["lane_index"][2] != index
                or not math.isclose(center, 5 + distance, abs_tol=1e-5)
                or (scene == "02" and not math.dist(actor["position_xy_m"], (35, 4.9)) <= 1e-5)):
            raise RuntimeError("Fixed evaluation placement mismatch")
    if result["acceptance_passed"] and (
            not result["goal_reached"] or result["ever_contact"] or result["out_of_road"]
            or not result["passed_all_participants"] or any(actor["pass_step"] is None for actor in actors)):
        raise RuntimeError("Inconsistent LPPO acceptance")
    return result


def evaluate_checkpoint(directory: Path, metadata: dict) -> dict:
    """Load once on CPU. The caller runs this in an evaluator isolated from training."""
    from evaluation_results import _write_json
    from train import _sha256_file

    policy = _load_checked(directory, metadata)
    evaluations = {}
    for scene in SCENES:
        destination = directory / scene / "evaluation.json"
        destination.parent.mkdir()
        started = time.monotonic()
        result = _drive(policy, scene)
        result.update(metadata)
        result.update(scene_id=scene, evaluation_rl_seed=EVALUATION_SEED,
                      evaluation_elapsed_seconds=time.monotonic() - started)
        _write_json(destination, result)
        evaluations[scene] = {
            **{key: result[key] for key in (*METRICS, "evaluation_elapsed_seconds")},
            "pass_steps": [actor["pass_step"] for actor in result["participants"]],
            "gif_sha256": None, "evaluation_sha256": _sha256_file(destination),
        }
    return {"evaluations": evaluations, "all_passed": all(e["acceptance_passed"] for e in evaluations.values())}


def _compare_drive(reference: dict, replay: dict, label: str) -> None:
    from evaluation_results import _json_value

    if _json_value(replay["step_trace"]) != reference["step_trace"]:
        raise RuntimeError(f"{label} step trace mismatch")
    if any(reference[key] != _json_value(replay[key]) for key in (*METRICS, "participants")):
        raise RuntimeError(f"{label} outcome mismatch")


def _read_source(source: Path, seed: int) -> tuple[dict, list[dict]]:
    """Authenticate all original model files against the completed single-scene run before copying."""
    from train import _sha256_file

    config = _read(source / "effective_config.json")
    digest = _sha256_file(source / "effective_config.json")
    summary = _read(source / "training_summary.json")
    if (summary["status"] != "success" or summary["training_config_sha256"] != digest
            or config["algorithm"] != "LPPO" or config["rl_seed"] != seed or config["scene_id"] != "01"
            or summary["rl_seed"] != seed or summary["scene_id"] != "01"
            or config["training"]["total_transitions"] != BASELINE_STEPS
            or config["training"]["rollout_steps"] != ROLLOUT_STEPS
            or config["evaluation"]["every_steps"] != BASELINE_INTERVAL
            or summary["actual_training_transitions"] != BASELINE_STEPS):
        raise RuntimeError("Unexpected arm A source configuration or summary")
    history = [json.loads(line) for line in (source / "history.jsonl").read_bytes().splitlines()]
    if len(history) != BASELINE_STEPS // ROLLOUT_STEPS:
        raise RuntimeError("Incomplete arm A history")
    for epoch, row in enumerate(history, 1):
        step = epoch * ROLLOUT_STEPS
        checkpoint = source / "checkpoints" / f"{step:08d}"
        if (row["rl_seed"] != seed or row["scene_id"] != "01" or row["training_config_sha256"] != digest
                or row["epoch"] != epoch or row["actual_training_transitions"] != step
                or row["final"] != (step == BASELINE_STEPS)
                or ("model_sha256" in row) != (step % BASELINE_INTERVAL == 0)):
            raise RuntimeError(f"Inconsistent arm A history at step {step}")
        if step % BASELINE_INTERVAL == 0 and _sha256_file(checkpoint / "model.pt") != row["model_sha256"]:
            raise RuntimeError(f"Source checkpoint digest mismatch at step {step}")
    if not history[-1]["model_sha256"] == summary["model_sha256"] == _sha256_file(source / "final.pt"):
        raise RuntimeError("Source final checkpoint digest mismatch")
    return config, history


def import_a(source_root: Path, output_root: Path, seed: int) -> None:
    """Reevaluate the 50 original policies, retaining the training history and its provenance."""
    from evaluation_results import _write_json, _write_jsonl_record
    from train import _sha256_file
    from .lppo_env import env_description
    from .run_lppo import _versions

    started = time.monotonic()
    source = source_root.resolve() / f"seed{seed}" / "01"
    root = output_root.resolve() / "A" / f"seed{seed}"
    if root.resolve() != root:
        raise ValueError("The arm A destination must stay inside the output root")
    original, history = _read_source(source, seed)
    versions = _versions()
    versions["code_sha256"]["experiments/scs_transfer/lppo_joint_evaluate.py"] = _sha256_file(Path(__file__))
    root.mkdir(parents=True)
    identity = {"arm": "A", "training_scenes": ["01"], "rl_seed": seed}
    summary = {**identity, "status": "running", "planned_transitions": BASELINE_STEPS,
               "actual_training_transitions": 0, "epochs_completed": 0, "accepted_intermediate_steps": [],
               "source_01_matching_traces": 0}
    summary_path = root / "training_summary.json"
    _write_json(summary_path, summary)
    try:
        shutil.copyfile(source / "effective_config.json", root / "source_effective_config.json")
        if _sha256_file(root / "source_effective_config.json") != history[0]["training_config_sha256"]:
            raise RuntimeError("Source configuration copy mismatch")
        initial = _read(source / "initialization.json")
        if initial["rl_seed"] != seed or initial["num_timesteps"] or initial["source_model_sha256"] is not None:
            raise RuntimeError("Unexpected source initialization")
        _write_json(root / "initialization.json", {**initial, **identity, "scene_steps": {"01": 0}})
        config = {
            **versions, **identity, "algorithm": "LPPO", "source_repo_head": original["repo_head"],
            "source_training_config_sha256": history[0]["training_config_sha256"],
            "source_history_sha256": _sha256_file(source / "history.jsonl"),
            "source_initialization_sha256": _sha256_file(source / "initialization.json"),
            "training": original["training"], "lppo": original["lppo"],
            "evaluation": {**original["evaluation"], "scenes": list(SCENES), "episodes_per_scene": 1,
                           "gif": "separate replay", "mode": "reevaluate saved 01-only checkpoints"},
            "environments": {scene: env_description(scene) for scene in SCENES},
        }
        _write_json(root / "effective_config.json", config)
        digest = _sha256_file(root / "effective_config.json")
        summary.update(training_config_sha256=digest)
        with (root / "history.jsonl").open("x", encoding="utf-8") as log:
            for row in history:
                step = row["actual_training_transitions"]
                metadata = {**identity, "epoch": row["epoch"], "actual_training_transitions": step,
                            "final": row["final"], "training_config_sha256": digest, "scene_steps": {"01": step}}
                record = {**metadata, "participant_scene": "01", "training_elapsed_seconds": row["training_elapsed_seconds"],
                          "training": row["training"], "learner": row["learner"]}
                if "model_sha256" in row:
                    original_dir = source / "checkpoints" / f"{step:08d}"
                    reference = _read(original_dir / "evaluation.json")
                    if any(reference[key] != row[key] for key in (
                            "scene_id", "rl_seed", "epoch", "actual_training_transitions", "model_sha256", "final",
                            "training_config_sha256")):
                        raise RuntimeError(f"Source evaluation metadata mismatch at step {step}")
                    checkpoint = root / "checkpoints" / original_dir.name
                    checkpoint.mkdir(parents=True)
                    shutil.copyfile(original_dir / "model.pt", checkpoint / "model.pt")
                    metadata["model_sha256"] = row["model_sha256"]
                    evaluation = evaluate_checkpoint(checkpoint, metadata)
                    _compare_drive(reference, _read(checkpoint / "01" / "evaluation.json"), f"Source 01 at step {step}")
                    record.update(model_sha256=row["model_sha256"], evaluation=evaluation, source_01_same_step_trace=True,
                                  source_01_evaluation_sha256=_sha256_file(original_dir / "evaluation.json"))
                    summary["source_01_matching_traces"] += 1
                    if row["final"]:
                        shutil.copyfile(checkpoint / "model.pt", root / "final.pt")
                        if _sha256_file(root / "final.pt") != row["model_sha256"]:
                            raise RuntimeError("Arm A final checkpoint digest mismatch")
                        summary.update(final_passed=evaluation["all_passed"], model_sha256=row["model_sha256"])
                    elif evaluation["all_passed"]:
                        summary["accepted_intermediate_steps"].append(step)
                    summary.update(last_evaluation=evaluation, last_evaluation_step=step)
                    print(f"arm=A seed={seed} steps={step}/{BASELINE_STEPS} "
                          f"all_passed={evaluation['all_passed']} source_01_match=True", flush=True)
                _write_jsonl_record(log, record)
                summary.update(actual_training_transitions=step, epochs_completed=row["epoch"], learner=row["learner"],
                               scene_steps=metadata["scene_steps"], participant_scene="01",
                               elapsed_seconds=time.monotonic() - started)
                if "evaluation" in record:
                    _write_json(summary_path, summary)
        summary["status"] = "success"
    except (Exception, KeyboardInterrupt) as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        summary["elapsed_seconds"] = time.monotonic() - started
        _write_json(summary_path, summary)


def _saved_record(directory: Path) -> dict:
    from train import _sha256_file

    root = directory.parents[1]
    with (root / "history.jsonl").open(encoding="utf-8") as history:
        row = next((r for r in map(json.loads, history)
                    if "evaluation" in r and f"{r['actual_training_transitions']:08d}" == directory.name), None)
    if (row is None or root.name != f"seed{row['rl_seed']}" or root.parent.name != row["arm"]
            or _sha256_file(root / "effective_config.json") != row["training_config_sha256"]):
        raise RuntimeError("Checkpoint missing from history or configuration mismatch")
    return row


def record_checkpoint(directory: Path) -> None:
    """Publish the three GIFs together after replay. Preserve the original evaluation JSONs."""
    from evaluation_results import _write_json
    from train import _sha256_file

    directory = directory.resolve()
    with (directory / ".record.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        row = _saved_record(directory)
        policy = _load_checked(directory, row)
        for scene in SCENES:
            for name in ("episode.gif", "recording.json"):
                if (directory / scene / name).exists():
                    raise FileExistsError(directory / scene / name)
        with TemporaryDirectory(prefix=".record-", dir=directory) as tmp:
            for scene in SCENES:
                path = directory / scene / "evaluation.json"
                digest = _sha256_file(path)
                saved = _read(path)
                if (digest != row["evaluation"]["evaluations"][scene]["evaluation_sha256"]
                        or saved["scene_id"] != scene or saved["evaluation_rl_seed"] != EVALUATION_SEED
                        or any(saved[key] != row[key] for key in IDENTITY)):
                    raise RuntimeError(f"Scene {scene} evaluation digest or metadata mismatch")
                target = Path(tmp) / scene
                target.mkdir()
                gif = target / "episode.gif"
                replay = _drive(policy, scene, gif)
                _compare_drive(saved, replay, f"Scene {scene} replay")
                if _sha256_file(gif) != replay["gif_metadata"]["sha256"]:
                    raise RuntimeError(f"Scene {scene} GIF digest mismatch")
                _write_json(target / "recording.json", {
                    **{key: row[key] for key in IDENTITY}, "scene_id": scene, "evaluation_sha256": digest,
                    "evaluation_rl_seed": EVALUATION_SEED, "acceptance_passed": replay["acceptance_passed"],
                    "same_step_trace": True, "gif": gif.name, "gif_metadata": replay["gif_metadata"],
                })
            for scene in SCENES:
                for name in ("episode.gif", "recording.json"):
                    (Path(tmp) / scene / name).rename(directory / scene / name)
    print(f"recorded={directory} scenes={','.join(SCENES)} same_step_trace=True", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    baseline = commands.add_parser("import-a", help="Copy and evaluate a complete original 01-only LPPO run")
    baseline.add_argument("--source-root", type=Path, required=True, help="Original lppo directory containing seedN/01")
    baseline.add_argument("--output-root", type=Path, required=True)
    baseline.add_argument("--seed", type=int, required=True)
    record = commands.add_parser("record", help="Render a saved joint checkpoint without changing its evaluation JSONs")
    record.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "import-a" and not 0 <= args.seed < 2**32:
        parser.error("Expected an unsigned 32-bit training seed")
    os.environ.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg",
        SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1",
    )
    with TemporaryDirectory(prefix="lppo-eval-mpl-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import torch
        torch.set_num_threads(1)
        if args.command == "import-a":
            import_a(args.source_root, args.output_root, args.seed)
        else:
            record_checkpoint(args.checkpoint)


if __name__ == "__main__":
    main()
