"""Evaluate saved round 8 checkpoints on their original X courses."""

from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

import torch

from evaluate import _sha256_file
from evaluation_results import _write_json
from lookahead_learning.checkpoint import resolve_lookahead_config

from .environment import BASE_PROFILE, X_RIGHT_TURN_SEEDS, base_selection
from .evaluate import Case, _csv, _deteriorating_checkpoints, _evaluate, _rebuild_indexes
from .replay_check import _read_previous, _verify_case
from .round8_settings import CHECKPOINTS, MAP_SEEDS, REQUESTED_TIMESTEPS
from .train import ROUND8_CONDITIONS, _read_json


def _cases(root: Path, model: str, *, partial: bool) -> list[Case]:
    directory = root / model
    summary_path = directory / "training_summary.json"
    summary = _read_json(summary_path) if summary_path.is_file() else {}
    completed = summary.get("status") == "success"
    if not completed and not partial:
        raise ValueError(f"{summary_path}: training must be complete")
    if not summary:
        return []
    if summary["requested_total_timesteps"] != REQUESTED_TIMESTEPS or summary["smoke"]:
        raise ValueError(f"{summary_path}: expected a regular {REQUESTED_TIMESTEPS:,}-transition run")
    if completed and (
        summary["actual_stage_timesteps"] != CHECKPOINTS[-1] or summary["checkpoints"] != list(CHECKPOINTS)
    ):
        raise ValueError(f"{summary_path}: expected all {len(CHECKPOINTS)} PPO rollouts")

    paths = []
    for steps in CHECKPOINTS:
        checkpoint = directory / "checkpoints" / f"{steps:08d}.zip"
        ledger_path = checkpoint.with_suffix(".json")
        if not ledger_path.is_file() and not completed:
            continue  # The trainer publishes the ledger after saving the ZIP.
        ledger = _read_json(ledger_path)
        if ledger["update"]["stage_timesteps"] != steps or ledger["update"]["experiment_id"] != model:
            raise ValueError(f"{ledger_path}: unexpected checkpoint metadata")
        final = steps == CHECKPOINTS[-1] and completed
        if steps == CHECKPOINTS[-1] and not final:
            continue  # Use only final.zip for the last rollout, once published.
        digest = ledger["model_sha256"]
        if final and summary["model_sha256"] != digest:
            raise ValueError(f"{summary_path}: final ZIP hash differs from the last checkpoint")
        paths.append((steps, directory / "final.zip" if final else checkpoint, final, digest))
    if not paths:
        return []

    condition = ROUND8_CONDITIONS[model]
    seed = condition.map_seeds[0]
    config_path = directory / "effective_config.json"
    config = _read_json(config_path)
    saved = config["environment"]
    digest = base_selection().source_sha256
    if (saved["source"]["sha256"] != digest
            or resolve_lookahead_config(saved["lookahead"]) != base_selection().profile.lookahead_config):
        raise ValueError(f"{config_path}: set SCS_TRANSFER_PROFILE to {root / 'input_profile.toml'} "
                         f"(active profile: {BASE_PROFILE})")
    if (config.get("algorithm", "PPO").lower() != "ppo" or config["ppo"]["vec_normalize"] is not False
            or config["ppo"]["rl_seed"] != 0 or saved["action_space"]["type"] != "Box"
            or saved["map_name"] != condition.map_name or saved["scenario_seeds"] != [seed]
            or saved["spawn_speed_kmh"] != condition.speed_kmh):
        raise ValueError(f"{config_path}: unexpected PPO or course settings")

    lane = 2 if seed in X_RIGHT_TURN_SEEDS else 0
    return [
        Case(model, condition.map_name, seed, condition.speed_kmh,
             "comparison_x" if final else "diagnostics", checkpoint, 0, 0,
             suffix="" if final else f"-{steps:08d}", expected_sha256=model_sha256,
             condition=condition, target_lane_number=lane, profile_sha256=digest, x_timesteps=steps)
        for steps, checkpoint, final, model_sha256 in paths
    ]


def _run(root: Path, model: str, *, partial: bool, media_all: bool) -> None:
    directory = root / "evaluation"
    cases = _cases(root, model, partial=partial)
    for case in cases:
        result = _evaluate(case, root, record_media=media_all or case.stage != "diagnostics")
        print(f"{case.id} transitions={case.x_timesteps} end={result['episodes'][0]['termination_reason']} "
              f"reward={result['mean_total_reward']:.3f}", flush=True)

    results = _rebuild_indexes(directory)
    if not media_all and not partial:
        for case in _deteriorating_checkpoints(cases, results):
            _evaluate(case, root, record_media=True)
        results = _rebuild_indexes(directory)

    for case in cases:
        if case.stage == "diagnostics":
            continue
        final = next(result for result in results if result["case_id"] == case.id)
        result_path = directory / case.id / "result.json"
        replay_path = root / "report" / "replay_check.csv"
        previous = _read_previous(replay_path)
        replay = _verify_case(root, case, final, _sha256_file(result_path), previous.get(case.id, {}))
        previous[case.id] = replay
        replay_path.parent.mkdir(exist_ok=True)
        _csv(replay_path, [previous[key] for key in sorted(previous)])
        if replay["replay_matches"] not in (True, "True"):
            raise RuntimeError(f"{case.id}: deterministic replay differed from evaluation")

    _write_json(directory / "status.json", {
        "completed_final_cases": sorted(result["case_id"] for result in results if result["stage"] != "diagnostics"),
        "completed_diagnostic_cases": sorted(result["case_id"] for result in results if result["stage"] == "diagnostics"),
        "evaluation_episodes_per_condition": 1,
        "expected_checkpoints_per_condition": len(CHECKPOINTS),
        "deterministic": True,
    })
    print(f"{model}: {len(cases)}/{len(CHECKPOINTS)} evaluations available", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="one round 8 variant directory")
    parser.add_argument("--model", required=True, choices=MAP_SEEDS)
    parser.add_argument("--partial", action="store_true", help="evaluate checkpoints already published by training")
    parser.add_argument("--media-all", action="store_true", help="render GIFs and plots for all evaluated checkpoints")
    args = parser.parse_args()
    root = args.output_dir.resolve()
    directory = root / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with (directory / ".evaluation.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _run(root, args.model, partial=args.partial, media_all=args.media_all)


if __name__ == "__main__":
    main()
