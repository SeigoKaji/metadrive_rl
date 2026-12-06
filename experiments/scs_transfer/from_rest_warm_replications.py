"""Compare one left-turn continuation seed with seed 0 at 15 added rollouts."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path

from .from_rest_extension import (
    BASELINE_RL_SEED, BASELINE_STEPS, DEFAULT_ROUND8, DIAGNOSTIC_DIR, REPLICATION_MODEL, REPLICATION_SEEDS,
    REPLICATION_STEPS, replication_root,
)
from .round8_settings import POINTS_VARIANT, ROLLOUT_SIZE


def _entry_fields(root, result, row) -> dict:
    from .evaluate import _read_step_trace

    trace = _read_step_trace(root, result)
    entry = next((current for previous, current in zip(trace, trace[1:])
                  if previous["turn_phase"] == "before" and current["turn_footprint"]), None)
    if row["turn_entered"] != (entry is not None):
        raise ValueError(f"{result['case_id']}: turn-entry metric differs from its trace")
    return {
        "entry_in_lane_without_prior_departure": entry is not None and all(
            step["in_target_lane"] is True for step in trace[:entry["step"] + 1]
        ),
        "first_entry_time_s": entry["time_s"] if entry is not None else None,
        "first_entry_progress_m": entry["route_s_m"] - trace[0]["route_s_m"] if entry is not None else None,
    }


def _evaluate(round8_dir: Path, root: Path, seed: int, *, partial: bool, final_media: bool) -> None:
    from torch import set_num_threads

    from evaluation_results import _write_json

    from .evaluate import _evaluate as evaluate_case
    from .from_rest_evaluate import ROW_FIELDS, _baseline_case, _extension_cases, _metric_row
    from .report_assets import write_csv
    from .round6_report import _require_fields
    from .train import _read_json

    set_num_threads(1)
    baseline = _baseline_case(round8_dir, root, REPLICATION_MODEL)
    settings = _read_json(round8_dir / REPLICATION_MODEL / "effective_config.json")
    trial = settings["trial"]
    cases = _extension_cases(root, baseline, settings, partial=partial, continuation_seed=seed)
    control = _extension_cases(DIAGNOSTIC_DIR, baseline, settings, partial=False)
    control = [case for case in control if case.x_timesteps in REPLICATION_STEPS]
    report = root / "report"
    report.mkdir(exist_ok=True)
    reference = evaluate_case(baseline, root, record_media=False)
    baseline_row = _metric_row(root, report, baseline, reference, trial)

    def row_for(case_root, case, result, continuation_seed):
        model_row = baseline_row if continuation_seed is None else _metric_row(
            case_root, report, case, result, trial, reference,
        )
        if continuation_seed is not None:
            for metric in ("in_lane_progress", "maximum_route_progress"):
                model_row[f"{metric}_change_m"] = model_row[f"{metric}_m"] - baseline_row[f"{metric}_m"]
        if continuation_seed == seed:
            model_row["source"] = (
                "warm_replication_final" if case.x_timesteps == REPLICATION_STEPS[-1] else "warm_replication_checkpoint"
            )
        additional = case.x_timesteps - BASELINE_STEPS
        return {
            **model_row, "baseline_rl_seed": BASELINE_RL_SEED, "continuation_seed": continuation_seed,
            "additional_rollouts": additional // ROLLOUT_SIZE, "additional_transitions": additional,
            **_entry_fields(case_root, result, model_row),
        }

    control_rows = []
    for case in control:
        path = DIAGNOSTIC_DIR / "evaluation" / case.id / "result.json"
        saved = _read_json(path)
        _require_fields(saved, {**case.metadata(DIAGNOSTIC_DIR), "model_sha256": case.expected_sha256}, path)
        control_rows.append(row_for(DIAGNOSTIC_DIR, case, saved, 0))

    replication_rows = []
    for case in cases:
        result = evaluate_case(case, root, record_media=final_media and case.x_timesteps == REPLICATION_STEPS[-1])
        row = row_for(root, case, result, seed)
        replication_rows.append(row)
        print(f"{case.id}: {row['additional_rollouts']}/{len(REPLICATION_STEPS)} rollouts "
              f"entry_in_lane={row['entry_in_lane_without_prior_departure']} "
              f"progress={row['in_lane_progress_m']:.3f} m", flush=True)

    rows = [row_for(root, baseline, reference, None), *control_rows, *replication_rows]
    added_fields = ("baseline_rl_seed", "continuation_seed", "additional_rollouts", "additional_transitions",
                    "entry_in_lane_without_prior_departure", "first_entry_time_s", "first_entry_progress_m")
    write_csv(report / "warm_replication_checkpoints.csv", rows, (*ROW_FIELDS, *added_fields))
    _write_json(report / "warm_replication_summary.json", {
        "baseline_rl_seed": BASELINE_RL_SEED, "continuation_seed": seed, "evaluation_seed": reference["evaluation_seed"],
        "map_seed": baseline.map_seed, "target_lane_number": baseline.target_lane_number,
        "evaluated_checkpoints": {"seed_0": len(control_rows), f"seed_{seed}": len(replication_rows)},
        "matched_cumulative_transitions": REPLICATION_STEPS[-1], "matched_additional_rollouts": len(REPLICATION_STEPS),
        "matched": {f"seed_{candidate}": next((row for row in group if row["transitions"] == REPLICATION_STEPS[-1]), None)
                    for candidate, group in ((0, control_rows), (seed, replication_rows))},
        "first_in_lane_entry_rollout": {
            f"seed_{candidate}": next((row["additional_rollouts"] for row in group
                                      if row["entry_in_lane_without_prior_departure"]), None)
            for candidate, group in ((0, control_rows), (seed, replication_rows))
        },
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuation-seed", required=True, type=int, choices=REPLICATION_SEEDS)
    parser.add_argument("--round8-dir", type=Path, default=DEFAULT_ROUND8 / POINTS_VARIANT.name)
    parser.add_argument("--partial", action="store_true", help="Evaluate only published continuation checkpoints")
    parser.add_argument("--final-media", action="store_true", help="Render media for the final continuation checkpoint")
    args = parser.parse_args()
    root = replication_root(args.continuation_seed).resolve()
    profile = root / "extension" / "input_profile.toml"
    if not profile.is_file():
        parser.error(f"Prepare the matching continuation before evaluating it: {profile}")
    os.environ["SCS_TRANSFER_PROFILE"] = str(profile)
    with (root / ".evaluation.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _evaluate(args.round8_dir.resolve(), root, args.continuation_seed,
                  partial=args.partial, final_media=args.final_media)


if __name__ == "__main__":
    main()
