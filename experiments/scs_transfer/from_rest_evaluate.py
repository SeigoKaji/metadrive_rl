"""Compare the original and extended Round 8 X-course policies from a standing start."""

from __future__ import annotations

import argparse
from dataclasses import replace
import fcntl
from os.path import relpath
from pathlib import Path

import torch

from evaluate import _sha256_file
from input_attribution.reporting import _write_text

from .evaluate import Case, _evaluate, _read_step_trace
from .from_rest_extension import (
    BASELINE_RL_SEED, BASELINE_SPAWN_SPEED_KMH, BASELINE_STEPS, DEFAULT_ROUND8, DIAGNOSTIC_DIR, EXTENSION_STEPS,
    REPLICATION_STEPS, REQUESTED_TIMESTEPS, SPAWN_SPEED_KMH, environment_from_rest,
)
from .report import CSS, escaped, fmt, paragraph, section, table
from .report_assets import write_csv
from .round6_report import _asset, _environment, _reason_name, _require_fields, _url
from .round7_report import MILESTONES, _metrics
from .round8_evaluate import _cases as _round8_cases
from .round8_settings import CHECKPOINTS, MAP_SEEDS, POINTS_VARIANT
from .telemetry import STOP_SPEED_KMH
from .train import _read_json

ROUND8_DIR = DEFAULT_ROUND8 / POINTS_VARIANT.name
FINAL_STEP = EXTENSION_STEPS[-1]
MEDIA_LABELS = {"gif": "走行GIF", "trajectory_plot": "軌跡", "timeseries_plot": "走行記録"}
RESULT_MILESTONES = {key: MILESTONES[key] for key in ("turn_entered", "turn_pass", "success", "strict_success")}
ROW_FIELDS = (
    "direction", "trial", "transitions", "source", "case_id", "map_seed", "target_lane_number",
    "training_initial_speed_kmh", "evaluation_initial_speed_kmh", "actual_reset_speed_kmh",
    "evaluation_seed", "deterministic", "evaluation_episodes", "started", "first_start_time_s", "peak_speed_kmh",
    *RESULT_MILESTONES, "lane_departure", "in_lane_progress_m", "in_lane_progress_change_m",
    "maximum_route_progress_m", "maximum_route_progress_change_m", "first_lane_departure_time_s",
    "time_in_target_lane_ratio", "any_noninitial_stop", "termination_reason", "episode_length",
    "total_reward", "model_sha256", "profile_sha256", "evaluation_json", "step_trace", *MEDIA_LABELS,
)


def _baseline_case(round8_dir: Path, root: Path, direction: str) -> Case:
    trained = _round8_cases(round8_dir, direction, partial=False)[-1]
    # Evaluate the original ZIP directly and keep its location relative to the new output.
    return replace(trained, speed_kmh=SPAWN_SPEED_KMH, suffix="-r8-from-rest",
                   checkpoint=root / relpath(trained.checkpoint, root))


def _extension_cases(
    root: Path, baseline: Case, baseline_config: dict, *, partial: bool, continuation_seed: int | None = None,
) -> list[Case]:
    steps = EXTENSION_STEPS if continuation_seed is None else REPLICATION_STEPS
    requested = REQUESTED_TIMESTEPS if continuation_seed is None else steps[-1]
    seed_fields = {} if continuation_seed is None else {
        "baseline_rl_seed": BASELINE_RL_SEED, "continuation_seed": continuation_seed,
        "initial_collection_seed": (continuation_seed + BASELINE_STEPS) % 2**32,
    }
    model = root / "extension" / baseline.experiment
    summary_path = model / "training_summary.json"
    summary = _read_json(summary_path) if summary_path.is_file() else {}
    complete = summary.get("status") == "success"
    if not complete and not partial:
        raise ValueError(f"{summary_path}: extension training must be complete")
    if not summary:
        return []
    _require_fields(summary, {
        "id": baseline.experiment, "smoke": False, "baseline_timesteps": BASELINE_STEPS,
        "requested_total_timesteps": requested, "speed_kmh": SPAWN_SPEED_KMH, **seed_fields,
    }, summary_path)
    if complete:
        _require_fields(summary, {
            "actual_stage_timesteps": steps[-1], "checkpoints": list(CHECKPOINTS + steps),
            "source_model_sha256": baseline.expected_sha256,
        }, summary_path)

    config_path = model / "effective_config.json"
    if not complete and not config_path.is_file():
        return []  # Training publishes the initial summary before configuring the environment.
    config = _read_json(config_path)
    _require_fields(config, {key: baseline_config[key] for key in ("trial", "evaluation")}, config_path)
    _require_fields(_environment(config), environment_from_rest(_environment(baseline_config)), config_path)
    if seed_fields:
        _require_fields(config["continuation"], seed_fields, config_path)
    baseline_ppo = baseline_config["ppo"]
    _require_fields(config["ppo"], {
        **baseline_ppo, "learning_rate": baseline_ppo["learning_rate_final"], "learning_rate_schedule": "constant",
        "planned_rollouts": len(CHECKPOINTS) + len(steps),
        "rl_seed": baseline_ppo["rl_seed"] if continuation_seed is None else continuation_seed,
    }, config_path)
    checkpoints = model / "checkpoints"
    start_zip = checkpoints / f"{BASELINE_STEPS:08d}.zip"
    if _sha256_file(start_zip) != baseline.expected_sha256:
        raise ValueError(f"{start_zip}: the extension did not start from the Round 8 final ZIP")

    condition = replace(baseline.condition, speed_kmh=SPAWN_SPEED_KMH, requested_total_timesteps=requested)
    suffix = "-from-rest" if continuation_seed is None else f"-from-rest-seed-{continuation_seed}"
    cases = []
    for step in steps:
        final = step == steps[-1]
        if final and not complete:
            continue  # Publish the last evaluation against final.zip.
        checkpoint = checkpoints / f"{step:08d}.zip"
        ledger_path = checkpoint.with_suffix(".json")
        if not complete and not ledger_path.is_file():
            continue  # The ledger is published after the model ZIP.
        ledger = _read_json(ledger_path)
        _require_fields(ledger["update"], {"experiment_id": baseline.experiment, "stage_timesteps": step}, ledger_path)
        digest = ledger["model_sha256"]
        if final:
            _require_fields(summary, {"model_sha256": digest}, summary_path)
            if _sha256_file(checkpoint) != digest:
                raise ValueError(f"{checkpoint}: final checkpoint ZIP differs from its ledger")
            checkpoint = model / "final.zip"
        cases.append(replace(
            baseline, checkpoint=checkpoint, stage="comparison_x" if final else "diagnostics",
            condition=condition, suffix=f"{suffix}-{step:08d}", expected_sha256=digest, x_timesteps=step,
        ))
    return cases


def _metric_row(root: Path, report: Path, case: Case, result: dict, trial: str, baseline: dict | None = None) -> dict:
    path = root / "evaluation" / case.id / "result.json"
    _require_fields(result, {
        "evaluation_initial_speed_kmh": SPAWN_SPEED_KMH,
        "training_initial_speed_kmh": BASELINE_SPAWN_SPEED_KMH if baseline is None else SPAWN_SPEED_KMH,
    }, path)
    if baseline is not None:
        _require_fields(result, {
            key: baseline[key] for key in ("profile_sha256", "initial_observation", "evaluation_seed",
                                           "action_space_type", "control_dt_s", "physics_dt_s",
                                           "deterministic", "evaluation_episodes")
        }, path)
    trace = _read_step_trace(root, result)
    metrics = _metrics(result, trace, path)
    if trace[0]["speed_kmh"] != SPAWN_SPEED_KMH or metrics["initial_speed_kmh"] != SPAWN_SPEED_KMH:
        raise ValueError(f"{path}: expected a measured reset speed of 0 km/h")
    first_start = next((row for row in trace[1:] if row["speed_kmh"] >= STOP_SPEED_KMH), None)
    source = "round8_final" if baseline is None else (
        "from_rest_final" if case.x_timesteps == FINAL_STEP else "from_rest_checkpoint"
    )
    return {
        "direction": case.experiment, "trial": trial, "transitions": case.x_timesteps, "source": source,
        **{key: result[key] for key in ("case_id", "map_seed", "target_lane_number", "evaluation_initial_speed_kmh",
                                       "training_initial_speed_kmh", "evaluation_seed", "deterministic",
                                       "evaluation_episodes", "model_sha256", "profile_sha256")},
        "actual_reset_speed_kmh": trace[0]["speed_kmh"], "started": first_start is not None,
        "first_start_time_s": first_start["time_s"] if first_start is not None else None,
        **{key: metrics[key] for key in (*RESULT_MILESTONES, "lane_departure", "in_lane_progress_m",
                                        "maximum_route_progress_m", "first_lane_departure_time_s",
                                        "time_in_target_lane_ratio", "any_noninitial_stop", "termination_reason",
                                        "episode_length", "total_reward", "peak_speed_kmh")},
        "evaluation_json": _url(path, report), "step_trace": _url(root / result["step_trace"], report),
        **{key: _url(root / result[key], report) if result[key] else None for key in MEDIA_LABELS},
    }


def _write_report(directory: Path, rows: list[dict]) -> None:
    csv = directory / "extension_checkpoints.csv"
    write_csv(csv, rows, ROW_FIELDS)
    milestones = {"started": "発進", **RESULT_MILESTONES}
    headings = (
        "コース", "試験", "通算遷移数", "学習初速 (km/h)", "実測評価初速 (km/h)", *milestones.values(),
        "車線逸脱", "逸脱前進捗 (m)", "基準との差 (m)", "最大進捗 (m)", "基準との差 (m)", "終了理由", "記録",
    )

    def display(row):
        cells = [row["direction"], row["trial"], row["transitions"], row["training_initial_speed_kmh"],
                 row["actual_reset_speed_kmh"], *(row[key] for key in milestones),
                 row["lane_departure"], row["in_lane_progress_m"], row.get("in_lane_progress_change_m"),
                 row["maximum_route_progress_m"], row.get("maximum_route_progress_change_m"),
                 _reason_name(row["termination_reason"])]
        links = {"evaluation_json": "評価JSON", **MEDIA_LABELS}
        media = " · ".join(f'<a href="{row[key]}">{label}</a>' for key, label in links.items() if row[key])
        return [*(escaped(fmt(cell)) for cell in cells), media]

    coverage = []
    for direction in MAP_SEEDS:
        available = [row for row in rows if row["direction"] == direction and row["source"] != "round8_final"]
        coverage.append((escaped(direction), f"{len(available)}/{len(EXTENSION_STEPS)}",
                         *(str(sum(row[key] for row in available)) for key in milestones)))
    counts = table(("コース", "延長学習の評価済み件数", *milestones.values()), coverage)
    endpoints = [display(row) for row in rows if row["transitions"] in (BASELINE_STEPS, FINAL_STEP)]
    title = "第8回の原因切り分け：PPOの停止状態からの延長学習"
    _write_text(directory / "extension.html", f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{CSS}</style></head><body><main><h1>{title}</h1>
{paragraph("基準は初速30 km/hで学習した第8回の幅256・経路5点の最終モデル。延長はその重みとAdamの状態を引き継ぎ、初速0 km/hで学習した。学習初速列は各時点で最後に使った学習条件を示す。")}
{paragraph("右折Dの第8回の学習率は3e-4から3e-5まで減衰し、延長中は3e-5に固定した。左折Aの学習率は第8回・延長とも3e-4で固定した。")}
{paragraph(f"評価はすべて初速0 km/h、評価 seed 0、各時点で決定論的な1走行。X-R は map seed 0・車線2、X-L は map seed 5・車線0。評価中に速度が{STOP_SPEED_KMH:g} km/hに達した時点を発進とする。")}
<p>{_asset(directory, csv, "チェックポイント CSV")} · {_asset(directory, directory / "baseline_metrics.csv", "第8回モデルの停止状態からの基準評価 CSV")}</p>
{section("coverage", "評価済み件数と到達状況", counts)}
{section("finals", "第8回の最終モデルと延長学習後の最終モデル", table(headings, endpoints))}
{section("checkpoints", "全評価済みチェックポイント", table(headings, map(display, rows)))}
</main></body></html>
""")


def _run(round8_dir: Path, root: Path, *, baseline_only: bool, partial: bool, final_media: bool) -> None:
    report = root / "report"
    report.mkdir(parents=True, exist_ok=True)
    baseline_rows, rows = [], []
    for direction in MAP_SEEDS:
        case = _baseline_case(round8_dir, root, direction)
        reference = _evaluate(case, root, record_media=False)
        baseline_config = _read_json(round8_dir / direction / "effective_config.json")
        trial = baseline_config["trial"]
        baseline = _metric_row(root, report, case, reference, trial)
        baseline_rows.append(baseline)
        rows.append(baseline)
        print(f"{case.id}: {baseline['termination_reason']} reset={baseline['actual_reset_speed_kmh']:g} km/h "
              f"started={baseline['started']} progress={baseline['in_lane_progress_m']:.3f} m", flush=True)
        if baseline_only:
            continue
        for extension in _extension_cases(root, case, baseline_config, partial=partial):
            result = _evaluate(extension, root, record_media=final_media and extension.x_timesteps == FINAL_STEP)
            row = _metric_row(root, report, extension, result, trial, reference)
            for metric in ("in_lane_progress", "maximum_route_progress"):
                row[f"{metric}_change_m"] = row[f"{metric}_m"] - baseline[f"{metric}_m"]
            rows.append(row)
            print(f"{extension.id}: {row['termination_reason']} progress={row['in_lane_progress_m']:.3f} m", flush=True)

    write_csv(report / "baseline_metrics.csv", baseline_rows, ROW_FIELDS)
    if not baseline_only:
        _write_report(report, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round8-dir", type=Path, default=ROUND8_DIR, help="Round 8 selected 256-width route-point output")
    parser.add_argument("--output-dir", type=Path, default=DIAGNOSTIC_DIR,
                        help="Standing-start diagnostics output containing extension/")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline-only", action="store_true", help="evaluate Round 8 weights from a standing start")
    mode.add_argument("--partial", action="store_true", help="evaluate checkpoints already published by training")
    parser.add_argument("--final-media", action="store_true", help="render GIFs and plots for final extension checkpoints")
    args = parser.parse_args()
    round8_dir = args.round8_dir.resolve()
    root = args.output_dir.resolve()
    for previous in (round8_dir, DEFAULT_ROUND8.resolve()):
        if root == previous or previous in root.parents or root in previous.parents:
            parser.error(f"use a separate output directory for standing-start evaluation: {root}")
    directory = root / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with (directory / ".evaluation.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _run(round8_dir, root, baseline_only=args.baseline_only,
             partial=args.partial, final_media=args.final_media)


if __name__ == "__main__":
    main()
