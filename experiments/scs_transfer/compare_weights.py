"""Compare saved final evaluations for two SCS transfer reward weights."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

from input_attribution.reporting import _write_text

from .report import CLASSIFICATION, CSS, REASONS, REGION_LABELS, escaped, fmt, local_path, paragraph, table
from .report_assets import (
    MODEL_IDS, PROJECT, SEEN_SEEDS, evaluation_results, expected_cases, read_json, stored_config, write_csv,
)

PAGE = "weight_comparison.html"
CSV = "weight_comparison.csv"
STAGES = (
    ("pretraining_scs", "事前学習後のSCS"),
    ("comparison_sxs", "SXSの最終評価"),
    ("retention_scs", "追加学習後のSCS再評価"),
)
CONDITION_KEYS = (
    "map", "map_seed", "evaluation_initial_speed_kmh", "evaluation_seed", "deterministic",
    "evaluation_episodes", "control_dt_s", "physics_dt_s", "scs_timesteps", "sxs_timesteps",
    "training_map", "training_map_seeds", "training_initial_speed_kmh", "pretraining_map_seeds",
    "vec_observation_normalization", "vec_reward_normalization", "metrics_version",
)
OUTCOME_KEYS = (
    "success", "strict_success", "turn_pass", "turn_stop", "start_stop", "lane_departure", "termination_reason",
    "episode_length", "time_in_target_lane_ratio", "lateral_offset_rmse_m", "turn_enter_speed_kmh",
    "turn_min_speed_kmh", "required_lateral_accel_mae_mps2", "prediction_error_mean_m",
)
KINEMATICS = ("x_m", "y_m", "heading_rad", "speed_kmh")


def _normalize_settings(config: dict) -> dict:
    environment = config["environment"]
    lookahead = dict(environment["lookahead"])
    lookahead.pop("prediction_reward_weight")
    transfer = dict(config["transfer"])
    transfer.pop("source_model_sha256", None)
    return {
        **{key: value for key, value in config.items() if key not in {"profile", "environment", "transfer"}},
        "environment": {**{key: value for key, value in environment.items() if key != "source"},
                        "lookahead": lookahead},
        "transfer": transfer,
    }


def _different_fields(before, after, prefix: str = "") -> list[str]:
    if before == after:
        return []
    if isinstance(before, dict) and isinstance(after, dict):
        return [
            path for key in sorted(before.keys() | after.keys())
            for path in _different_fields(before.get(key), after.get(key), f"{prefix}.{key}" if prefix else key)
        ]
    return [prefix]


def _compare_settings(baseline: Path, output: Path, weights: tuple) -> tuple[int, list[tuple[str, str]]]:
    inspected = 0
    differences = []
    for model in MODEL_IDS:
        before = read_json(baseline / model / "effective_config.json")
        after = read_json(output / model / "effective_config.json")
        if not before or not after:
            continue
        inspected += 1
        normalized = _normalize_settings(before), _normalize_settings(after)
        differences.extend((model, path) for path in _different_fields(*normalized))
        for side, config, weight in zip(("baseline", "candidate"), (before, after), weights, strict=True):
            if config["environment"]["lookahead"]["prediction_reward_weight"] != weight:
                differences.append((model, f"{side}.prediction_reward_weight"))
    return inspected, differences


def _trace(root: Path, result: dict) -> list[dict] | None:
    path = local_path(root, result.get("step_trace"))
    if path is None:
        return None
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != result["episodes"][0]["episode_length"] + 1 or any(
        row["step"] != step or row["map_seed"] != result["map_seed"] for step, row in enumerate(rows)
    ):
        raise ValueError(f"Incomplete or inconsistent step trace: {path}")
    return rows


def _first_difference(before: list[tuple], after: list[tuple]) -> int | None:
    for step, (left, right) in enumerate(zip(before, after)):
        if left != right:
            return step
    return None if len(before) == len(after) else min(len(before), len(after))


def _compare_traces(before: list[dict], after: list[dict]) -> dict:
    actions = [[(row["action_id"],) for row in trace] for trace in (before, after)]
    motion = [[tuple(row[key] for key in KINEMATICS) for row in trace] for trace in (before, after)]
    action_step = _first_difference(*actions)
    motion_step = _first_difference(*motion)
    overlap = [math.hypot(a["x_m"] - b["x_m"], a["y_m"] - b["y_m"]) for a, b in zip(before, after)]
    return {
        "action_sequences_identical": action_step is None, "motion_traces_identical": motion_step is None,
        "first_action_difference_step": action_step, "first_motion_difference_step": motion_step,
        "max_position_difference_m_on_shared_steps": max(overlap, default=None),
        "baseline_action_counts": json.dumps(dict(sorted(Counter(value[0] for value in actions[0][1:]).items()))),
        "candidate_action_counts": json.dumps(dict(sorted(Counter(value[0] for value in actions[1][1:]).items()))),
    }


def _case_fields(prefix: str, result: dict | None) -> dict:
    row = {f"{prefix}_available": result is not None}
    episode = result["episodes"][0] if result else {}
    row.update({f"{prefix}_{key}": episode.get(key) for key in OUTCOME_KEYS})
    row[f"{prefix}_stops"] = json.dumps(episode["stops"], ensure_ascii=False) if "stops" in episode else None
    row[f"{prefix}_reward_at_own_weight"] = result.get("mean_total_reward") if result else None
    return row


def _paired_cases(
    baseline: Path, output: Path, before: dict[str, dict], after: dict[str, dict],
) -> list[dict]:
    rows = []
    for identifier, condition in expected_cases().items():
        old, new = before.get(identifier), after.get(identifier)
        row = {**condition, **_case_fields("baseline", old), **_case_fields("candidate", new)}
        if old and new:
            row["evaluation_inputs_match"] = all(
                key in old and key in new and old[key] == new[key] for key in CONDITION_KEYS
            ) and old["status"] == new["status"] == "success" and old["evaluation_episodes"] == 1 and old["deterministic"]
            row["reset_observation_identical"] = (old["initial_observation"] == new["initial_observation"])
            row["lane_time_difference_pp"] = (
                (row["candidate_time_in_target_lane_ratio"] - row["baseline_time_in_target_lane_ratio"]) * 100
            )
            old_trace, new_trace = _trace(baseline, old), _trace(output, new)
            if old_trace is not None and new_trace is not None:
                row.update(_compare_traces(old_trace, new_trace))
        rows.append(row)
    return rows


def _stop_caption(encoded: str | None) -> str:
    if encoded is None:
        return "—"
    stops = json.loads(encoded)
    captions = []
    for stop in stops[:2]:
        label = REGION_LABELS.get(stop["region"], stop["region"])
        captions.append(f"{label} s={fmt(stop['route_s_m'])} m")
    if len(stops) > 2:
        captions.append(f"ほか{len(stops) - 2}件")
    return "、".join(captions) if captions else "なし"


def _outcome(row: dict, prefix: str) -> str:
    if not row[f"{prefix}_available"]:
        return '<span class="note">取得待ち</span>'
    goal = "○" if row[f"{prefix}_success"] else "×"
    turn = "○" if row[f"{prefix}_turn_pass"] else "×"
    reason = row[f"{prefix}_termination_reason"]
    stop = _stop_caption(row[f"{prefix}_stops"])
    return (
        f"到達{goal}・通過{turn}"
        f"<br><small>停止 {escaped(stop)}<br>終了 {escaped(REASONS.get(reason, reason))}</small>"
    )


def _motion_caption(row: dict) -> str:
    if "action_sequences_identical" not in row:
        return "—"
    if row["action_sequences_identical"] and row["motion_traces_identical"]:
        return "行動・軌跡一致"
    actions = row["first_action_difference_step"]
    motion = row["first_motion_difference_step"]
    labels = (f"行動はステップ{actions}から差" if actions is not None else "行動一致",
              f"軌跡はステップ{motion}から差" if motion is not None else "軌跡一致")
    return "<br>".join(labels)


def _stage_table(rows: list[dict], baseline_weight: str, weight: str) -> str:
    def render(row: dict) -> tuple:
        category = " · " + CLASSIFICATION[row["classification"]] if row["map"] == "SCS" else ""
        description = f"初速 {row['evaluation_initial_speed_kmh']} km/h" + category
        label = f"{escaped(row['case_id'])}<br><small>{escaped(description)}</small>"
        lanes = " → ".join(fmt(row.get(f"{side}_time_in_target_lane_ratio"), metric="time_in_target_lane_ratio")
                           for side in ("baseline", "candidate"))
        delta = row.get("lane_time_difference_pp")
        lane_detail = f"<br><small>{fmt(delta, sign=True)} pp</small>" if delta is not None else ""
        return (label, _outcome(row, "baseline"), _outcome(row, "candidate"),
                escaped(lanes) + lane_detail, _motion_caption(row))
    return table(("評価条件", f"重み {baseline_weight}", f"重み {weight}", "車線内時間比", "行動と軌跡"),
                 (render(row) for row in rows))


def _p_checkpoint_summary(before: list[dict], after: list[dict], weights: tuple[str, str]) -> str:
    def by_checkpoint(rows: list[dict]) -> dict:
        return {row["case_id"]: row for row in rows
                if row["experiment_id"] == "P" and row["map"] == "SCS" and row["map_seed"] in SEEN_SEEDS
                and row["status"] == "success" and row["evaluation_episodes"] == 1}

    old, new = by_checkpoint(before), by_checkpoint(after)
    paired = [(old[key], new[key]) for key in sorted(old.keys() & new.keys())
              if all(old[key].get(field) == new[key].get(field) for field in CONDITION_KEYS)]
    if not paired:
        return ""
    counts = []
    for index, weight in enumerate(weights):
        episodes = [pair[index]["episodes"][0] for pair in paired]
        start = sum(bool(episode["start_stop"]) for episode in episodes)
        departed = sum(episode["termination_reason"] == "out_of_road" for episode in episodes)
        counts.append(f"重み{weight}は発進地点で停止{start}件・道路逸脱で終了{departed}件")
    return paragraph(f"Pの途中評価では、学習3シードのうち両重みで揃った同一チェックポイント評価が各{len(paired)}件あり、"
                     + "、".join(counts) + "でした。", note=True)


def _result_summary(
    paired: list[dict], weights: tuple[str, str], diagnostics: tuple[list[dict], list[dict]],
) -> str:
    if len(paired) != len(expected_cases()):
        return ""
    metrics = (
        ("PのSCSで発進地点からの持続停止", "pretraining_scs", "start_stop"),
        ("SXSで旋回通過", "comparison_sxs", "turn_pass"),
        ("SXSでゴール到達", "comparison_sxs", "success"),
        ("追加学習後のSCSで旋回通過", "retention_scs", "turn_pass"),
    )
    rows = []
    for label, stage, metric in metrics:
        members = [row for row in paired if row["stage"] == stage]
        counts = [sum(bool(row[f"{side}_{metric}"]) for row in members) for side in ("baseline", "candidate")]
        rows.append((label, *(f"{count} / {len(members)}" for count in counts)))
    return (table(("最終評価の結果", f"重み {weights[0]}", f"重み {weights[1]}"), rows)
            + _p_checkpoint_summary(*diagnostics, weights))


def _make_page(
    root: Path, rows: list[dict], weights: tuple[str, str], seeds: tuple[int | None, ...],
    inspected: int, differences: list[tuple[str, str]],
    diagnostics: tuple[list[dict], list[dict]],
) -> str:
    paired = [row for row in rows if row["baseline_available"] and row["candidate_available"]]
    paired_count = len(paired)
    outcomes = (
        ("ゴール到達", "success"), ("旋回通過", "turn_pass"),
        ("旋回内停止", "turn_stop"), ("指定車線逸脱", "lane_departure"),
    )
    aggregate = table(("両方取得済みの条件", f"重み {weights[0]}", f"重み {weights[1]}"), (
        (label, *(str(sum(bool(row[f"{side}_{key}"]) for row in paired)) for side in ("baseline", "candidate")))
        for label, key in outcomes
    )) if paired else ""
    sameness = sum(bool(row.get("action_sequences_identical") and row.get("motion_traces_identical")) for row in paired)
    trace_count = sum("action_sequences_identical" in row for row in paired)
    method = paragraph(f"実効設定は {inspected}/9 学習条件を照合しました。")
    if inspected and not differences:
        method = paragraph(f"照合済み {inspected}/9 学習条件では、先読み誤差重みを除く実効設定が一致しました。"
                           "設定ファイルの場所・ハッシュと事前学習モデルのハッシュは照合対象から除きました。")
    if differences:
        field_names = "、".join(f"{model} {key}" for model, key in differences)
        method += paragraph("重み以外の実効設定にも差があります。 " + field_names)
    inconsistent = [row["case_id"] for row in paired
                    if not row["evaluation_inputs_match"] or not row["reset_observation_identical"]]
    if inconsistent:
        method += paragraph("実効評価条件または初期観測に差を検出した条件は " + "、".join(inconsistent) + " です。")
    method += paragraph("マップ・初速・評価条件IDを対応付けた、各重みにつき学習乱数1つ・決定論的評価1走行の比較です。"
                        "集計はこの学習と評価の観測結果を表します。"
                        "総報酬は計算に使う重みごとにCSVに記録し、走行性能の判断は到達・通過・停止・車線の指標で行います。")
    if all(seed is not None for seed in seeds):
        method += paragraph(f"PPO乱数シードは重み {weights[0]} が {seeds[0]}、重み {weights[1]} が {seeds[1]} です。"
                            "停止位置 s は指定経路の始点からの距離です。", note=True)
    if trace_count:
        method += paragraph(f"照合できた {trace_count} 組のうち、全ステップの行動IDと位置・方位・速度が完全一致したのは {sameness} 組です。", note=True)
    navigation = [("weight_comparison.csv", "比較CSV")]
    navigation.extend((filename, label) for filename, label in (
        ("analysis.html", "分析レポート"), ("gifs.html", "走行GIF比較"), ("driving_walkthrough.html", "走行解説"),
    ) if (root / "report" / filename).is_file())
    nav = "".join(f'<a href="{filename}">{label}</a>' for filename, label in navigation)
    body = "".join(
        f"<section><h2>{title}</h2>{_stage_table([row for row in rows if row['stage'] == stage], *weights)}</section>"
        for stage, title in STAGES
    )
    return f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>先読み誤差重み {escaped(weights[0])} と {escaped(weights[1])} の比較</title>
<style>{CSS}</style></head><body>
<header><h1>先読み誤差重み {escaped(weights[0])} と {escaped(weights[1])} の比較</h1><nav>{nav}</nav></header>
<main><p class="summary">両方の最終結果を取得済み {paired_count}/33 条件</p>
{_result_summary(paired, weights, diagnostics)}{method}{aggregate}{body}
</main></body></html>
"""


def build_comparison(baseline: Path, output: Path) -> dict:
    baseline, output = baseline.resolve(), output.resolve()
    if baseline == output or baseline in output.parents or output in baseline.parents:
        raise ValueError("The baseline and output must be separate experiment directories.")
    before, before_diagnostics = evaluation_results(baseline)
    after, after_diagnostics = evaluation_results(output)
    configs = [stored_config(root) for root in (baseline, output)]
    weights = tuple(config.get("environment", {}).get("lookahead", {}).get("prediction_reward_weight")
                    for config in configs)
    seeds = tuple(config.get("ppo", {}).get("rl_seed") for config in configs)
    labels = tuple(str(weight) if weight is not None else "取得待ち" for weight in weights)
    rows = _paired_cases(baseline, output, before, after)
    for row in rows:
        row["baseline_weight"], row["candidate_weight"] = weights
    inspected, differences = _compare_settings(baseline, output, weights)
    directory = output / "report"
    write_csv(directory / CSV, rows, ("case_id", "stage", "map", "map_seed", "evaluation_initial_speed_kmh",
                                      "baseline_weight", "candidate_weight"))
    _write_text(directory / PAGE, _make_page(output, rows, labels, seeds, inspected, differences,
                                            (before_diagnostics, after_diagnostics)))
    paired = [row for row in rows if row["baseline_available"] and row["candidate_available"]]
    return {
        "paired_cases": len(paired), "inspected_training_configs": inspected,
        "unplanned_configuration_differences": differences, "weights": weights,
        "inconsistent_conditions": [row["case_id"] for row in paired
                                    if not row["evaluation_inputs_match"] or not row["reset_observation_identical"]],
        "missing_traces": [row["case_id"] for row in paired if "action_sequences_identical" not in row],
        "html": str(directory / PAGE), "csv": str(directory / CSV),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default=PROJECT / "outputs/scs_transfer_w1", type=Path)
    parser.add_argument("--output-root", default=PROJECT / "outputs/scs_transfer_w0p6", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    status = build_comparison(args.baseline, args.output_root)
    print(json.dumps(status, ensure_ascii=False))
    if args.require_complete and (
        status["paired_cases"] != 33 or status["inspected_training_configs"] != 9
        or any(status[key] for key in ("unplanned_configuration_differences", "inconsistent_conditions", "missing_traces"))
        or None in status["weights"] or status["weights"][0] == status["weights"][1]
    ):
        parser.exit(1, "Comparison requires 33 matched final traces, nine matched settings, and different weights.\n")


if __name__ == "__main__":
    main()
