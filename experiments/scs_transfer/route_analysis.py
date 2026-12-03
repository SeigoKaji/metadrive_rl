"""Compare recorded route boundaries, progress rewards, and prediction errors."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
from html import escape
from itertools import accumulate
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable

from .report_assets import evaluation_results, expected_cases, number, read_json, write_csv


@dataclass(frozen=True, slots=True)
class Boundary:
    s_m: float
    before_lane: str
    after_lane: str
    kind: str


def _boundaries(geometry: dict) -> list[Boundary]:
    lanes = geometry["target_route_lanes"]
    values = accumulate(lane["length_m"] for lane in lanes[:-1])
    boundaries = []
    for distance, before, after in zip(values, lanes, lanes[1:]):
        kind = "turn_entry" if after["radius_m"] else "turn_exit" if before["radius_m"] else "straight_connection"
        boundaries.append(Boundary(distance, str(before["lane_index"]), str(after["lane_index"]), kind))
    return boundaries


def _trajectories(path: Path) -> Iterable[list[dict]]:
    if not path.is_file():
        return
    episode = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["step"] == 0 and episode:
                yield episode
                episode = []
            episode.append(row)
    if episode:
        yield episode


def _num(row: dict, *names: str) -> float | None:
    return next((value for name in names if (value := number(row.get(name))) is not None), None)


def _truth(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    return str(value).lower() in {"1", "true"}


def _subtract(current: float | None, previous: float | None) -> float | None:
    return current - previous if current is not None and previous is not None else None


def _statistics(rows: list[dict], keys: tuple[str, ...]) -> dict:
    result = {}
    for key in keys:
        values = [value for row in rows if (value := row.get(key)) is not None]
        result[f"{key}_samples"] = len(values)
        result[f"{key}_mean"] = fmean(values) if values else None
        result[f"{key}_max_abs"] = max(map(abs, values)) if values else None
    return result


def _lookahead_phase(row: dict, geometry: dict) -> str:
    s = _num(row, "prediction_s_proj_m", "prediction_reference_s_m")
    goal = _num(row, "prediction_s_goal_m", "prediction_goal_s_m")
    if s is None or goal is None or _num(row, "prediction_error_m") is None:
        return "prediction_unavailable"
    start, end = geometry["turn_start_m"], geometry["turn_end_m"]
    if s < start:
        if goal >= start:
            return "approach_preview_reaches_turn"
        return "approach_preview_on_straight"
    if s < end:
        if goal >= end:
            return "turn_preview_reaches_exit"
        return "turn_preview_inside"
    return "after_turn"


def _transitions(
    rows: list[dict], geometry: dict, boundaries: list[Boundary], driving_weight: float | None,
) -> list[dict]:
    result = []
    for previous, current in zip(rows, rows[1:]):
        previous_step, step = int(previous["step"]), int(current["step"])
        s0, s1 = _num(previous, "route_s_m"), _num(current, "route_s_m")
        if step != previous_step + 1 or s0 is None or s1 is None:
            continue
        crossed = [b for b in boundaries if min(s0, s1) < b.s_m <= max(s0, s1)]
        direction = "forward" if s1 > s0 else "reverse" if s1 < s0 else "stationary"
        terminal = bool(_num(current, "reward_terminal")) or _truth(current.get("terminated")) or _truth(current.get("truncated"))
        before_nav = previous.get("navigation_reference_road", "")
        after_nav = current.get("navigation_reference_road", "")
        before_reward_lane = previous.get("reward_lane_index", "")
        after_reward_lane = current.get("reward_lane_index", "")
        nav_switch = before_nav != after_nav if before_nav and after_nav else None
        reward_lane_switch = before_reward_lane != after_reward_lane if before_reward_lane and after_reward_lane else None
        reward_road_switch = before_reward_lane[:2] != after_reward_lane[:2] if before_reward_lane and after_reward_lane else None
        p0, p1 = _num(previous, "reward_progress"), _num(current, "reward_progress")
        previous_terminal = bool(_num(previous, "reward_terminal")) or _truth(previous.get("terminated")) or _truth(previous.get("truncated"))
        e0, e1 = _num(previous, "prediction_error_m"), _num(current, "prediction_error_m")
        in0, in1 = _truth(previous.get("in_target_lane")), _truth(current.get("in_target_lane"))
        x0, y0, x1, y1 = (float(row[field]) for row in (previous, current) for field in ("x_m", "y_m"))
        ds = s1 - s0
        actual_distance = math.hypot(x1 - x0, y1 - y0)
        result.append({
            "step": step, "time_s": _num(current, "time_s", "sim_time_seconds"),
            "region": current.get("region"), "direction": direction,
            "geometry_boundary_count": len(crossed), "geometry_boundary_types": " / ".join(b.kind for b in crossed),
            "boundary_s_m": " / ".join(f"{b.s_m:.6f}" for b in crossed),
            "target_lane_before": " / ".join(b.before_lane for b in crossed),
            "target_lane_after": " / ".join(b.after_lane for b in crossed),
            "navigation_road_before": before_nav, "navigation_road_after": after_nav, "navigation_road_changed": nav_switch,
            "reward_lane_before": before_reward_lane, "reward_lane_after": after_reward_lane,
            "reward_lane_changed": reward_lane_switch, "reward_road_changed": reward_road_switch,
            "route_s_before_m": s0, "route_s_after_m": s1, "route_delta_m": ds,
            "displacement_m": actual_distance, "abs_route_delta_minus_displacement_m": abs(ds) - actual_distance,
            "speed_before_kmh": _num(previous, "speed_kmh"), "speed_after_kmh": _num(current, "speed_kmh"),
            "progress_reward_before": p0, "progress_reward": p1, "driving_weight": driving_weight,
            "dense_progress_change": _subtract(p1, p0) if not terminal and not previous_terminal and step > 1 else None,
            "progress_minus_weighted_route_delta": p1 - driving_weight * ds if not terminal and p1 is not None and driving_weight is not None else None,
            "prediction_error_before_m": e0, "prediction_error_m": e1, "prediction_error_change_m": _subtract(e1, e0),
            "lookahead_phase": _lookahead_phase(current, geometry),
            "prediction_distance_m": _num(current, "prediction_distance_m", "prediction_travel_distance_m"),
            "prediction_reward": _num(current, "reward_prediction"),
            "lateral_accel_reward": _num(current, "reward_lateral_accel"),
            "required_lateral_accel_mps2": _num(current, "required_lateral_accel_mps2"),
            "lateral_before_m": _num(previous, "lateral_offset_m", "lateral_error_m"),
            "lateral_after_m": _num(current, "lateral_offset_m", "lateral_error_m"),
            "target_lane_status_before": in0, "target_lane_status_after": in1,
            "target_lane_status_changed": in0 != in1 if in0 is not None and in1 is not None else None,
            "terminal_transition": bool(terminal),
        })
    boundary_steps = {row["step"] for row in result if _is_boundary(row)}
    for row in result:
        row["near_boundary"] = any(row["step"] + offset in boundary_steps for offset in (-3, -2, -1, 1, 2, 3))
    return result


def _is_boundary(row: dict) -> bool:
    return bool(row["geometry_boundary_count"] or row["navigation_road_changed"] or row["reward_road_changed"])


TRANSITION_METRICS = (
    "route_delta_m", "displacement_m", "abs_route_delta_minus_displacement_m", "speed_after_kmh", "progress_reward",
    "dense_progress_change", "progress_minus_weighted_route_delta", "prediction_error_m", "prediction_error_change_m",
    "target_lane_status_changed", "lateral_after_m", "prediction_distance_m", "prediction_reward", "lateral_accel_reward",
    "required_lateral_accel_mps2",
)


def _transition_group(row: dict) -> str:
    if _is_boundary(row):
        return "boundary"
    if row["reward_lane_changed"]:
        return "same_road_lane_switch"
    return "nearby_no_boundary" if row["near_boundary"] else "other_no_boundary"


def _summaries(records: list[dict], metadata: dict, n_files: int) -> tuple[list[dict], list[dict]]:
    transition_groups = defaultdict(list)
    prediction_groups = defaultdict(list)
    for row in records:
        if row["terminal_transition"]:
            continue
        transition_groups[_transition_group(row)].append(row)
        prediction_groups[row["lookahead_phase"]].append(row)
    transitions = [
        {**metadata, "source_trajectories": n_files, "group": group, "steps": len(steps),
         **_statistics(steps, TRANSITION_METRICS)}
        for group in ("boundary", "same_road_lane_switch", "nearby_no_boundary", "other_no_boundary")
        for steps in (transition_groups[group],)
    ]
    predictions = [
        {**metadata, "source_trajectories": n_files, "group": group, "steps": len(steps),
         **_statistics(steps, TRANSITION_METRICS)}
        for group, steps in sorted(prediction_groups.items())
    ]
    return transitions, predictions


def _display(value: Any) -> str:
    if value is None:
        return "未観測"
    return escape(f"{value:.4f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value))


def _table(rows: list[dict], columns: dict[str, str]) -> str:
    if not rows:
        return "<p>該当する記録はまだありません。</p>"
    heads = "".join(f"<th scope='col'>{escape(label)}</th>" for label in columns.values())
    body = "".join("<tr>" + "".join(f"<td>{_display(row.get(key))}</td>" for key in columns) + "</tr>" for row in rows)
    return f"<div class='table'><table><thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table></div>"


def _report_html(
    directory: Path, transitions: list[dict], predictions: list[dict], events: list[dict], coverage: list[dict],
) -> None:
    tcols = {"case_id": "評価条件", "group": "区間", "steps": "ステップ数",
             "progress_reward_mean": "進捗報酬平均", "route_delta_m_mean": "経路差分平均 [m]",
             "progress_minus_weighted_route_delta_max_abs": "進捗残差最大絶対値",
             "prediction_error_m_mean": "予測誤差平均 [m]", "prediction_error_change_m_max_abs": "予測誤差の最大変化 [m]",
             "target_lane_status_changed_mean": "指定車線内外の切替え割合"}
    pcols = {"case_id": "評価条件", "turn_radius_m": "指定車線半径 [m]", "turn_angle_deg": "角度 [°]",
             "group": "先読み区間", "steps": "ステップ数", "speed_after_kmh_mean": "平均速度 [km/h]",
             "prediction_distance_m_mean": "平均先読み距離 [m]", "prediction_error_m_samples": "誤差有効ステップ数",
             "prediction_error_m_mean": "平均予測誤差 [m]", "prediction_reward_mean": "予測ペナルティ平均",
             "lateral_accel_reward_mean": "横加速度ペナルティ平均"}
    ccols = {"case_id": "評価条件", "state": "評価時系列", "source_trajectories": "対象エピソード数",
             "source_steps": "対象ステップ数", "geometry_crossings": "経路境界通過", "navigation_records": "参照道路IDのある遷移",
             "reward_lane_records": "進捗報酬車線IDのある遷移"}
    measured = sum(row["source_steps"] > 0 for row in coverage)
    geometry_events = sum(row["geometry_boundary_count"] > 0 for row in events)
    host_events = sum(row["navigation_road_changed"] is True for row in events)
    with_progress = [
        row for row in events
        if _is_boundary(row) and row["progress_minus_weighted_route_delta"] is not None
    ]
    example = max(with_progress, key=lambda row: abs(row["progress_minus_weighted_route_delta"]), default=None)
    findings = [f"{measured} 条件で実測時系列を読み込み、固定経路境界をまたぐ遷移を {geometry_events} 件、参照道路IDの切替えを {host_events} 件収録しました。"]
    if example:
        findings.append(
            f"記録した境界遷移で進捗残差の絶対値が最大だったのは {example['case_id']} のステップ {example['step']} です。"
            f"進捗報酬は {_display(example['progress_reward'])}、固定経路の前進量は {_display(example['route_delta_m'])} m、"
            f"走行距離は {_display(example['displacement_m'])} m でした。"
        )
    elif measured:
        findings.append("学習設定で進捗係数を確認できた非終端の境界遷移は未観測です。")
    with_error_change = [
        row for row in events if _is_boundary(row) and row["prediction_error_change_m"] is not None
    ]
    peak_change = max(with_error_change, key=lambda row: abs(row["prediction_error_change_m"]), default=None)
    if peak_change:
        findings.append(
            f"道路境界をまたぐ前後の先読み誤差の変化が最大だったのは {peak_change['case_id']} のステップ {peak_change['step']} です。"
            f"前は {_display(peak_change['prediction_error_before_m'])} m、後は {_display(peak_change['prediction_error_m'])} m でした。"
        )
    notes = "".join(f"<p>{escape(text)}</p>" for text in findings)
    body = f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>道路区間境界と先読み誤差</title><style>
    body{{font:16px/1.65 'Noto Sans CJK JP',system-ui,sans-serif;color:#192834;background:#f9fafb;margin:32px auto;padding:0 20px;max-width:1400px}}
    .table{{overflow:auto;max-height:60vh;border:1px solid #bdcbd6;background:#fff}}table{{border-collapse:collapse;min-width:100%}}
    th,td{{padding:6px 10px;text-align:left;white-space:nowrap;border-bottom:1px solid #dfebf2}}th{{position:sticky;top:0;background:#e7eff3}}
    a{{color:#115f79}} h1,h2{{line-height:1.3}}</style><main>
    <h1>道路区間境界と先読み誤差</h1>{notes}
    <p><a href="boundaries.csv">境界遷移 CSV</a> · <a href="condition_summary.csv">境界前後の集計 CSV</a> · <a href="prediction_by_region.csv">先読み区間別 CSV</a> · <a href="coverage.csv">時系列収録状況 CSV</a> · <a href="../geometry/summary.csv">道路幾何 CSV</a></p>
    <h2>進捗報酬と固定経路の進捗</h2>
    <p>経路を構成する車線の区切りを横切るか、ナビゲーションや進捗報酬が参照する道路IDが変わった遷移を道路境界として記録しました。同一道路内の車線番号の切替えは専用行に掲載しています。境界近傍は同じエピソード内で境界の前後3ステップ以内の非境界遷移です。表の平均は終端遷移を除いた未割引の1ステップ当たりの値です。各イベントはCSVから確認できます。</p>
    <p>進捗残差は実際に使用された進捗報酬から、実効設定の係数と固定経路投影の前進量の積を引いた値です。MetaDriveの進捗は遷移後の参照車線を使って前後位置を投影します。旋回半径の違う隣接車線や経路外への逸脱も残差に影響します。境界の残差や先読み誤差の変化だけでは停止の原因を識別できません。</p>
    {_table([row for row in transitions if row['steps']], tcols)}
    <h2>道路形状と先読み区間</h2>
    <p>予測報酬に使った起点と注視点を固定経路上の距離で区分しました。進入前と旋回中は注視点が次の区間へ届くかどうかを記録しています。未計算ステップの誤差は欠損のまま集計します。速度や操舵も異なるため、道路間の差から半径や交差点構造の効果を単独で推定することはできません。</p>
    {_table(predictions, pcols)}
    <h2>対象と欠損</h2>
    <p>評価時系列として保存された実走行を対象にしています。各条件の評価エピソード総数とは異なる場合があります。条件内で同じ走行が繰り返される場合、記録数を独立な反復数とはみなしません。未学習SCSのデータは評価結果の解析に使っています。</p>
    {_table(coverage, ccols)}</main></html>"""
    temporary = directory / "index.html.tmp"
    temporary.write_text(body, encoding="utf-8")
    temporary.replace(directory / "index.html")


def analyze(output_root: Path) -> None:
    directory = output_root / "route_analysis"
    directory.mkdir(parents=True, exist_ok=True)
    final, diagnostics = evaluation_results(output_root)
    conditions = {**expected_cases(), **final, **{row["case_id"]: row for row in diagnostics}}
    events, transitions, predictions, coverage = [], [], [], []

    @lru_cache(maxsize=None)
    def driving_weight(experiment_id: str) -> float | None:
        config = read_json(output_root / experiment_id / "effective_config.json")
        return number(config.get("environment", {}).get("host", {}).get("driving_reward"))

    @lru_cache(maxsize=None)
    def read_geometry(map_name: str, seed: int) -> dict:
        return read_json(output_root / "geometry" / f"{map_name}_{seed}.json")

    for case_id, condition in conditions.items():
        name, seed = condition["map"], condition["map_seed"]
        geometry = read_geometry(name, seed)
        metadata = {
            "case_id": case_id, "map": name, "map_seed": seed, "experiment_id": condition["experiment_id"],
            "evaluation_speed_kmh": condition["evaluation_initial_speed_kmh"], "classification": condition["classification"],
            "turn_radius_m": geometry.get("turn_radius_m"), "turn_angle_deg": geometry.get("turn_angle_deg"),
        }
        n_files = 0
        records = []
        trace = condition.get("step_trace")
        if geometry and trace:
            boundaries = _boundaries(geometry)
            weight = driving_weight(condition["experiment_id"])
            path = output_root / trace
            for ordinal, trajectory in enumerate(_trajectories(path), 1):
                n_files += 1
                for row in _transitions(trajectory, geometry, boundaries, weight):
                    records.append({
                        **metadata, "trajectory": trace, "episode": trajectory[0].get("episode", ordinal), **row,
                    })
        current_events = [row for row in records if _is_boundary(row) or row["reward_lane_changed"]]
        events.extend(current_events)
        ts, ps = _summaries(records, metadata, n_files)
        transitions.extend(ts)
        predictions.extend(ps)
        coverage.append({
            **metadata, "state": "取得済み" if records else "道路幾何なし" if not geometry else "未観測",
            "source_trajectories": n_files, "source_steps": len(records),
            "geometry_crossings": sum(bool(row["geometry_boundary_count"]) for row in current_events),
            "navigation_records": sum(row["navigation_road_changed"] is not None for row in records),
            "reward_lane_records": sum(row["reward_lane_changed"] is not None for row in records),
        })
    leading = ("case_id", "map", "map_seed", "experiment_id", "evaluation_speed_kmh", "classification")
    write_csv(directory / "boundaries.csv", events, leading + ("trajectory", "episode", "step", "geometry_boundary_types"))
    write_csv(directory / "condition_summary.csv", transitions, leading + ("group", "steps"))
    write_csv(directory / "prediction_by_region.csv", predictions, leading + ("group", "steps"))
    write_csv(directory / "coverage.csv", coverage, leading + ("state", "source_trajectories", "source_steps"))
    _report_html(directory, transitions, predictions, events, coverage)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-root", type=Path, default=Path("outputs/scs_transfer"))
    analyze(cli.parse_args().output_root)


if __name__ == "__main__":
    main()
