"""Compare five and fifteen fixed route points with PPO and target-speed pedals."""

from __future__ import annotations

import argparse
from collections import defaultdict
from os.path import relpath
from pathlib import Path
from statistics import median

from input_attribution.reporting import _write_text
from project_paths import OUTPUT_DIR

from .compare_weights import _trace
from .report_assets import write_csv
from .round11_followup1_metrics import measure_rollout
from .round11_followup1_replay import BRANCH_DISTANCE_M, _find_branch, _validate_saved_rows
from .round11_followup2_report import _measure
from .round12_evaluate import (
    BRANCH_REPLAY_DIR, CONDITION, CONTROL_ROOT, FINAL, RESET_REPLAY_DIR, TREATMENT_ROOT,
    load_replay, load_saved_evaluation, sources,
)


ORDINARY, TARGET_SPEED = "ppo_ppo", "ppo_speed"
CONTROLLERS = {ORDINARY: "PPOペダル", TARGET_SPEED: "目標速度ペダル"}
DIRECTIONS = {"X-R": "右折", "X-L": "左折"}
OUTER_SIDE = {"X-R": "left", "X-L": "right"}
PERIODS = {"final": "最終", "intermediate": "中間18時点", "all": "全時点"}
GROUPS = ((None, None), (None, "X-R"), (None, "X-L"),
          ("A", "X-R"), ("A", "X-L"), ("D", "X-R"), ("D", "X-L"))
EVENTS = (
    "turn_passed_in_target_lane", "turn_entered", "turn_passed", "first_departure_outer",
    "first_departure_outer_after_entry", "timeout", "stopped_until_timeout", "branch_reached",
    "branch_in_target_lane", "lane_kept_through_branch", "intervention_applied",
    "intervention_not_applied", "reached_10m", "approach_10m_overspeed", "approach_deceleration",
    "new_deceleration_in_30m", "approach_deceleration_with_entry", "approach_deceleration_without_entry",
    "early_deceleration_short_of_30m_stopped_until_timeout",
)
VALUES = (
    "approach_deceleration_distance_m", "new_deceleration_in_30m_distance_m", "approach_10m_speed_kmh",
    "approach_10m_target_kmh", "approach_10m_signed_error_kmh", "approach_10m_overspeed_kmh",
    "entry_speed_kmh", "entry_target_kmh", "entry_signed_error_kmh",
)
DECELERATION_PHASES = {
    "before_entry": ("approach",), "after_entry": ("turn", "after_exit"),
    "entry_unresolved": ("entry_not_reached",), "undetected": ("none",),
}


def _episode_metrics(rows, result, profile, direction):
    metrics = _measure(rows, result, profile)
    detail = measure_rollout(rows, branch_step=0, termination_reason=metrics["termination_reason"])
    departure = detail["first_lane_departure"]
    departure_side = departure["direction"] if departure else None
    departure_step = departure["step"] if departure else None
    entry = metrics["entry_step"]
    outer = departure_side == OUTER_SIDE[direction]
    approach_10m_step = metrics["approach_10m_step"]
    if approach_10m_step is not None and "target_speed_kmh" in rows[approach_10m_step]:
        metrics["approach_10m_target_source"] = "intervention_profile"
    return {
        **metrics,
        "goal": result["episodes"][0]["success"],
        "stopped_until_timeout": result["episodes"][0]["stopped_until_timeout"],
        "first_departure_side": departure_side, "first_departure_step": departure_step,
        "first_departure_distance_m": None if departure is None else departure["distance_to_entry_m"],
        "first_departure_outer": outer,
        "first_departure_outer_after_entry": outer and entry is not None and departure_step >= entry,
        "approach_10m_overspeed": (metrics["approach_10m_overspeed_kmh"] or 0.0) > 0.0,
    }


def _replay_trace(result, replay, folder):
    adjusted_result = {**result, "step_trace": "steps.jsonl.gz", "episodes": [replay["episode"]]}
    rows = _trace(folder, adjusted_result)
    if rows is None:
        raise FileNotFoundError(folder / adjusted_result["step_trace"])
    return adjusted_result, rows


def _collect(selected, replay_root):
    episodes = []
    for source in selected:
        result, ordinary_rows, provenance = load_saved_evaluation(source)
        folder = source.destination(replay_root)
        replay = load_replay(folder, provenance)
        branch = _find_branch(ordinary_rows)
        applied = branch is not None and branch < len(ordinary_rows) - 1
        if replay["branch_step"] != branch or replay["intervention_applied"] != applied:
            raise ValueError(f"{folder}: replay and ordinary trace disagree on the branch")

        profile = Path(provenance["profile"])
        common = {
            "route_points": source.route_points, "trial": source.trial, "direction": source.direction,
            "x_timesteps": source.timesteps, "is_final": source.timesteps == FINAL, "case_id": source.case_id,
            "branch_reached": branch is not None, "branch_step": branch, "branch_distance_m": replay["branch_distance_m"],
            "branch_in_target_lane": replay["branch_in_target_lane"],
            "lane_kept_through_branch": replay["lane_kept_through_branch"],
            "branch_speed_kmh": None if branch is None else ordinary_rows[branch]["speed_kmh"],
            "ordinary_result": provenance["result"], "replay_result": str(folder / "result.json"),
        }
        ordinary = _episode_metrics(ordinary_rows, result, profile, source.direction)
        intervention, intervention_trace = ordinary, provenance["trace"]
        if applied:
            adjusted_result, adjusted_rows = _replay_trace(result, replay, folder)
            intervention = _episode_metrics(adjusted_rows, adjusted_result, profile, source.direction)
            intervention_trace = str(folder / adjusted_result["step_trace"])

        episodes.extend((
            {**common, "controller": ORDINARY, **ordinary, "intervention_applied": False,
             "intervention_not_applied": False, "intervention_status": "ordinary", "step_trace": provenance["trace"]},
            {**common, "controller": TARGET_SPEED, **intervention, "intervention_applied": applied,
             "intervention_not_applied": not applied, "intervention_status": replay["intervention_status"],
             "step_trace": intervention_trace},
        ))
    return episodes


def _collect_from_reset(selected, replay_root):
    episodes = []
    reset_by_direction = {}
    for source in selected:
        result, _, provenance = load_saved_evaluation(source)
        folder = source.destination(replay_root)
        replay = load_replay(folder, provenance, from_reset=True)
        if (replay["branch_step"] != 0 or not replay["intervention_applied"]
                or replay["verification"]["recorded_applied_steps"] != replay["episode"]["episode_length"]):
            raise ValueError(f"{folder}: expected the target-speed pedal from reset through termination")
        adjusted_result, rows = _replay_trace(result, replay, folder)
        reset, first = rows[:2]
        first_target = first["target_speed_before_kmh"]
        first_pedal = first["requested_action"][1]
        reference, reference_target, reference_pedal = reset_by_direction.setdefault(
            source.direction, (reset, first_target, first_pedal),
        )
        _validate_saved_rows([reference], [reset], f"{source.direction} reset")
        if (reset["speed_kmh"] != 0.0 or first_target != reset["target_speed_kmh"]
                or (first_target, first_pedal) != (reference_target, reference_pedal)):
            raise ValueError(f"{folder}: initial speed, target or applied pedal differs")

        episode = replay["episode"]
        tracking = measure_rollout(rows, branch_step=0, termination_reason=episode["termination_reason"])["speed_tracking"]["turn"]
        metrics = _episode_metrics(rows, adjusted_result, Path(provenance["profile"]), source.direction)
        episodes.append({
            "route_points": source.route_points, "trial": source.trial, "direction": source.direction,
            "x_timesteps": source.timesteps, "case_id": source.case_id,
            "reset_speed_kmh": reset["speed_kmh"], "reset_target_speed_kmh": first_target, "first_pedal": first_pedal,
            "pedal_control_steps": replay["verification"]["recorded_applied_steps"],
            **metrics, "turn_tracking_samples": tracking["samples"],
            "turn_tracking_target_samples": tracking["target_samples"],
            "turn_tracking_mae_kmh": tracking["mean_absolute_error_kmh"],
            "step_trace": str(folder / adjusted_result["step_trace"]), "replay_result": str(folder / "result.json"),
        })
    return episodes


def _write_from_reset_report(destination, selected, replay_root):
    episodes = _collect_from_reset(selected, replay_root)
    write_csv(destination / "pedal_from_reset.csv", episodes, ("route_points", "trial", "direction", "x_timesteps"))
    result_fields = ("turn_entered", "turn_passed", "turn_passed_in_target_lane", "first_departure_outer",
                     "first_departure_outer_after_entry", "stopped_until_timeout", "timeout")
    def label(row):
        return _group_label(row), f"{row['route_points']}点"

    def speed(value, *, signed=False):
        return "—" if value is None else format(value, "+.2f" if signed else ".2f")

    stats = [[*label(row), *("○" if row[field] else "—" for field in result_fields)] for row in episodes]
    speeds = [[*label(row), speed(row["approach_10m_speed_kmh"]), speed(row["approach_10m_target_kmh"]),
               speed(row["approach_10m_overspeed_kmh"]), speed(row["entry_speed_kmh"]), speed(row["entry_target_kmh"]),
               speed(row["entry_signed_error_kmh"], signed=True), speed(row["turn_tracking_mae_kmh"]),
               row["turn_tracking_target_samples"]] for row in episodes]
    _write_text(destination / "pedal_from_reset.md", "\n\n".join((
        "# Round 12 ② 補助比較　静止状態から目標速度ペダル",
        "各試験・方向の最終方策を初速0 km/hで開始し、最初の操作から共通のRoach目標速度ペダルを使いました。"
        "それぞれのPPO方策が操舵します。同じコースではリセット時の計測状態、初期目標速度、最初のペダル値が一致します。"
        "以降の目標速度は各走行の現在位置に応じて決まります。",
        _table(("試験・方向", "固定点", "入口到達", "物理通過", "車線維持通過", "初回外側逸脱",
                "入口以降の初回外側逸脱", "停止時間切れ", "時間切れ"), stats),
        "速度の単位はkm/hです。入口誤差は実測−目標です。曲線路面では、入口から出口までのうち路面上で"
        "得られた実測と目標の平均絶対誤差を示します。出口未達の走行は終了までを集計します。"
        "10 m未達などで数値が得られない欄は「—」です。",
        _table(("試験・方向", "固定点", "10 m実速", "10 m目標", "10 m超過", "入口実速", "入口目標", "入口誤差",
                "曲中平均絶対誤差", "曲中計測ステップ数"), speeds),
        "[走行別CSV](pedal_from_reset.csv)",
    )) + "\n")
    return episodes


def _groups(rows):
    for period in PERIODS:
        period_rows = [row for row in rows if period == "all" or row["is_final"] == (period == "final")]
        for trial, direction in GROUPS:
            group = [row for row in period_rows
                     if (trial is None or row["trial"] == trial) and (direction is None or row["direction"] == direction)]
            yield {"period": period, "trial": trial, "direction": direction}, group


def _summary(episodes):
    cohorts = defaultdict(list)
    for row in episodes:
        cohorts[row["route_points"], row["controller"]].append(row)
    summaries = []
    for (points, controller), cohort in cohorts.items():
        for group, rows in _groups(cohort):
            if not rows:
                continue
            counts = {event: sum(bool(row[event]) for row in rows) for event in EVENTS}
            values = {}
            for field in VALUES:
                samples = [row[field] for row in rows if row[field] is not None]
                values.update({f"{field}_n": len(samples), f"{field}_median": median(samples) if samples else None})
            for name, phases in DECELERATION_PHASES.items():
                phase_rows = [row for row in rows if row["first_deceleration_phase"] in phases]
                samples = [row["first_deceleration_distance_m"] for row in phase_rows
                           if row["first_deceleration_distance_m"] is not None]
                counts[f"first_deceleration_{name}"] = len(phase_rows)
                values[f"first_deceleration_{name}_distance_m_median"] = median(samples) if samples else None
                values[f"first_deceleration_{name}_distance_m_n"] = len(samples)
            summaries.append({"route_points": points, "controller": controller, **group, "episodes": len(rows),
                              **counts, **values})
    return summaries


def _pair_rows(episodes):
    comparisons = defaultdict(dict)
    for row in episodes:
        key = (row["trial"], row["direction"], row["x_timesteps"], row["controller"])
        if row["route_points"] in comparisons[key]:
            raise ValueError(f"duplicate comparison row {key}")
        comparisons[key][row["route_points"]] = row
    paired = []
    for (trial, direction, step, controller), comparison in sorted(comparisons.items()):
        base, treatment = comparison[5], comparison[15]
        row = {
            "trial": trial, "direction": direction, "x_timesteps": step, "is_final": step == FINAL,
            "controller": controller, "both_lane_kept_through_branch": bool(
                base["lane_kept_through_branch"] and treatment["lane_kept_through_branch"]
            ),
        }
        for field in (*EVENTS, *VALUES):
            row[f"{field}_5"] = base[field]
            row[f"{field}_15"] = treatment[field]
            if field in VALUES:
                row[f"{field}_delta"] = (
                    None if base[field] is None or treatment[field] is None else treatment[field] - base[field]
                )
        paired.append(row)
    return paired


def _paired_summary(pairs):
    summaries = []
    for controller in CONTROLLERS:
        eligible = [row for row in pairs if row["controller"] == controller]
        for label, cohort in (("all", eligible), ("both_lane_kept_through_branch", [
            row for row in eligible if row["both_lane_kept_through_branch"]
        ])):
            for group, rows in _groups(cohort):
                n = len(rows)
                counts = {}
                for field in ("turn_passed_in_target_lane", "first_departure_outer", "first_departure_outer_after_entry"):
                    transitions = [(row[f"{field}_5"], row[f"{field}_15"]) for row in rows]
                    counts.update({
                        f"{field}_5": sum(before for before, _ in transitions),
                        f"{field}_15": sum(after for _, after in transitions),
                        f"{field}_gained": transitions.count((False, True)),
                        f"{field}_lost": transitions.count((True, False)),
                    })
                summaries.append({"controller": controller, "cohort": label, **group, "pairs": n, **counts})
    return summaries


def _followup1_reference(episodes):
    entered = {(row["trial"], row["direction"], row["x_timesteps"]) for row in episodes
               if row["route_points"] == 5 and row["controller"] == ORDINARY and row["turn_entered"]}
    rows = [row for row in episodes if row["route_points"] == 5 and row["controller"] == TARGET_SPEED
            and (row["trial"], row["direction"], row["x_timesteps"]) in entered]
    right_kept = [row for row in rows if row["direction"] == "X-R" and row["lane_kept_through_branch"]]
    return len(rows), sum(row["turn_passed_in_target_lane"] for row in rows), len(right_kept), sum(
        row["first_departure_outer_after_entry"] for row in right_kept
    )


def _table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in (headers, ["---"] * len(headers), *rows))


def _group_label(row):
    parts = []
    if row["trial"]:
        parts.append(f"試験{row['trial']}")
    if row["direction"]:
        parts.append(DIRECTIONS[row["direction"]])
    return " ".join(parts) or "全体"


def _ratio(numerator, denominator):
    return f"{numerator}/{denominator}" if denominator else "—"


def _measured(row, field, *, signed=False):
    count = row[f"{field}_n"]
    format_spec = "+.2f" if signed else ".2f"
    return f"{row[f'{field}_median']:{format_spec}} ({count})" if count else "— (0)"


def _markdown(summaries, paired, episodes, destination):
    base_n = sum(row["route_points"] == 5 and row["controller"] == ORDINARY for row in episodes)
    selected, passes, right_n, right_outer = _followup1_reference(episodes)
    followup = relpath(OUTPUT_DIR / "round11_followup1_cpu_metadrive/report.md", destination)
    prose = [
        "# Round 12 ② 固定経路点5点と15点の旋回比較",
        "1〜5秒先の時間予測、予測位置ペナルティ重み0.05、MetaDrive標準到達報酬+10、CPU学習の条件をそろえました。"
        "試験A・Dの右折（X-R、seed 0、車線2）と左折（X-L、seed 5、車線0）を、各学習の最終と中間18時点で"
        "決定論的に1走行ずつ評価しました。全時点は固定点数ごとに76走行です。",
        f"目標速度ペダルでは、通常PPO走行で目標車線の経路上の入口まで初めて{BRANCH_DISTANCE_M:g} m以下になった状態で"
        "ペダルだけを切り替えます。操作量は（Roach目標速度−実測速度）÷10 km/hを−1〜1に収めた値です。"
        "両方策が自分の観測でPPO操舵を続けます。30 m未達と終端での初到達は通常走行の結果を集計に用い、"
        "介入できなかった件数にも含めます。各点数の通常走行がそれぞれ切替地点までの状態を決めます。",
        "車線維持通過は、出発から指定経路の道路へ出るまで車線を維持し、カーブの物理的な路面で入口と出口を"
        "順に通った走行です。初回逸脱は出口まで（未通過は終了まで）の最初の逸脱を数え、右折の左側と左折の右側を"
        "外側とします。停止時間切れは通常評価の停止判定を使います。",
        "初減速は、実車速が0.1 m/s²以上の割合で0.3秒以上連続して下がり始めた状態です。"
        "開始距離は経路上で入口より手前を正、通過後を負とします。"
        "入口前の初減速のうち、30 m未達のまま停止時間切れとなった件数を併記します。"
        "10 m地点は、物理入口より手前で入口まで初めて10 m以下になった状態です。"
        "超過量は実測速度−Roach目標速度の正の部分です。距離・速度欄は中央値（計測件数）、速度単位はkm/hです。",
        "[走行別CSV](episodes.csv) · [集計CSV](summary.csv) · [ペア別CSV](paired.csv) · [ペア集計CSV](paired_summary.csv)",
    ]
    for period, label in PERIODS.items():
        rows = [row for row in summaries if row["period"] == period]
        sorts = {group: i for i, group in enumerate(GROUPS)}
        rows.sort(key=lambda row: (sorts[row["trial"], row["direction"]], row["controller"], row["route_points"]))
        results = []
        speeds = []
        deceleration = []
        for row in rows:
            n = row["episodes"]
            condition = [f"{row['route_points']}点", CONTROLLERS[row["controller"]], _group_label(row)]
            results.append([
                *condition, *(_ratio(row[field], n) for field in (
                    "turn_passed_in_target_lane", "turn_entered", "turn_passed", "first_departure_outer",
                    "first_departure_outer_after_entry", "stopped_until_timeout", "timeout", "branch_reached",
                    "branch_in_target_lane", "lane_kept_through_branch",
                )),
                _ratio(row["intervention_not_applied"], n) if row["controller"] == TARGET_SPEED else "—",
            ])
            speeds.append([
                *condition, _ratio(row["reached_10m"], n),
                *(_measured(row, field) for field in VALUES[2:6]),
                _ratio(row["approach_10m_overspeed"], row["approach_10m_overspeed_kmh_n"]),
                *(_measured(row, field) for field in VALUES[6:]),
            ])
            if row["trial"] is None:
                deceleration.append([
                    *condition, n,
                    *(_measured(row, f"first_deceleration_{phase}_distance_m", signed=True)
                      for phase in ("before_entry", "after_entry", "entry_unresolved")),
                    row["first_deceleration_undetected"],
                    row["early_deceleration_short_of_30m_stopped_until_timeout"],
                    _measured(row, "new_deceleration_in_30m_distance_m", signed=True),
                ])
        prose.extend((
            f"## {label}",
            _table(("固定点", "ペダル", "範囲", "車線維持通過", "入口到達", "物理通過", "初回外側逸脱",
                    "入口以降の初回外側逸脱", "停止時間切れ", "時間切れ", "30 m到達", "30 m時に車線内",
                    "30 mまで車線維持", "ペダル切替未実施"), results),
            _table(("固定点", "ペダル", "範囲", "10 m到達", "10 m実速", "10 m目標", "10 m符号付き誤差",
                    "10 m超過", "10 mで実速>目標 / 目標取得", "入口実速", "入口目標", "入口符号付き誤差"), speeds),
            _table(("固定点", "ペダル", "範囲", "母数", "入口前の初減速 m", "進入後の初減速 m",
                    "物理入口を確認できない区間の初減速 m", "初減速の検出なし", "入口前初減速かつ30 m未達で停止時間切れ",
                    "30 m以内の新規減速 m"), deceleration),
        ))
        if period == "intermediate":
            prose.append("![各方策の学習時点別の通過と初回外側逸脱](checkpoints.png)")

    pair_rows = []
    for row in paired:
        if row["controller"] != TARGET_SPEED or row["trial"] is not None:
            continue
        condition = "全ペア" if row["cohort"] == "all" else "両方が30 mまで車線維持"
        pair_rows.append([
            PERIODS[row["period"]], condition, _group_label(row), row["pairs"],
            *(f"{row[f'{field}_5']} → {row[f'{field}_15']}"
              for field in ("turn_passed_in_target_lane", "first_departure_outer", "first_departure_outer_after_entry")),
            row["turn_passed_in_target_lane_gained"], row["turn_passed_in_target_lane_lost"],
        ])
    prose.extend((
        "## 目標速度ペダルのチェックポイント対応比較",
        "同じ試験・方向・学習時点をペアにしました。『両方が30 mまで車線維持』は、両方とも30 mに達し、"
        "出発から分岐状態まで車線を維持したペアの結果です。",
        _table(("時点", "対象", "範囲", "ペア数", "車線維持通過 5→15", "初回外側逸脱 5→15",
                "入口以降の初回外側逸脱 5→15", "新たに通過", "通過しなくなった"), pair_rows),
        "## Round 11 追実験①との照合",
        f"追①と同じ通常PPOで物理入口へ達した5点の{selected}/{base_n}走行に限ると、"
        f"目標速度ペダルでの車線維持通過は{passes}/{selected}件です。"
        f"分岐まで車線を維持していた右折の入口以降の初回外側逸脱は{right_outer}/{right_n}件です。"
        f" [Round 11 追実験①]({followup})",
    ))
    return "\n\n".join(prose) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-root", type=Path, default=CONTROL_ROOT)
    parser.add_argument("--treatment-root", type=Path, default=TREATMENT_ROOT)
    parser.add_argument("--replay-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--pedal-from-reset", action="store_true", help="Report the separate final-policy comparison from reset")
    args = parser.parse_args()
    control, treatment = args.control_root.resolve(), args.treatment_root.resolve()
    mode_dir = RESET_REPLAY_DIR if args.pedal_from_reset else BRANCH_REPLAY_DIR
    replay_root = (args.replay_root or treatment / mode_dir).resolve()
    destination = (args.output_dir or treatment / "report").resolve()
    if any(destination.is_relative_to(root) or root.is_relative_to(destination) for root in (
        control, treatment / CONDITION, replay_root,
    )):
        parser.error("Select a report output that is separate from the evaluation and replay inputs.")
    if args.pedal_from_reset:
        episodes = _write_from_reset_report(destination, sources(control, treatment, checkpoints=(FINAL,)), replay_root)
        print(f"Pedal-from-reset report saved to {destination} ({len(episodes)} final policies)")
        return
    episodes = _collect(sources(control, treatment), replay_root)
    summaries = _summary(episodes)
    pairs = _pair_rows(episodes)
    paired = _paired_summary(pairs)
    write_csv(destination / "episodes.csv", episodes, ("route_points", "controller", "trial", "direction", "x_timesteps"))
    write_csv(destination / "summary.csv", summaries, ("route_points", "controller", "period", "trial", "direction"))
    write_csv(destination / "paired.csv", pairs, ("controller", "trial", "direction", "x_timesteps"))
    write_csv(destination / "paired_summary.csv", paired, ("controller", "cohort", "period", "trial", "direction"))
    from .round12_figure import draw_checkpoints

    draw_checkpoints(destination)
    _write_text(destination / "report.md", _markdown(summaries, paired, episodes, destination))
    print(f"Report saved to {destination} ({len(episodes)} episode rows, {len(pairs)} pairs)")


if __name__ == "__main__":
    main()
