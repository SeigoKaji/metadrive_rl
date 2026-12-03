"""Summarize the controls that were applied in each final trajectory."""

from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import mean

from .report_assets import read_csv, write_csv


def behavior_section(root: Path, final: dict) -> str:
    from .report import escaped, fmt, link, paragraph, table

    replay = {r["case_id"]: r for r in read_csv(root / "report/replay_check.csv")}
    records = []
    traces = {}
    for case, result in final.items():
        with gzip.open(root / result["step_trace"], "rt", encoding="utf-8") as stream:
            reset = json.loads(next(stream))
            rows = [json.loads(line) for line in stream]
        continuous = result.get("action_space_type") == "Box"
        actions = None if continuous else dict(sorted(Counter(r["action_id"] for r in rows).items()))
        traces[case] = [
            (r["requested_action"] if continuous else r["action_id"], r["x_m"], r["y_m"], r["speed_kmh"])
            for r in rows
        ]
        turns = [r for r in rows if r["region"] == "turn"]
        episode = result["episodes"][0]
        n = len(rows)
        end = rows[-1]
        terminal_stop = next((stop for stop in episode["stops"]
                              if episode["stopped_until_timeout"] and stop["last_step"] == n), {})
        repeated = replay.get(case, {})
        verified_replay = (
            str(repeated.get("replay_matches", "")).casefold() in {"true", "1"}
            and repeated.get("model_sha256") == result["model_sha256"]
        )
        records.append({
            "case_id": case, "experiment": result["experiment_id"], "map": result["map"],
            "seed": result["map_seed"],
            "initial_speed_kmh": reset["speed_kmh"], "steps": n,
            "action_space_type": "Box" if continuous else "Discrete", "action_counts": actions,
            "straight_full_throttle_steps": sum(
                r["accelerator"] == 1 and r["steering"] == 0 and r["brake"] == 0 for r in rows
            ),
            "full_throttle_steps": sum(r["accelerator"] == 1 and r["brake"] == 0 for r in rows),
            "neutral_steps": sum(r["accelerator"] == 0 and r["brake"] == 0 and r["steering"] == 0 for r in rows),
            "steering_steps": sum(r["steering"] != 0 for r in rows),
            "accelerating_steps": sum(r["accelerator"] > 0 for r in rows),
            "braking_steps": sum(r["brake"] > 0 for r in rows),
            "mean_abs_steering": mean(abs(r["steering"]) for r in rows),
            "mean_accelerator": mean(r["accelerator"] for r in rows),
            "mean_brake": mean(r["brake"] for r in rows),
            "turn_steps": len(turns), "turn_steering_steps": sum(r["steering"] != 0 for r in turns),
            "approach_speed_delta_kmh": result.get("approach_speed_delta_kmh"),
            "entry_speed_kmh": result.get("turn_enter_speed_kmh"),
            "recovery_speed_delta_kmh": result.get("recovery_speed_delta_kmh"),
            "last_speed_kmh": end["speed_kmh"], "last_lateral_offset_m": end["lateral_offset_m"],
            "has_lane_departure": episode["lane_departure"], "turn_pass": episode["turn_pass"],
            "finish": episode["termination_reason"],
            "terminal_stop_region": terminal_stop.get("region"),
            "terminal_stop_route_s_m": terminal_stop.get("route_s_m"),
            "out_of_road_inputs": repeated.get("end_active_out_of_road_inputs", "") if verified_replay else "",
        })
    csv_path = root / "report/policy_actions.csv"
    write_csv(csv_path, records, ("case_id", "experiment", "seed", "steps"))
    if not records:
        return paragraph("最終モデルの走行ログを取得待ちです。")
    parts = []
    p = [r for r in records if r["experiment"] == "P"]
    if p and all(r["straight_full_throttle_steps"] == r["steps"] for r in p):
        n = sum(r["steps"] for r in p)
        parts.append(paragraph(
            f"Pは評価済み{len(p)}道路の合計{n}決定すべてで直進・全加速を選択しました。"
            f"旋回区間で観測した{sum(r['turn_steps'] for r in p)}決定でも操舵は0でした。"
            f"終端の実速度は{min(r['last_speed_kmh'] for r in p):.2f}～"
            f"{max(r['last_speed_kmh'] for r in p):.2f} km/hです。"
        ))
    inside = sorted(r["seed"] for r in p if r["finish"] == "out_of_road" and not r["has_lane_departure"])
    if inside:
        parts.append(paragraph(
            f"SCSシード{'・'.join(map(str, inside))}では車体中心が最後まで指定車線の許容幅内にありました。"
            "道路逸脱の終了判定には車体と実線の接触も含まれます。再走行で照合した終端の判定入力を表に示します。"
        ))
    sxs = [r for r in records if r["map"] == "SXS"]
    a = [r for r in sxs if r["experiment"].startswith("A-")]
    if a and all(r["neutral_steps"] == r["steps"] for r in a):
        parts.append(paragraph(f"最終Aの評価済み{len(a)}条件では、全決定が中立入力（操舵0・アクセル0・ブレーキ0）でした。"))
    c = [r for r in sxs if r["experiment"].startswith("C-")]
    if c and all(r["full_throttle_steps"] == r["steps"] for r in c):
        parts.append(paragraph(f"最終CのSXS評価済み{len(c)}条件では、全決定でアクセル1・ブレーキ0でした。"))
    regions = {"initial": "初期位置", "before": "進入前", "turn": "旋回内", "after": "通過後"}
    stops = [
        f"{r['experiment']}（初速{r['initial_speed_kmh']:.0f} km/h、{regions[r['terminal_stop_region']]}、"
        f"経路位置{r['terminal_stop_route_s_m']:.2f} m）"
        for r in sxs if r["terminal_stop_region"] in regions
    ]
    if stops:
        parts.append(paragraph("停止が時間切れまで続いたSXS条件は" + "、".join(stops) + "です。"))
    for r in sxs:
        training = read_csv(root / r["experiment"] / "training_episodes.csv")
        successes = sum(ep["termination_reason"] == "success" for ep in training)
        if successes and r["finish"] != "success":
            parts.append(paragraph(f"{r['experiment']}の学習中には終了した{len(training):,}エピソードのうち"
                                   f"{successes}件がゴール到達でした。最終方策の決定論的なSXS走行の終了理由は"
                                   f"{r['finish']}です。学習中の値には探索中の行動も含まれます。"))
    show_means = any(r["action_space_type"] == "Box" for r in records)
    mean_headers = ("平均絶対操舵", "平均アクセル", "平均ブレーキ") if show_means else ()
    headers = ("条件", "全決定", "直進・全加速", "操舵あり", "ブレーキあり", *mean_headers, "旋回中の操舵あり / 決定数",
               "進入速度 [km/h]", "終了速度 [km/h]", "終端の中心横偏差 [m]", "道路逸脱の判定入力")
    entries = [
        (escaped(r["case_id"]), str(r["steps"]), str(r["straight_full_throttle_steps"]), str(r["steering_steps"]),
         str(r["braking_steps"]),
         *(fmt(r[key]) for key in ("mean_abs_steering", "mean_accelerator", "mean_brake") if show_means),
         f"{r['turn_steering_steps']} / {r['turn_steps']}", fmt(r["entry_speed_kmh"]),
         fmt(r["last_speed_kmh"]), fmt(r["last_lateral_offset_m"]), escaped(r["out_of_road_inputs"] or "—"))
        for r in records
    ]
    parts.extend((paragraph("操作の回数・平均は1エピソードで実際に適用された指令から集計します。"
                            "旋回中の集計は物理的な旋回・交差点領域内に限定しました。"),
                  table(headers, entries), "<p>" + link(csv_path, root, "各操作回数・進入前後の速度変化 CSV") + "</p>"))
    pairs = []
    for case, result in final.items():
        if result["stage"] != "retention_scs":
            continue
        baseline = f"P-SCS-{result['map_seed']}"
        if baseline not in traces:
            continue
        p_trace, c_trace = traces[baseline], traces[case]
        first_difference = next((i for i, (a, b) in enumerate(zip(p_trace, c_trace), 1)
                                 if a != b), None)
        if first_difference is None and len(p_trace) != len(c_trace):
            first_difference = min(len(p_trace), len(c_trace)) + 1
        pairs.append({"source": baseline, "after": case, "classification": result["classification"],
                      "p_steps": len(p_trace), "c_steps": len(c_trace),
                      "first_different_step": first_difference, "identical": first_difference is None})
    if pairs:
        paired_path = root / "report/paired_scs_trajectories.csv"
        write_csv(paired_path, pairs, ("source", "after", "classification", "identical"))
        identical = sum(r["identical"] for r in pairs)
        parts.append(paragraph(f"同じSCSシードでPとCの操作指令、位置(x, y)、速度、長さを照合すると、"
                               f"比較済み{len(pairs)}組のうち{identical}組が全ステップで完全一致しました。"))
        parts.append("<p>" + link(paired_path, root, "シード別に走行が一致したか・最初に異なるステップ CSV") + "</p>")
    geometry = {(r["map_name"], int(r["map_seed"])): r
                for r in read_csv(root / "geometry/summary.csv")}
    for model in sorted({r["experiment_id"] for r in final.values() if r["stage"] == "retention_scs"}):
        tested = [r for r in final.values() if r["experiment_id"] == model and r["map"] == "SCS"]
        passed = sorted((r for r in tested if r["turn_pass_rate"]), key=lambda r: r["map_seed"])
        if len(tested) != 5 or not passed:
            continue
        descriptions = []
        for result in passed:
            seed = result["map_seed"]
            road = geometry[("SCS", seed)]
            direction = "右" if road["turn_direction"] == "right" else "左"
            descriptions.append(f"シード{seed}（{direction}、半径{float(road['turn_radius_m']):.1f} m）")
        parts.append(paragraph(f"{model}がSCSで通過した道路は" + "、".join(descriptions) + "です。"
                               "この5道路では旋回方向と半径の組合せが異なり、方向と半径の効果を個別には推定できません。"))
        metric_headers = ("SCSシード", "進入前10 mの速度差", "進入速度", "旋回内最低速度", "出口速度",
                          "退出後10 mの速度差", "指定車線内の時間比", "終了理由")
        metric_rows = [(str(r["map_seed"]), *(fmt(r.get(k)) for k in (
            "approach_speed_delta_kmh", "turn_enter_speed_kmh", "turn_min_speed_kmh", "turn_exit_speed_kmh",
            "recovery_speed_delta_kmh")), f"{r['time_in_target_lane_ratio']:.1%}",
            escaped(r["episodes"][0]["termination_reason"])) for r in sorted(tested, key=lambda r: r["map_seed"])]
        parts.append(paragraph(f"{model}のSCS再評価は初速0 km/h。速度・速度差の単位はkm/hです。"))
        parts.append(table(metric_headers, metric_rows))
    return "".join(parts)
