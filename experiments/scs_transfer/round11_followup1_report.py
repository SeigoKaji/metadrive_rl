"""Summarize matched Round 11 follow-up 1 rollouts and preserve the evidence."""

from __future__ import annotations

from collections import Counter
from statistics import median

from .round11_followup1_metrics import (
    DECELERATION_MIN_MPS2, DECELERATION_MIN_SECONDS, SPEED_TRACKING_TOLERANCE_KMH,
)
from .run_round11_followup1 import CONTROLLERS, _csv, _preserve


LABELS = {
    "ppo_ppo": "PPO操舵 / PPOペダル",
    "ppo_speed": "PPO操舵 / 目標速度ペダル",
    "pursuit_ppo": "経路追従操舵 / PPOペダル",
    "pursuit_speed": "経路追従操舵 / 目標速度ペダル",
}
GROUPS = (
    ("全体", None, None), ("右折", None, "X-R"), ("左折", None, "X-L"),
    ("試験A", "A", None), ("試験D", "D", None),
    ("試験A 右折", "A", "X-R"), ("試験A 左折", "A", "X-L"),
    ("試験D 右折", "D", "X-R"), ("試験D 左折", "D", "X-L"),
)
SAMPLE_FIELDS = (
    "step", "time_s", "route_s_m", "distance_to_entry_m", "in_target_lane", "speed_kmh",
    "target_speed_kmh", "speed_error_kmh",
)
SAMPLES = {
    "branch": (), "approach_10m": (), "entry": (), "exit": (),
    "first_lane_departure": ("direction", "lateral_offset_m"),
    "first_lane_departure_after_branch": ("direction", "lateral_offset_m"),
    "first_lane_departure_anywhere": ("direction", "lateral_offset_m"),
    "deceleration_start": ("phase", "confirmed_step", "end_step", "duration_s", "speed_drop_kmh"),
    "post_branch_deceleration_start": ("phase", "confirmed_step", "end_step", "duration_s", "speed_drop_kmh"),
    "first_brake_command_post_branch": ("applied_brake",),
}
DECELERATION_PHASES = ("before_entry", "turn", "after_exit", "entry_not_reached", "none")


def _flat_episode(result, episode):
    source, verification = result["source"], result["verification"]
    controller = episode["controller"]
    row = {key: source[key] for key in (
        "key", "case_id", "trial", "direction", "timesteps", "map_seed", "evaluation_seed", "episode",
        "target_lane", "departed_before_branch",
    )}
    row.update({key: episode[key] for key in (
        "controller", "steering_source", "pedal_source", "turn_entered", "turn_passed", "turn_passed_in_target_lane",
        "timeout", "goal", "termination_reason", "episode_length", "total_reward", "decelerating_at_branch",
    )})
    row["saved_entry_step"] = source["entry_step"]
    row["previous_branch_distance_m"] = verification["previous_branch_distance_m"]
    row["branch_state_exact"] = verification["controllers"][controller]["branch_state_exact"]
    for name, extras in SAMPLES.items():
        sample = episode[name] or {}
        row.update({f"{name}_{key}": sample.get(key) for key in (*SAMPLE_FIELDS, *extras)})
        x, y = sample.get("position_xy", (None, None))
        row[f"{name}_x_m"] = x
        row[f"{name}_y_m"] = y
    for phase, stats in episode["speed_tracking"].items():
        row.update({f"{phase}_tracking_{key}": value for key, value in stats.items()})
    return row


def _median(values):
    numbers = [value for value in values if value is not None]
    return median(numbers) if numbers else None


def _within_tolerance(error):
    return error is not None and abs(error) <= SPEED_TRACKING_TOLERANCE_KMH


def _deceleration_phase(sample):
    if sample is None:
        return "none"
    return "before_entry" if sample["phase"] in {"pre_branch", "approach"} else sample["phase"]


def _sample_stats(episodes, name):
    samples = [episode[name] for episode in episodes if episode[name] is not None]
    errors = [sample["speed_error_kmh"] for sample in samples if sample["speed_error_kmh"] is not None]
    return {
        f"{name}_observed": len(samples),
        f"{name}_with_target": len(errors),
        f"{name}_median_actual_kmh": _median(sample["speed_kmh"] for sample in samples),
        f"{name}_median_target_kmh": _median(sample["target_speed_kmh"] for sample in samples),
        f"{name}_median_error_kmh": _median(errors),
        f"{name}_median_absolute_error_kmh": _median(map(abs, errors)),
        f"{name}_within_3_kmh": sum(map(_within_tolerance, errors)),
    }


def _tracking_stats(episodes, phase):
    stats = [episode["speed_tracking"][phase] for episode in episodes]
    observed = [item for item in stats if item["target_samples"]]
    n = sum(item["target_samples"] for item in observed)
    result = {f"{phase}_tracking_samples": sum(item["samples"] for item in stats),
              f"{phase}_tracking_target_samples": n, f"{phase}_tracking_episodes": len(observed)}
    for metric in ("mean_error_kmh", "mean_absolute_error_kmh", "within_3_kmh_fraction"):
        result[f"{phase}_tracking_{metric}"] = (
            sum(item[metric] * item["target_samples"] for item in observed) / n if n else None
        )
    return result


def _deceleration_stats(episodes, name):
    stats = {}
    for phase in DECELERATION_PHASES:
        samples = [episode[name] for episode in episodes if _deceleration_phase(episode[name]) == phase]
        stats[f"{name}_{phase}_count"] = len(samples)
        if phase != "none":
            stats[f"{name}_{phase}_median_distance_m"] = _median(sample["distance_to_entry_m"] for sample in samples)
    return stats


def _summarize(group, trial, direction, archived, matched, controller):
    episodes = [branches[controller] for _, branches in matched]
    departures = Counter(episode["first_lane_departure"]["direction"] for episode in episodes
                         if episode["first_lane_departure"] is not None)
    return {
        "group": group, "trial": trial, "direction": direction, "controller": controller,
        "saved_evaluations": len(archived), "matched_cases": len(episodes),
        "departed_before_branch": sum(source["departed_before_branch"] for source, _ in matched),
        **{key: sum(episode[key] for episode in episodes) for key in (
            "turn_entered", "turn_passed", "turn_passed_in_target_lane", "timeout", "goal", "decelerating_at_branch",
        )},
        "first_departure_left": departures["left"], "first_departure_right": departures["right"],
        "first_departure_indeterminate": departures["indeterminate"],
        "no_departure_through_exit_or_end": len(episodes) - departures.total(),
        **_sample_stats(episodes, "approach_10m"), **_sample_stats(episodes, "entry"),
        **_tracking_stats(episodes, "approach"), **_tracking_stats(episodes, "turn"),
        **_deceleration_stats(episodes, "deceleration_start"),
        **_deceleration_stats(episodes, "post_branch_deceleration_start"),
    }


def _paired(group, trial, direction, matched):
    pairs = [(branches["ppo_ppo"], branches["ppo_speed"]) for _, branches in matched]
    passage = Counter((before["turn_passed_in_target_lane"], after["turn_passed_in_target_lane"])
                      for before, after in pairs)
    entrances = Counter((before["turn_entered"], after["turn_entered"]) for before, after in pairs)
    tracked = [after for _, after in pairs if after["entry"] is not None
               and _within_tolerance(after["entry"]["speed_error_kmh"])]
    deltas = [after["entry"]["speed_kmh"] - before["entry"]["speed_kmh"]
              for before, after in pairs if before["entry"] is not None and after["entry"] is not None]
    return {
        "group": group, "trial": trial, "direction": direction, "pairs": len(pairs),
        "gained_strict_passage": passage[False, True], "lost_strict_passage": passage[True, False],
        "passed_both": passage[True, True], "failed_both": passage[False, False],
        "gained_entry": entrances[False, True], "lost_entry": entrances[True, False],
        "entry_observed_both": len(deltas), "median_entry_actual_delta_kmh": _median(deltas),
        "speed_pedal_entry_within_3_kmh": len(tracked),
        "speed_pedal_strict_passage_when_entry_within_3_kmh": sum(
            episode["turn_passed_in_target_lane"] for episode in tracked
        ),
    }


def _num(value):
    return "—" if value is None else f"{value:.2f}"


def _table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (headers, ["---"] * len(headers), *rows))


def _speed_cell(row, name):
    return "/".join(_num(row[f"{name}_median_{key}_kmh"]) for key in ("actual", "target", "error"))


def _onset_cell(row, name, phase):
    count = row[f"{name}_{phase}_count"]
    if phase == "none" or count == 0:
        return str(count)
    return f"{count}件 / {_num(row[f'{name}_{phase}_median_distance_m'])} m"


def _interpret(summary, paired):
    base, speed, _, path_speed = summary[:4]
    n = speed["matched_cases"]
    improvements = paired["gained_strict_passage"]
    matched_entry = speed["entry_within_3_kmh"]
    matched_pass = paired["speed_pedal_strict_passage_when_entry_within_3_kmh"]
    response = (
        f"PPO操舵を固定してペダルを換えると、車線を維持したカーブ通過は"
        f"{base['turn_passed_in_target_lane']}/{n}件から{speed['turn_passed_in_target_lane']}/{n}件となり、"
        f"新たに{improvements}件が通過しました。"
        f"経路追従操舵と目標速度ペダルの組み合わせは{path_speed['turn_passed_in_target_lane']}/{n}件でした。"
    )
    tracking = (
        f"PPO操舵・目標速度ペダルで入口に達した{speed['turn_entered']}件のうち、"
        f"目標との差が±{SPEED_TRACKING_TOLERANCE_KMH:g} km/h以内は{matched_entry}件でした。"
        f"曲線路面での平均絶対誤差は{_num(speed['turn_tracking_mean_absolute_error_kmh'])} km/hでした。"
    )
    if matched_entry < n:
        tracking += f"許容差内の{matched_entry}件のうち、{matched_pass}件が車線を維持して通過しました。"
    return response, tracking


def _remaining_failures(matched):
    failures = [(source, branches["ppo_speed"]["entry"], branches["ppo_speed"]["first_lane_departure"])
                for source, branches in matched if not source["departed_before_branch"]
                and not branches["ppo_speed"]["turn_passed_in_target_lane"]]
    outer_errors = [abs(departure["speed_error_kmh"]) for source, entry, departure in failures
                    if entry is not None and departure is not None and departure["step"] >= entry["step"]
                    and departure["direction"] == ("left" if source["direction"] == "X-R" else "right")
                    and departure["speed_error_kmh"] is not None]
    if failures and len(outer_errors) == len(failures):
        return (f" この{len(failures)}件はすべて入口到達後にカーブ外側へ初めて逸脱し、"
                f"その時点の速度の絶対誤差は最大{max(outer_errors):.3f} km/hでした。")
    return ""


def _markdown(cohort, summaries, pairs, selected, matched):
    index = {(row["group"], row["controller"]): row for row in summaries}
    overall = [index["全体", controller] for controller in CONTROLLERS]
    overview = []
    for group, _, _ in GROUPS:
        rows = [index[group, controller] for controller in CONTROLLERS]
        n = rows[0]["matched_cases"]
        overview.append([group, f"{n}/{rows[0]['saved_evaluations']}",
                         *(f"{row['turn_passed_in_target_lane']}/{n}" for row in rows)])
    side_rows = [row for row in summaries if row["group"] in {"全体", "右折", "左折"}]
    outcomes = [
        [row["group"], LABELS[row["controller"]], row["matched_cases"], row["turn_entered"], row["turn_passed"],
         row["first_departure_left"], row["first_departure_right"], row["first_departure_indeterminate"],
         row["no_departure_through_exit_or_end"], row["timeout"]] for row in side_rows
    ]
    speeds = []
    for row in side_rows:
        fraction = row["turn_tracking_within_3_kmh_fraction"]
        speeds.append([
            row["group"], LABELS[row["controller"]],
            _speed_cell(row, "approach_10m"), row["approach_10m_observed"],
            _speed_cell(row, "entry"), f"{row['entry_within_3_kmh']}/{row['entry_with_target']}",
            _num(row["turn_tracking_mean_absolute_error_kmh"]),
            f"{100 * fraction:.1f}%" if fraction is not None else "—", row["turn_tracking_target_samples"],
        ])
    onset_headers = ("範囲", "制御", "母数", "入口前", "旋回中", "出口後", "物理入口未検出の区間", "未検出")
    onset_tables = {
        name: _table(onset_headers, [
            [row["group"], LABELS[row["controller"]], row["matched_cases"],
             *(_onset_cell(row, name, phase) for phase in DECELERATION_PHASES)] for row in rows
        ]) for name, rows in (("deceleration_start", overall), ("post_branch_deceleration_start", side_rows))
    }
    pair_rows = [
        [row["group"], row["pairs"], row["gained_strict_passage"], row["lost_strict_passage"],
         row["passed_both"], row["failed_both"], row["lost_entry"], _num(row["median_entry_actual_delta_kmh"]),
         row["entry_observed_both"]] for row in pairs
    ]
    departed = [case.key for case in selected if case.departed_before_branch]
    response, tracking = _interpret(overall, pairs[0])
    unresolved = []
    for side in ("右折", "左折"):
        row = index[side, "ppo_speed"]
        feasible = row["matched_cases"] - row["departed_before_branch"]
        unresolved.append(f"{side}{feasible - row['turn_passed_in_target_lane']}/{feasible}件")
    limits = (
        f"分岐まで車線を維持していた走行でも、PPO操舵でペダルを換えた後に主指標が未達だったのは"
        f"{'、'.join(unresolved)}です。"
        + _remaining_failures(matched)
    )
    return "\n\n".join((
        "# Round 11 追実験① 旋回手前の速度制御",
        response,
        tracking,
        limits,
        "## 対象と再現条件",
        f"MetaDrive標準到達報酬を有効にしてCPUで取り直したRound 11から、1〜5秒先の5点、"
        f"予測位置ペナルティ重み0.05、試験A・Dの右折と左折を使用しました。保存評価{len(cohort)}件のうち、"
        f"直前が旋回前で車両中心が対象カーブの物理的な路面に入った{len(selected)}件を抽出しました。"
        "選定台帳では `entry_step` が入っている行を実行対象としました。"
        "同じ試験と方向の保存時点は同一学習のチェックポイントです。"
        " 各走行は、指定車線の経路上で入口までの距離が初めて30 m以下となった状態から4通りに分岐しました。"
        " 同じシードと保存チェックポイントからCPUで決定論的に再生し、PPO同士は保存ログの全ステップ、"
        "他の3通りは分岐までの保存ログと照合しました。4通りで分岐直前の観測、車体状態、直前の操作が一致しました。",
        "経路追従操舵はPure Pursuitで4 m先を参照します。速度制御は、目標と実速との差を10 km/hで割り、"
        "範囲−1から+1に収めてペダル値にします。誤差が10 km/hで全踏みとなります。",
        "主指標は出発からカーブ出口まで車線を維持し、出口側の指定経路の道路へ出た件数です。"
        "車線内の判定は0.1秒刻みの車体中心と指定車線の中心の横方向距離を使い、車線半幅の1.05倍までを車線内としました。"
        f" 分岐までに逸脱した{len(departed)}件も母数に含めました。"
        f" 該当ケースは {'、'.join(f'`{key}`' for key in departed) or 'なし'} です。"
        f" このため各制御の主指標の上限は{len(selected) - len(departed)}/{len(selected)}件です。",
        "## 指定車線を維持したカーブ通過",
        _table(("範囲", "保存評価の実進入", *(LABELS[label] for label in CONTROLLERS)), overview),
        "## 入口到達、逸脱方向、時間切れ",
        "左右は指定経路の進行方向基準です。最初の逸脱は出発から出口通過まで、出口未達の場合は終了までを確認しました。"
        " 車線逸脱の有無にかかわらず対象カーブを出た場合を物理通過として数えました。"
        " 時間切れは評価の終端まで集計したため、カーブ通過後の時間切れを含みます。",
        _table(("範囲", "制御", "母数", "入口到達", "物理通過", "初回左", "初回右", "方向不定", "逸脱なし", "時間切れ"), outcomes),
        "## 入口前と旋回中の速度追従",
        "速度は km/h です。入口10 m手前と入口の欄は、順に実速・目標・符号付き誤差の各中央値です。"
        " 入口10 m手前は、旋回前で入口までの距離が最初に10 m以下となった状態です。"
        " 目標には経路前方の曲率と制動距離を使う既存のRoach速度プロファイルを使用しました。"
        " 曲線路面上の誤差は目標が取得できた全ステップを集計しました。許容差内は絶対誤差3 km/h以下です。",
        _table(("範囲", "制御", "10 m手前 実速/目標/誤差", "10 m計測件数", "入口 実速/目標/誤差",
                "入口±3 km/h", "曲中平均絶対誤差", "曲中±3 km/h", "曲中計測ステップ数"), speeds),
        "図はPPO操舵に固定した2通りのペダル制御について、左右別に入口手前30 mからカーブ内までの実速と目標を示します。",
        "![入口前後の実速と目標](speed_profiles.png)",
        "## 実速の減速開始",
        f"実速から求めた減速度が{DECELERATION_MIN_MPS2:g} m/s²以上の状態が"
        f"{DECELERATION_MIN_SECONDS:g}秒続いた最初の区間の先頭を開始位置としました。"
        " 表は件数と入口からの距離の中央値を示します。入口手前が正で、入口を過ぎると負です。",
        "### 出発以降の最初の減速",
        onset_tables["deceleration_start"],
        "### 分岐後に新たに始まった最初の減速",
        "分岐前から続いたまま新規開始のなかったケースは未検出に含まれます。",
        onset_tables["post_branch_deceleration_start"],
        "## PPO操舵でペダルを換えた同一走行の比較",
        "速度差は両方で入口に到達した走行の目標速度ペダル時の実速からPPOペダル時の実速を引いた値の中央値です。",
        _table(("範囲", "ペア数", "新たに車線維持通過", "車線維持通過を失った", "両方で車線維持通過",
                "両方で主指標未達", "入口未達に変化", "入口速度差 km/h", "両方で入口計測"), pair_rows),
        "## 保存先と再現方法",
        "[対象76件の選定台帳](cohort.csv) · [走行別の指標](episodes.csv) · [集計](summary.csv) · "
        "[同一走行のペダル比較](paired.csv) · [走行別の再現照合とステップ記録](cases) · [実行条件](experiment.json)",
        "リポジトリのルートで、未使用の出力ディレクトリを指定して順に実行します。",
        "```bash\n"
        ".venv/bin/python -B -m experiments.scs_transfer.run_round11_followup1 --stage pilot --output-dir outputs/round11_followup1_replay\n"
        ".venv/bin/python -B -m experiments.scs_transfer.run_round11_followup1 --stage all --jobs 4 --output-dir outputs/round11_followup1_replay\n"
        "```",
    )) + "\n"


def write_report(out, cohort, results):
    """Write the per-run, grouped and paired reports from all selected cases."""

    selected = [case for case in cohort if case.entry_step is not None]
    matched, flat = [], []
    for case, result in zip(selected, results, strict=True):
        source = result["source"]
        episodes = result["episodes"]
        branches = {episode["controller"]: episode for episode in episodes}
        if (source["key"] != case.key or len(episodes) != len(CONTROLLERS) or set(branches) != set(CONTROLLERS)
                or not all(result["verification"]["controllers"][label]["branch_state_exact"] for label in CONTROLLERS)):
            raise ValueError(f"Incomplete paired results for {case.key}")
        matched.append((source, branches))
        flat.extend(_flat_episode(result, branches[label]) for label in CONTROLLERS)

    summaries, pairs = [], []
    for group, trial, direction in GROUPS:
        archived = [case for case in cohort if (trial is None or case.trial == trial)
                    and (direction is None or case.direction == direction)]
        keys = {case.key for case in archived}
        subset = [pair for pair in matched if pair[0]["key"] in keys]
        summaries.extend(_summarize(group, trial, direction, archived, subset, label) for label in CONTROLLERS)
        pairs.append(_paired(group, trial, direction, subset))

    _preserve(out / "episodes.csv", _csv(flat))
    _preserve(out / "summary.csv", _csv(summaries))
    _preserve(out / "paired.csv", _csv(pairs))
    _preserve(out / "report.md", _markdown(cohort, summaries, pairs, selected, matched))
