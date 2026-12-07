"""Compare the saved CPU controls and Round 11 target-speed observation runs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import replace
from functools import lru_cache
import json
from math import isclose
from os.path import relpath
from pathlib import Path
import shlex
from statistics import median

from input_attribution.reporting import _write_text
from project_paths import OUTPUT_DIR, PROJECT_ROOT

from .compare_weights import _trace
from .evaluate import EVALUATION_SEED
from .report_assets import read_json, write_csv
from .round8_settings import CHECKPOINTS, MAP_SEEDS, REQUESTED_TIMESTEPS
from .round11_followup1_metrics import (
    DECELERATION_MIN_MPS2, DECELERATION_MIN_SECONDS, _deceleration_runs, distance_to_entry, measure_rollout,
)
from .round11_report import CONDITIONS, PPO_TRIALS, _load_record
from .run_round11 import CPU_LOOKAHEAD_OUTPUT, CPU_STANDARD_OUTPUT, _overlaps


DEFAULT_ROOT = OUTPUT_DIR / "round11_followup2_cpu_metadrive"
SELECTED = tuple(condition for condition in CONDITIONS if condition.name in (
    "standard_1s", "single_5s_w002", "multi_1to5s_w005",
))
DIRECTIONS = {"X-R": "右折", "X-L": "左折"}
APPROACH_WINDOW_M = 30.0
FINAL = CHECKPOINTS[-1]
EXPECTED_RUNS = len(SELECTED) * len(PPO_TRIALS) * len(MAP_SEEDS)
SIDES = ("control", "target_speed")
EVENTS = (
    "turn_passed_in_target_lane", "turn_entered", "turn_passed", "timeout",
    "approach_deceleration", "approach_deceleration_with_entry", "approach_deceleration_without_entry",
    "approach_deceleration_with_entry_and_brake",
    "early_deceleration_short_of_30m_stopped_until_timeout",
    "reached_30m", "new_deceleration_in_30m", "new_deceleration_in_30m_with_entry", "reached_10m",
)
CONTINUOUS_FIELDS = (
    "approach_deceleration_distance_m", "approach_deceleration_with_entry_distance_m",
    "approach_deceleration_without_entry_distance_m", "new_deceleration_in_30m_distance_m",
    "approach_10m_speed_kmh", "approach_10m_target_kmh", "approach_10m_signed_error_kmh",
    "approach_10m_overspeed_kmh",
)


@lru_cache(maxsize=None)
def _reset_speed_profile(profile_path, map_seed, target_lane, vehicle_limit, road_limit):
    """Recover the fixed route by resetting the original headless environment once."""
    from . import environment

    original = environment.BASE_PROFILE
    environment.BASE_PROFILE = profile_path
    environment.base_selection.cache_clear()
    try:
        with closing(environment.make_env(
            "X", (map_seed,), 0, vehicle_max_speed_kmh=vehicle_limit, road_speed_limit_kmh=road_limit,
            speed_reward_mode="roach", start_lane_observation=True, progress_reward_mode="target_route",
            arrival_reward_mode="metadrive",
        )) as env:
            env.reset(seed=EVALUATION_SEED)
            if env.geometry.lane_index[-1] != target_lane:
                raise ValueError(f"{profile_path}: reset produced the wrong target lane")
            return env.unwrapped.roach_speed_profile, env.geometry
    finally:
        environment.BASE_PROFILE = original
        environment.base_selection.cache_clear()


def _target_at_10m(rows, sample, result, profile_path):
    if sample is None:
        return None, "not_reached"
    if sample["target_speed_kmh"] is not None:
        return sample["target_speed_kmh"], "reward_trace"
    profile, geometry = _reset_speed_profile(
        profile_path, result["map_seed"], result["target_lane_number"],
        result["vehicle_max_speed_kmh"], result["road_speed_limit_kmh"],
    )
    row = rows[sample["step"]]
    position = sample["position_xy"]
    projection = geometry.project(position)
    if not isclose(projection.route_s_m, row["route_s_m"], rel_tol=0, abs_tol=1e-7):
        raise ValueError(f"{result['case_id']}: reset geometry differs from saved route projection")
    desired = profile.evaluate(position, row["speed_kmh"] / 3.6, 0.0).get("desired_speed_mps")
    if desired is None:
        return None, "unresolved"
    return desired * 3.6, "profile_recovered"


def _measure(rows, result, profile_path):
    episode, = result["episodes"]
    termination = episode["termination_reason"]
    metrics = measure_rollout(rows, branch_step=0, termination_reason=termination)
    entry = metrics["entry"]
    entry_step = None if entry is None else entry["step"]
    window_start = next((
        row["step"] for row in rows[:entry_step]
        if row["turn_phase"] == "before" and distance_to_entry(row) <= APPROACH_WINDOW_M
    ), None)
    deceleration = metrics["deceleration_start"]
    before_entry = deceleration is not None and deceleration["phase"] == "approach"
    pre_entry_distance = deceleration["distance_to_entry_m"] if before_entry else None
    brake_during_confirmation = before_entry and any(
        row["brake"] > 0 for row in rows[deceleration["step"] + 1:deceleration["confirmed_step"] + 1]
    )
    near_entry = None
    brake_during_near_confirmation = False
    if window_start is not None:
        before_entry_rows = rows[:entry_step]
        near_run = next((
            run for run in _deceleration_runs(rows)
            if window_start <= run[0] < len(before_entry_rows) and rows[run[0]]["turn_phase"] == "before"
            and distance_to_entry(rows[run[0]]) <= APPROACH_WINDOW_M
        ), None)
        if near_run is not None:
            start, confirmed, _ = near_run
            near_entry = rows[start]
            brake_during_near_confirmation = any(row["brake"] > 0 for row in rows[start + 1:confirmed + 1])
    sample = metrics["approach_10m"]
    desired, source = _target_at_10m(rows, sample, result, profile_path)
    error = sample["speed_kmh"] - desired if desired is not None else None
    return {
        **{key: metrics[key] for key in ("turn_entered", "turn_passed", "turn_passed_in_target_lane", "timeout")},
        "termination_reason": termination,
        "steps": episode["episode_length"],
        "approach_deceleration": before_entry,
        "approach_deceleration_with_entry": before_entry and metrics["turn_entered"],
        "approach_deceleration_without_entry": before_entry and not metrics["turn_entered"],
        "brake_during_approach_deceleration_confirmation": brake_during_confirmation,
        "approach_deceleration_with_entry_and_brake": brake_during_confirmation and metrics["turn_entered"],
        "early_deceleration_short_of_30m_stopped_until_timeout": (
            before_entry and not metrics["turn_entered"] and window_start is None and episode["stopped_until_timeout"]
        ),
        "approach_deceleration_distance_m": pre_entry_distance,
        "approach_deceleration_with_entry_distance_m": pre_entry_distance if entry is not None else None,
        "approach_deceleration_without_entry_distance_m": pre_entry_distance if entry is None else None,
        "first_deceleration_phase": deceleration["phase"] if deceleration is not None else "none",
        "first_deceleration_step": deceleration["step"] if deceleration is not None else None,
        "first_deceleration_distance_m": deceleration["distance_to_entry_m"] if deceleration is not None else None,
        "first_deceleration_speed_kmh": deceleration["speed_kmh"] if deceleration is not None else None,
        "first_deceleration_target_kmh": deceleration["target_speed_kmh"] if deceleration is not None else None,
        "reached_30m": window_start is not None,
        "new_deceleration_in_30m": near_entry is not None,
        "new_deceleration_in_30m_with_entry": near_entry is not None and metrics["turn_entered"],
        "brake_during_new_deceleration_in_30m_confirmation": brake_during_near_confirmation,
        "new_deceleration_in_30m_distance_m": distance_to_entry(near_entry) if near_entry is not None else None,
        "new_deceleration_in_30m_step": near_entry["step"] if near_entry is not None else None,
        "reached_10m": sample is not None,
        "approach_10m_target_source": source,
        "approach_10m_step": sample["step"] if sample is not None else None,
        "approach_10m_distance_m": sample["distance_to_entry_m"] if sample is not None else None,
        "approach_10m_speed_kmh": sample["speed_kmh"] if sample is not None else None,
        "approach_10m_target_kmh": desired,
        "approach_10m_signed_error_kmh": error,
        "approach_10m_overspeed_kmh": max(0.0, error) if error is not None else None,
        "entry_step": entry_step,
        "entry_speed_kmh": entry["speed_kmh"] if entry is not None else None,
        "entry_target_kmh": entry["target_speed_kmh"] if entry is not None else None,
        "entry_signed_error_kmh": entry["speed_error_kmh"] if entry is not None else None,
        "exit_step": metrics["exit"]["step"] if metrics["exit"] is not None else None,
    }


def _observed_target_stats(rows, result):
    if not result.get("target_speed_observation", False):
        return {"target_speed_observation_states": 0, "target_speed_observation_fallback_states": 0}
    skipped = 0
    for row in rows:
        value = row["target_speed_observation"]
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{result['case_id']}, step {row['step']}: invalid normalized target input")
        desired = row["speed_reward_details"]["desired_speed_mps"]
        if desired is not None and not isclose(
            value, 3.6 * desired / result["speed_reward_reference_kmh"], rel_tol=0, abs_tol=1e-7,
        ):
            raise ValueError(f"{result['case_id']}, step {row['step']}: target input differs from reward target")
        skipped += row["target_speed_observation_skip_reason"] is not None
    return {"target_speed_observation_states": len(rows), "target_speed_observation_fallback_states": skipped}


def _load_episodes(new_root, standard_root, lookahead_root, *, allow_partial, controls_only=False):
    by_key = {}
    for condition in SELECTED:
        control_root = standard_root if condition.name == "standard_1s" else lookahead_root
        for trial in PPO_TRIALS:
            for direction in MAP_SEEDS:
                episodes = by_key[condition.name, trial, direction] = {}
                roots = [(SIDES[0], control_root)]
                if not controls_only:
                    roots.append((SIDES[1], new_root))
                for side, root in roots:
                    enabled = side == SIDES[1]
                    effective = replace(condition, observation_dim=condition.observation_dim + 1) if enabled else condition
                    record = _load_record(root, effective, trial, direction, "cpu")
                    run = record.run
                    if not (enabled and allow_partial) and (
                        run.training_status != "success" or tuple(run.evaluations) != CHECKPOINTS
                    ):
                        raise ValueError(f"{run.directory}: requires training and all {len(CHECKPOINTS)} evaluations")
                    if not run.evaluations:
                        continue
                    env = record.config["environment"]
                    if env.get("target_speed_observation", False) is not enabled:
                        raise ValueError(f"{run.directory}: wrong target speed observation setting")
                    profile = run.root / "input_profile.toml"
                    if not profile.is_file():
                        profile = run.root.parent / profile.name
                    for step, evaluation in run.evaluations.items():
                        result = evaluation.result
                        if (result["evaluation_seed"] != EVALUATION_SEED
                                or result.get("target_speed_observation", False) is not enabled
                                or result["action_space_type"] != "Box"):
                            raise ValueError(f"{evaluation.filename}: unexpected evaluation settings")
                        rows = _trace(run.root, result)
                        episodes[step, side] = {
                            "condition": condition.name, "trial": trial, "direction": direction,
                            "timesteps": step, "stage": "final" if step == FINAL else "intermediate",
                            "side": side, "map_seed": result["map_seed"], "evaluation_seed": result["evaluation_seed"],
                            "model_sha256": result["model_sha256"],
                            "evaluation_result": relpath(evaluation.filename, new_root),
                            **_measure(rows, result, profile),
                            **_observed_target_stats(rows, result),
                        }
    return by_key


def _median(values):
    observed = [value for value in values if value is not None]
    return median(observed) if observed else None


def _summary(episodes):
    return {
        "episodes": len(episodes),
        **{key: sum(episode[key] for episode in episodes) for key in EVENTS},
        **{f"median_{key}": _median(episode[key] for episode in episodes) for key in CONTINUOUS_FIELDS},
        "available_10m_speed_error": sum(episode["approach_10m_signed_error_kmh"] is not None for episode in episodes),
        **{f"target_10m_{source}": sum(episode["approach_10m_target_source"] == source for episode in episodes)
           for source in ("reward_trace", "profile_recovered", "unresolved")},
        **{f"target_speed_observation_{metric}": sum(episode[f"target_speed_observation_{metric}"] for episode in episodes)
           for metric in ("states", "fallback_states")},
    }


def _paired(pairs):
    result = {"pairs": len(pairs)}
    for key in EVENTS:
        result[f"gained_{key}"] = sum(not before[key] and after[key] for before, after in pairs)
        result[f"lost_{key}"] = sum(before[key] and not after[key] for before, after in pairs)
    for key in CONTINUOUS_FIELDS:
        deltas = [after[key] - before[key] for before, after in pairs
                  if before[key] is not None and after[key] is not None]
        result[f"both_{key}"] = len(deltas)
        result[f"median_delta_{key}"] = _median(deltas)
    return result


def _groups(by_key):
    groups = {(None, None, None): list(by_key)}
    for condition in SELECTED:
        name = condition.name
        groups[name, None, None] = [key for key in by_key if key[0] == name]
        for direction in MAP_SEEDS:
            groups[name, None, direction] = [key for key in by_key if key[0] == name and key[2] == direction]
            for trial in PPO_TRIALS:
                groups[name, trial, direction] = [(name, trial, direction)]
    return groups


def _aggregate(by_key):
    stats = {}
    paired = {}
    for group, keys in _groups(by_key).items():
        for checkpoint in (*CHECKPOINTS, "intermediate"):
            steps = CHECKPOINTS[:-1] if checkpoint == "intermediate" else (checkpoint,)
            scopes = [by_key[key] for key in keys]
            metadata = {
                "condition": group[0], "trial": group[1], "direction": group[2],
                "timesteps": checkpoint if checkpoint != "intermediate" else None,
                "stage": "final" if checkpoint == FINAL else "intermediate",
                "expected_episodes_per_side": len(keys) * len(steps),
            }
            for side in SIDES:
                rows = [run[step, side] for run in scopes for step in steps if (step, side) in run]
                stats[group, checkpoint, side] = {**metadata, "side": side, **_summary(rows)}
            pairs = [tuple(run[step, side] for side in SIDES) for run in scopes for step in steps
                     if all((step, side) in run for side in SIDES)]
            paired[group, checkpoint] = {**metadata, **_paired(pairs)}
    return stats, paired


def _group_label(group):
    condition, trial, direction = group
    return " ".join(part for part in (condition, f"試験{trial}" if trial else None, DIRECTIONS.get(direction)) if part) or "全体"


def _table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " | "
                     for row in (headers, ["---"] * len(headers), *rows))


def _number(value, *, signed=False):
    if value is None:
        return "—"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def _count(row, key, denominator="episodes"):
    return f"{row[key]}/{row[denominator]}" if row[denominator] else "—"


def _join_sides(stats, group, step, metric):
    return " → ".join(metric(stats[group, step, side]) for side in SIDES)


def _final_tables(stats, paired, groups):
    def get(group, call):
        return _join_sides(stats, group, FINAL, call)

    outcomes = _table(
        ("条件", "指定車線維持通過", "入口到達", "物理通過", "時間切れ", "入口前に初減速",
         "初減速後に入口到達", "初減速後に入口未達"),
        [(_group_label(group), *(
            get(group, lambda row: _count(row, key)) for key in (
                "turn_passed_in_target_lane", "turn_entered", "turn_passed", "timeout", "approach_deceleration",
                "approach_deceleration_with_entry", "approach_deceleration_without_entry",
            )
        )) for group in groups],
    )

    def distance(row, suffix):
        count = row[f"approach_deceleration{suffix}"]
        return f"{_number(row[f'median_approach_deceleration{suffix}_distance_m'])} ({count}件)"

    def speed(row, key):
        value = _number(row[f"median_approach_10m_{key}_kmh"], signed=key == "signed_error")
        return f"{value} ({row['available_10m_speed_error']}/{row['reached_10m']}件)"

    approach = _table(
        ("条件", "入口前の初減速 m", "うち入口到達 m", "うち入口未達 m", "30 m地点到達",
         "30 m以内で新規減速 / 30 m到達", "10 m地点到達", "10 m超過 km/h", "10 m符号付き誤差 km/h"),
        [(
            _group_label(group), *(get(group, lambda row: distance(row, suffix)) for suffix in (
                "", "_with_entry", "_without_entry",
            )),
            get(group, lambda row: _count(row, "reached_30m")),
            get(group, lambda row: _count(row, "new_deceleration_in_30m", "reached_30m")),
            get(group, lambda row: _count(row, "reached_10m")),
            get(group, lambda row: speed(row, "overspeed")), get(group, lambda row: speed(row, "signed_error")),
        ) for group in groups],
    )
    comparison = _table(
        ("条件", "ペア数", "通過の増 / 減", "入口到達の増 / 減", "入口前初減速の増 / 減",
         "両方で入口前初減速の距離差 m", "両方で計測した10 m超過の差 km/h"),
        [(
            _group_label(group), row["pairs"],
            *(f"{row[f'gained_{metric}']} / {row[f'lost_{metric}']}" for metric in (
                "turn_passed_in_target_lane", "turn_entered", "approach_deceleration",
            )),
            f"{_number(row['median_delta_approach_deceleration_distance_m'], signed=True)} "
            f"({row['both_approach_deceleration_distance_m']}件)",
            f"{_number(row['median_delta_approach_10m_overspeed_kmh'], signed=True)} "
            f"({row['both_approach_10m_overspeed_kmh']}件)",
        ) for group in groups if group[1] is None for row in (paired[group, FINAL],)],
    )
    return outcomes, approach, comparison


def _checkpoint_tables(stats, groups):
    def get(group, checkpoint, key):
        return _join_sides(stats, group, checkpoint, lambda row: _count(row, key))

    history = _table(
        ("条件", "指定車線維持通過", "入口到達", "時間切れ", "入口前の初減速",
         "初減速と入口到達", "30 m以内の新規減速", "10 m地点到達", "10 m超過 km/h"),
        [(_group_label(group), *(get(group, "intermediate", metric) for metric in (
            "turn_passed_in_target_lane", "turn_entered", "timeout", "approach_deceleration",
            "approach_deceleration_with_entry", "new_deceleration_in_30m", "reached_10m",
        )), _join_sides(stats, group, "intermediate", lambda row:
            f"{_number(row['median_approach_10m_overspeed_kmh'])} ({row['available_10m_speed_error']}/{row['reached_10m']}件)"
        )) for group in groups if group[1] is None],
    )
    timelines = []
    for condition in SELECTED:
        name = condition.name
        right, left = (name, None, "X-R"), (name, None, "X-L")
        timelines.append(f"### {name}\n\n" + _table(
            ("学習ステップ", "右折 通過", "左折 通過", "右折 入口前の初減速と入口到達",
             "左折 入口前の初減速と入口到達"),
            [(f"{step:,}", get(right, step, "turn_passed_in_target_lane"),
              get(left, step, "turn_passed_in_target_lane"), get(right, step, "approach_deceleration_with_entry"),
              get(left, step, "approach_deceleration_with_entry")) for step in CHECKPOINTS[:-1]],
        ))
    return history, "\n\n".join(timelines)


def _conclusion(stats, paired, by_key):
    overall = (None, None, None)

    def format_outcome(key):
        return _join_sides(stats, overall, FINAL, lambda row: _count(row, key))

    def all_passes(side):
        cells = [stats[overall, step, side] for step in (FINAL, "intermediate")]
        passed = sum(row["turn_passed_in_target_lane"] for row in cells)
        total = sum(row["episodes"] for row in cells)
        return f"{passed}/{total}" if total else "—"

    final_pair = paired[overall, FINAL]
    matched_10m = final_pair["both_approach_10m_overspeed_kmh"]
    first = (
        f"最終方策の指定車線維持通過は {format_outcome('turn_passed_in_target_lane')} 件でした（入力なし → 入力あり）。"
        f"入口前に最初の実減速が始まり、実際に入口へ達した走行は {format_outcome('approach_deceleration_with_entry')} 件でした。"
        f"入口到達は {format_outcome('turn_entered')} 件、時間切れは {format_outcome('timeout')} 件でした。"
    )
    all_checkpoints = (
        f"最終方策と学習途中を合わせた全評価の指定車線維持通過は "
        f"{all_passes(SIDES[0])} → {all_passes(SIDES[1])} 件でした。"
    )
    if stats[overall, FINAL, SIDES[1]]["episodes"] == EXPECTED_RUNS and (
        stats[overall, "intermediate", SIDES[1]]["episodes"] == EXPECTED_RUNS * (len(CHECKPOINTS) - 1)
    ):
        all_checkpoints += f"各側の内訳は最終{EXPECTED_RUNS}走行、中間{EXPECTED_RUNS * (len(CHECKPOINTS) - 1)}走行です。"
    if not final_pair["pairs"]:
        return f"{first}\n\n{all_checkpoints}"
    second = (
        f"両方の最終方策で入口10 m手前の速度超過を計測できた {matched_10m} ペアでは、"
        f"入力ありから入力なしを引いた超過量の中央値は "
        f"{_number(final_pair['median_delta_approach_10m_overspeed_kmh'], signed=True)} km/hでした。"
        if matched_10m else "両方の最終方策で入口10 m手前の速度超過量を計測できたペアは0件でした。"
    )
    if matched_10m:
        deltas = []
        for group, run in by_key.items():
            control, target = (run.get((FINAL, side), {}) for side in SIDES)
            before, after = (row.get("approach_10m_overspeed_kmh") for row in (control, target))
            if before is not None and after is not None:
                deltas.append(f"{_group_label(group)} {_number(after - before, signed=True)} km/h")
        second += f"ペア別の差は{'、'.join(deltas)}でした。"
    if stats[overall, FINAL, SIDES[1]]["episodes"] != EXPECTED_RUNS:
        return f"{first}\n\n{all_checkpoints}\n\n{second}"

    near_final = _join_sides(stats, overall, FINAL, lambda row: _count(row, "new_deceleration_in_30m", "reached_30m"))
    near_history = _join_sides(
        stats, overall, "intermediate", lambda row: _count(row, "new_deceleration_in_30m", "reached_30m"),
    )
    nearby = (
        f"入口手前30 mまで達した走行で、そこから入口までに新たな実減速が始まったのは、"
        f"最終方策で {near_final} 件、中間チェックポイントで {near_history} 件でした。"
    )
    examples = [(group, run[FINAL, SIDES[1]]) for group, run in by_key.items()
                if run[FINAL, SIDES[1]]["approach_deceleration_with_entry"]]
    if len(examples) == 1:
        group, row = examples[0]
        brake = "PPOは確認区間中に負のペダルを出しました。" if row["brake_during_approach_deceleration_confirmation"] else ""
        nearby += (
            f"入力ありの最終方策で入口前の初減速と入口到達を両立したのは{_group_label(group)}の1件です。"
            f"減速開始は入口の{_number(row['first_deceleration_distance_m'])} m前で、"
            f"実速{_number(row['first_deceleration_speed_kmh'])} km/hに対し"
            f"目標は{_number(row['first_deceleration_target_kmh'])} km/hでした。"
            f"{brake}入口での符号付き誤差は{_number(row['entry_signed_error_kmh'], signed=True)} km/hでした。"
        )
    return f"{first}\n\n{all_checkpoints}\n\n{nearby}\n\n{second}"


def _interpretation(stats, by_key):
    overall = (None, None, None)
    parts = []
    for stage, label in ((FINAL, "最終方策"), ("intermediate", "学習途中")):
        if not stats[overall, stage, SIDES[1]]["episodes"]:
            continue

        def rate(key, denominator):
            return _join_sides(stats, overall, stage, lambda row: _count(row, key, denominator))

        near = rate("new_deceleration_in_30m", "reached_30m")
        entered = rate("new_deceleration_in_30m_with_entry", "reached_30m")
        stalled = rate("early_deceleration_short_of_30m_stopped_until_timeout", "episodes")
        parts.append(
            f"{label}では、30 m手前まで来た走行のうち、その後入口前で新たに減速が始まったのは {near} 件、"
            f"さらに入口まで進んだのは {entered} 件でした。入口前で減速が始まり、"
            f"30 m手前まで来ずに停止状態のまま時間切れになったのは、全評価を母数に {stalled} 件でした。"
        )

    near_outcomes = []
    physical_outcomes = []
    for group, run in by_key.items():
        label = _group_label(group)
        for step in CHECKPOINTS[:-1]:
            row = run[step, SIDES[1]]
            if row["new_deceleration_in_30m_with_entry"]:
                brake = "負のペダルあり" if row["brake_during_new_deceleration_in_30m_confirmation"] else "負のペダル0回"
                distance = _number(row["new_deceleration_in_30m_distance_m"])
                near_outcomes.append(f"{label}・{step:,}ステップ（{distance} m手前、確認区間の{brake}）")
        row = run[FINAL, SIDES[1]]
        if row["turn_passed"] and not row["turn_passed_in_target_lane"]:
            physical_outcomes.append((label, row))
    if near_outcomes:
        parts.append(f"入力ありの中間で30 m以内に新規減速して進入したのは、{'、'.join(near_outcomes)}です。")
    if physical_outcomes:
        labels = "、".join(label for label, _ in physical_outcomes)
        first_decelerations = sum(row["approach_deceleration"] for _, row in physical_outcomes)
        parts.append(
            f"入力ありの最終で車線を外れて物理出口まで進んだのは{labels}の{len(physical_outcomes)}件です。"
            f"このうち入口前の初減速は{first_decelerations}件でした。"
        )

    for group, run in by_key.items():
        successful = [step for step in CHECKPOINTS if (step, SIDES[1]) in run
                      and run[step, SIDES[1]]["turn_passed_in_target_lane"]]
        if not successful:
            continue
        label = _group_label(group)
        intermediate = [step for step in successful if step != FINAL]
        outcomes = []
        for step in successful:
            control, target = (run[step, side] for side in SIDES)
            distance = target["approach_deceleration_distance_m"]
            speed = target["approach_10m_signed_error_kmh"]
            target_detail = []
            if distance is not None:
                target_detail.append(f"最初の実減速は入口の{_number(distance)} m前")
            if speed is not None:
                target_detail.append(f"10 m手前の符号付き誤差は{_number(speed, signed=True)} km/h")
            control_speed = control["approach_10m_signed_error_kmh"]
            if control_speed is not None:
                control_detail = f"対照の10 m手前の誤差は{_number(control_speed, signed=True)} km/h"
            else:
                control_detail = "対照は10 m手前での速度誤差を計測できず"
            details = "、".join((*target_detail, control_detail))
            outcomes.append(f"{step:,}ステップ（{details}）")
        final = "最終でも通過" if FINAL in successful else "最終は未達" if (FINAL, SIDES[1]) in run else "最終評価は集計待ち"
        parts.append(
            f"{label}の入力ありは中間{len(intermediate)}時点で指定車線を維持して通過し、{final}でした。"
            f"通過した時点は{'、'.join(outcomes)}です。"
        )
    return "\n\n".join(parts)


def _command_path(path):
    return shlex.quote(relpath(path, PROJECT_ROOT))


def _report(root, destination, standard_root, lookahead_root, stats, paired, by_key):
    groups = _groups(by_key)
    outcomes, approach, comparison = _final_tables(stats, paired, groups)
    history, timelines = _checkpoint_tables(stats, groups)
    cells = [stats[(None, None, None), step, side] for side in SIDES for step in (FINAL, "intermediate")]
    n_new = sum(row["episodes"] for row in cells if row["side"] == SIDES[1])
    wanted = EXPECTED_RUNS * len(CHECKPOINTS)
    status = (
        f"途中集計です。入力ありの評価を {n_new}/{wanted} 件収録しました。"
        f"同じ条件で両方の評価がそろった範囲はペア表で確認できます。\n\n"
        if n_new != wanted else ""
    )
    final_summary = _conclusion(stats, paired, by_key)
    interpretation = _interpretation(stats, by_key) if n_new == wanted else ""
    if interpretation:
        interpretation += "\n\n"
    recovered = sum(row["target_10m_profile_recovered"] for row in cells)
    unresolved = sum(row["target_10m_unresolved"] for row in cells)
    direct = sum(row["target_10m_reward_trace"] for row in cells)
    audit_path = root / "comparison_audit.json"
    audit = f"[学習・評価設定の照合]({relpath(audit_path, destination)}) · " if audit_path.is_file() else ""
    observation_path = root / "preflight" / "observation.json"
    smoke_root = root / "preflight" / "smoke" / "multi_1to5s_w005" / "D"
    observation_checks = json.loads(observation_path.read_text(encoding="utf-8")) if observation_path.is_file() else []
    smoke_summary = read_json(smoke_root / "roach" / "X-R" / "training_summary.json")
    preflight = ""
    if observation_checks:
        checked = sum(check["pre_action_state_matches"] for check in observation_checks)
        fallback = sum(check["fallback_states"] for check in observation_checks)
        preflight = (
            f"本実行前に3条件・左右の計{len(observation_checks)}組を同じ操作で進め、"
            f"{checked}ステップで追加成分が次の操作選択前の状態に対応すること、"
            f"既存観測と報酬が一致することを確認しました。"
            f"事前確認での目標未定義による0への代替は{fallback}状態でした。"
            f"到着状態を使った確認では全組で報酬が+10でした。"
            f"[観測・時刻・報酬の照合]({relpath(observation_path, destination)})\n\n"
        )
    if smoke_summary.get("status") == "success":
        checkpoint_count = len(smoke_summary["checkpoints"])
        preflight += (
            f"短いCPU学習は{smoke_summary['actual_stage_timesteps']}ステップで完了し、"
            f"{checkpoint_count}時点を評価する経路を確認しました。"
            f"[短い学習の記録]({relpath(smoke_root / 'roach' / 'X-R' / 'training_summary.json', destination)}) · "
            f"[評価結果]({relpath(smoke_root / 'evaluation', destination)})\n\n"
        )
    interrupted = root / "preflight" / "interrupted_launch"
    if interrupted.is_dir():
        preflight += (
            "本実行の最初の起動は実行シェルの時間上限で終了しました。"
            "対象4方策は継続実行できるローカルプロセスで0ステップから学習しました。"
            f"[開始時の中断ログ]({relpath(interrupted, destination)})\n\n"
        )
    input_samples = sum(row["target_speed_observation_states"] for row in cells)
    input_fallbacks = sum(row["target_speed_observation_fallback_states"] for row in cells)
    feature_coverage = (
        f"入力ありの保存評価では、記録された追加成分{input_samples:,}状態のうち"
        f"目標未定義による0への代替は{input_fallbacks:,}状態でした。報酬に目標速度が記録された状態では"
        f"追加成分と正規化した報酬の目標速度が一致しました。\n\n"
        if input_samples else ""
    )
    figure = (
        "図は条件・試験・方向ごとに、各時点の進捗と減速開始を示します。評価の到達段階は図の凡例を参照してください。\n\n"
        "![同一時点の対照ペアと減速開始](checkpoints.png)\n\n"
        if (destination / "checkpoints.png").is_file() else ""
    )
    reference = relpath(OUTPUT_DIR / "round11_followup1_cpu_metadrive/report.md", destination)
    replay = _command_path(root.with_name(f"{root.name}_replay"))
    replay_preflight = _command_path(root.with_name(f"{root.name}_replay") / "preflight")
    options = (f" --standard-root {_command_path(standard_root)} --lookahead-root {_command_path(lookahead_root)}"
               if (standard_root, lookahead_root) != (CPU_STANDARD_OUTPUT, CPU_LOOKAHEAD_OUTPUT) else "")
    audit_command = (
        f".venv/bin/python -B -m experiments.scs_transfer.round11_followup2_audit --output-root {replay}\n"
        if not options else ""
    )
    return f"""# Round 11 追実験② 現在位置の目標速度をPPOの観測に追加

{status}{final_summary}

## 条件と判定

1秒先1点・予測位置ペナルティ重み0.6、5秒先1点・重み0.02、1〜5秒先5点・重み0.05の各条件で、試験A・Dと右折・左折を組み合わせました。入力ありは、既存のRoach速度プロファイルからアクション選択前の現在位置の目標を取得し、プロファイル上限60 km/hで割ったスカラーを観測末尾に追加しました。固定経路点は5、25、50、75、100 mです。既存の時間先読み位置の正規化幅は1秒条件で10 m、ほか2条件で100 mです。入力ありと入力なしの両方で操舵・ペダルをPPOが決定し、MetaDrive標準の到達報酬+10を使いました。

対照はCPU再実施済みの保存評価を使いました。標準1秒は `{_command_path(standard_root)}`、ほか2条件は `{_command_path(lookahead_root)}` です。各方策の学習予算は要求{REQUESTED_TIMESTEPS:,}ステップで、{CHECKPOINTS[0]:,}ステップごとに更新して{FINAL:,}ステップまでです。学習と評価の乱数シードは0、右折のマップシードは0、左折は5です。各保存時点で1走行を決定論的に評価しました。全表で矢印は入力なし → 入力ありを表します。

{preflight}{feature_coverage}主指標は出発から物理カーブを抜けて指定経路の出口側道路に入るまで、0.1秒刻みで車体中心が指定車線の半幅の1.05倍以内にいた走行です。入口は旋回前からカーブの物理路面へ初めて入る遷移です。入口未到達や途中逸脱も評価の母数に含め、時間切れは出口後を含む終端で数えました。[追実験①の定義]({reference})

実速の最初の減速開始は、{DECELERATION_MIN_MPS2:g} m/s²以上の減速が{DECELERATION_MIN_SECONDS:g}秒続いた最初の区間の先頭です。距離は指定車線経路に沿った入口までの距離で、入口手前が正です。30 m以内の追加指標では、旋回前で初めて30 m以内に入った状態より前からの継続を除き、その状態以後に入口前かつ30 m以内で新たに始まった減速を数えました。最初の減速の確認区間中にPPOが負のペダルを出したかどうかも走行別CSVに記録しました。

10 m手前は旋回前で距離が最初に10 m以下になった計測状態です。符号付き誤差は実速−目標、超過量はその正の部分です。10 m手前の目標速度は、全評価時点を合わせて報酬ログから{direct}件を取得しました。報酬ログに速度目標がない状態は、同じマップをリセットして固定経路を得て、速度プロファイルを保存位置に適用し{recovered}件を復元しました。目標未取得は{unresolved}件です。

## 最終方策

### 走行結果

{outcomes}

### 減速開始距離と10 m手前の速度

距離は減速開始を検出した走行の中央値と件数です。10 m手前の速度は中央値と計測件数 / 到達件数を示します。

{approach}

### 同一条件・試験・方向のペア

増は入力ありで新たに達成、減は入力ありで未達になった件数です。距離と超過の差は両方で計測できたペア内差（入力あり−入力なし）の中央値です。

{comparison}

## 学習途中のチェックポイント

最終方策を除く各18時点を集計しました。チェックポイントは同じ学習の経過なので、時点をまたぐ件数は同一方策系列の推移として読みます。各時点の全指標と試験A・D別の内訳は集計CSVに収録しました。

{figure}{history}

{timelines}

## この比較で判断できる範囲

{interpretation}到達例だけの速度中央値には、方策ごとに到達した走行の違いも反映されます。

各条件・試験・方向は学習1回と最終評価1走行です。観測次元の追加に伴い初期ネットワークの重みの形状も変わります。個々の走行でPPOが目標速度の成分を直接利用したか、複数学習シードでも同じ傾向が出るか、別マップでも同じ傾向が出るかは未確定です。

## 保存先と再現方法

{audit}[走行別指標](episodes.csv) · [各時点・条件・左右別集計](summary.csv) · [同一時点のペア比較](paired.csv)

リポジトリのルートから未使用の出力ディレクトリを指定します。

```bash
MPLCONFIGDIR=/tmp/round11-followup2-matplotlib .venv/bin/python -B -m experiments.scs_transfer.round11_followup2_observation_preflight --output {replay_preflight}/observation.json
.venv/bin/python -B -m experiments.scs_transfer.run_round11_followup2 --smoke --jobs 1 --comparison-condition multi_1to5s_w005 --trial D --model X-R --output-root {replay_preflight}/smoke
.venv/bin/python -B -m experiments.scs_transfer.run_round11_followup2 --output-root {replay} --jobs 4
{audit_command}.venv/bin/python -B -m experiments.scs_transfer.round11_followup2_report --output-root {replay}{options}
```
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--standard-root", type=Path, default=CPU_STANDARD_OUTPUT)
    parser.add_argument("--lookahead-root", type=Path, default=CPU_LOOKAHEAD_OUTPUT)
    parser.add_argument("--allow-partial", action="store_true", help="Write interim tables under partial_report/")
    parser.add_argument("--controls-only", action="store_true", help="Measure and validate saved controls without writing")
    args = parser.parse_args()
    root, standard, lookahead = (path.resolve() for path in (args.output_root, args.standard_root, args.lookahead_root))
    if not args.controls_only and _overlaps(root, (standard, lookahead)):
        parser.error("The report must have a separate output root.")
    if args.allow_partial and args.controls_only:
        parser.error("Choose either a partial report or a controls-only check.")
    by_key = _load_episodes(root, standard, lookahead, allow_partial=args.allow_partial, controls_only=args.controls_only)
    stats, paired = _aggregate(by_key)
    if args.controls_only:
        for stage in (FINAL, "intermediate"):
            print(stage, stats[(None, None, None), stage, SIDES[0]])
        return
    destination = root / "partial_report" if args.allow_partial else root
    destination.mkdir(parents=True, exist_ok=True)
    episodes = [row for run in by_key.values() for row in run.values()]
    if args.allow_partial:
        for episode in episodes:
            episode["evaluation_result"] = str(Path("..") / episode["evaluation_result"])
    write_csv(destination / "episodes.csv", episodes, ("condition", "trial", "direction", "timesteps", "side"))
    write_csv(destination / "summary.csv", list(stats.values()), ("condition", "trial", "direction", "timesteps", "side"))
    write_csv(destination / "paired.csv", list(paired.values()), ("condition", "trial", "direction", "timesteps"))
    if not args.allow_partial:
        from .round11_followup2_figure import draw_checkpoints

        draw_checkpoints(root)
    _write_text(destination / "report.md", _report(root, destination, standard, lookahead, stats, paired, by_key))
    print(destination / "report.md")


if __name__ == "__main__":
    main()
