"""Measure the driven trajectory and preserve the environment's reward values."""

from __future__ import annotations

import math
from collections import Counter
from itertools import groupby
from statistics import fmean
from typing import Any, Sequence


STOP_SPEED_KMH = 1.0
STOP_SECONDS = 2.0
ACCEL_THRESHOLD_MPS2 = 0.8
REWARD_TERMS = ("progress", "speed", "lateral_accel", "prediction", "terminal", "total")
OPTIONAL_REWARD_TERMS = ("heading", "start_lane_center")


def recorded_reward_terms(row: dict[str, Any]) -> tuple[str, ...]:
    """Include optional terms only in traces that record them."""
    optional = tuple(term for term in OPTIONAL_REWARD_TERMS if f"reward_{term}" in row)
    return (*REWARD_TERMS[:-2], *optional, *REWARD_TERMS[-2:])


def _samples(rows: Sequence[dict[str, Any]], key: str) -> list[float]:
    return [number for row in rows if (number := row.get(key)) is not None]


def _mean(values: Sequence[float]) -> float | None:
    return fmean(values) if values else None


def _max(values: Sequence[float]) -> float | None:
    return max(values) if values else None


def _low_speed_runs(rows: list[dict[str, Any]], dt: float) -> list[dict[str, Any]]:
    """Find consecutive low-speed samples inside one physical region."""

    episodes = []
    for region, group in groupby(
        rows, lambda row: row["region"] if row["speed_kmh"] < STOP_SPEED_KMH else None
    ):
        run = list(group)
        if region in (None, "outside"):
            continue
        start, end = run[0]["step"], run[-1]["step"]
        duration = (end - max(1, start) + 1) * dt
        if duration + 1e-9 < STOP_SECONDS:
            continue
        episodes.append({
            "region": "initial" if start == 0 else region,
            "first_step": start,
            "last_step": end,
            "duration_s": duration,
            "position_xy": [run[0]["x_m"], run[0]["y_m"]],
            "route_s_m": run[0]["route_s_m"],
            "restarted": end < rows[-1]["step"] and rows[end + 1]["speed_kmh"] >= STOP_SPEED_KMH,
        })
    return episodes


def _turn_crossing(rows: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    """Track ordered crossings through the intended turn's physical roadway."""

    entry = None
    for previous, current in zip(rows, rows[1:]):
        if current["turn_footprint"] and previous["turn_phase"] == "before":
            entry = current["speed_kmh"]
        if not current["turn_footprint"] and entry is not None:
            if previous["turn_footprint"] and current["turn_phase"] == "after" and current["on_route_road"]:
                return entry, current["speed_kmh"]
            # A broken footprint sequence needs a new entry from the approach.
            if previous["turn_footprint"]:
                entry = None
    first_entry = next(
        (current["speed_kmh"] for previous, current in zip(rows, rows[1:])
         if previous["turn_phase"] == "before" and current["turn_footprint"]),
        None,
    )
    return first_entry, None


def _accel_stats(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    values = [abs(v) for v in _samples(rows, f"{prefix}_mps2")]
    excesses = [max(0.0, v - ACCEL_THRESHOLD_MPS2) for v in values]
    return {
        f"{prefix}_mae_mps2": _mean(values),
        f"{prefix}_max_abs_mps2": _max(values),
        f"{prefix}_exceedance_rate": _mean([v > 0 for v in excesses]),
        f"{prefix}_mean_excess_mps2": _mean(excesses),
        f"{prefix}_max_excess_mps2": _max(excesses),
        f"{prefix}_samples": len(values),
    }


def summarize_episode(
    rows: list[dict[str, Any]], *, dt: float, termination_reason: str
) -> dict[str, Any]:
    """Summarize an episode. Row 0 is the reset state and has no reward."""

    executed = rows[1:]
    final = rows[-1]
    speed = _samples(executed, "speed_kmh")
    offsets = _samples(executed, "lateral_offset_m")
    lane = [row["in_target_lane"] for row in executed if row["in_target_lane"] is not None]
    departed = any(not inside for inside in lane)
    first_departure = next((row for row in executed if row["in_target_lane"] is False), None)
    stops = _low_speed_runs(rows, dt)
    turn_stops = [run for run in stops if run["region"] == "turn"]
    stopped_elsewhere = any(run["region"] in {"before", "after"} for run in stops)
    noninitial_stops = [run for run in stops if run["region"] != "initial"]
    turn_speed = _samples([row for row in executed if row["region"] == "turn"], "speed_kmh")
    entry_speed, exit_speed = _turn_crossing(rows)
    prediction_errors = _samples(executed, "prediction_error_m")
    success = termination_reason == "success"
    turn_pass = exit_speed is not None
    timeout = termination_reason == "max_step_truncation" or bool(final["max_step"])
    approach_speed = next((row["speed_kmh"] for row in executed
                           if row["region"] == "before"
                           and row["turn_start_s_m"] - 10 <= row["route_s_m"]), None)
    recovery_speed = next((row["speed_kmh"] for row in executed
                           if row["region"] == "after"
                           and row["turn_end_s_m"] + 10 <= row["route_s_m"]), None)
    return {
        "episode": final["episode"],
        "episode_length": len(executed),
        "episode_time_s": len(executed) * dt,
        "success": success,
        "turn_pass": turn_pass,
        "turn_stop": bool(turn_stops),
        "restart_after_turn_stop": any(run["restarted"] for run in turn_stops) if turn_stops else None,
        "restart_after_stop": any(run["restarted"] for run in noninitial_stops) if noninitial_stops else None,
        "any_noninitial_stop": bool(turn_stops) or stopped_elsewhere,
        "start_stop": any(run["region"] == "initial" for run in stops),
        "pre_turn_stop": any(run["region"] == "before" for run in stops),
        "post_turn_stop": any(run["region"] == "after" for run in stops),
        "stopped_until_timeout": timeout and any(
            run["last_step"] == final["step"] for run in stops
        ),
        "lane_departure": departed,
        "first_lane_departure_xy": (
            [first_departure["x_m"], first_departure["y_m"]] if first_departure is not None else None
        ),
        "strict_success": success and turn_pass and not departed and not turn_stops and not stopped_elsewhere,
        "timeout": timeout,
        "out_of_road": bool(final["out_of_road"]),
        "crash": bool(final["crash"] or final["crash_vehicle"] or final["crash_object"]),
        "termination_reason": termination_reason,
        "goal_time_s": len(executed) * dt if success else None,
        "mean_speed_kmh": _mean(speed),
        "turn_enter_speed_kmh": entry_speed,
        "turn_exit_speed_kmh": exit_speed,
        "turn_min_speed_kmh": min(turn_speed) if turn_speed else None,
        "turn_mean_speed_kmh": _mean(turn_speed),
        "approach_speed_10m_kmh": approach_speed,
        "approach_speed_delta_kmh": (
            entry_speed - approach_speed if entry_speed is not None and approach_speed is not None else None
        ),
        "recovery_speed_10m_kmh": recovery_speed,
        "recovery_speed_delta_kmh": (
            recovery_speed - exit_speed if recovery_speed is not None and exit_speed is not None else None
        ),
        "time_in_target_lane_ratio": _mean(lane),
        "lateral_offset_mae_m": _mean([abs(v) for v in offsets]),
        "lateral_offset_max_abs_m": _max([abs(v) for v in offsets]),
        "lateral_offset_rmse_m": math.sqrt(fmean(v * v for v in offsets)) if offsets else None,
        **_accel_stats(executed, "required_lateral_accel"),
        **_accel_stats(executed, "measured_lateral_accel"),
        "prediction_error_mean_m": _mean(prediction_errors),
        "prediction_error_max_m": _max(prediction_errors),
        "prediction_error_samples": len(prediction_errors),
        "total_reward": math.fsum(row["reward_total"] for row in executed),
        **{f"reward_{term}": math.fsum(row[f"reward_{term}"] for row in executed)
           for term in recorded_reward_terms(rows[0]) if term != "total"},
        "reward_reconciliation_max_abs_error": max(row["reward_abs_error"] for row in executed),
        "initial_speed_kmh": rows[0]["speed_kmh"],
        "first_step_speed_kmh": rows[1]["speed_kmh"],
        "first_step_acceleration_mps2": rows[1]["acceleration_mps2"],
        "first_step_required_lateral_accel_mps2": rows[1]["required_lateral_accel_mps2"],
        "first_step_measured_lateral_accel_mps2": rows[1]["measured_lateral_accel_mps2"],
        "first_step_prediction_error_m": rows[1]["prediction_error_m"],
        "first_step_reward_lateral_accel": rows[1]["reward_lateral_accel"],
        "first_step_reward_prediction": rows[1]["reward_prediction"],
        **{f"first_step_reward_{term}": rows[1][f"reward_{term}"]
           for term in OPTIONAL_REWARD_TERMS if f"reward_{term}" in rows[1]},
        "stops": stops,
    }


def reward_windows(
    rows: list[dict[str, Any]], episode: dict[str, Any], dt: float
) -> list[dict[str, Any]]:
    """Keep position, duration and sample count with every reward comparison."""

    window_steps = math.ceil(STOP_SECONDS / dt - 1e-9)
    windows = []
    for region, group in groupby(rows[1:], lambda row: row["region"]):
        interval = list(group)
        windows.append(("approach" if region == "before" else region, interval))
    windows.append(("start", rows[1 : window_steps + 1]))
    for stop in episode["stops"]:
        start = max(1, stop["first_step"])
        windows.append(("pre_stop", rows[max(1, start - window_steps) : start]))
        windows.append(("stopped", rows[start : stop["last_step"] + 1]))

    result = []
    for phase, interval in windows:
        if not interval:
            continue
        start = rows[interval[0]["step"] - 1]
        end = interval[-1]
        stats = {
            "episode": episode["episode"],
            "phase": phase,
            "region": interval[0]["region"],
            "steps": len(interval),
            "seconds": len(interval) * dt,
            "start_step": interval[0]["step"],
            "end_step": end["step"],
            "start_time_s": start["time_s"],
            "end_time_s": end["time_s"],
            "start_s_m": start["route_s_m"],
            "end_s_m": end["route_s_m"],
            "start_x_m": start["x_m"],
            "start_y_m": start["y_m"],
            "start_speed_kmh": start["speed_kmh"],
            "end_speed_kmh": end["speed_kmh"],
            "mean_speed_kmh": fmean(row["speed_kmh"] for row in interval),
        }
        for term in recorded_reward_terms(interval[0]):
            values = [row[f"reward_{term}"] for row in interval]
            stats[f"reward_{term}_sum"] = math.fsum(values)
            stats[f"reward_{term}_mean"] = fmean(values)
        result.append(stats)
    return result


def aggregate_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    rates = (
        "success", "turn_pass", "turn_stop", "restart_after_turn_stop", "restart_after_stop", "any_noninitial_stop",
        "start_stop", "pre_turn_stop", "post_turn_stop", "stopped_until_timeout", "lane_departure",
        "strict_success", "timeout", "out_of_road", "crash",
    )
    variable_metrics = (
        "turn_enter_speed_kmh", "turn_exit_speed_kmh", "turn_min_speed_kmh",
        "turn_mean_speed_kmh", "approach_speed_10m_kmh", "approach_speed_delta_kmh",
        "recovery_speed_10m_kmh", "recovery_speed_delta_kmh",
        "time_in_target_lane_ratio", "lateral_offset_mae_m",
        "lateral_offset_max_abs_m", "lateral_offset_rmse_m",
        "required_lateral_accel_mae_mps2", "required_lateral_accel_max_abs_mps2",
        "required_lateral_accel_exceedance_rate", "required_lateral_accel_mean_excess_mps2",
        "required_lateral_accel_max_excess_mps2", "required_lateral_accel_samples",
        "measured_lateral_accel_mae_mps2", "measured_lateral_accel_max_abs_mps2",
        "measured_lateral_accel_exceedance_rate", "measured_lateral_accel_mean_excess_mps2",
        "measured_lateral_accel_max_excess_mps2", "measured_lateral_accel_samples",
        "prediction_error_mean_m", "prediction_error_max_m",
        "prediction_error_samples",
    )
    cumulative_metrics = ("goal_time_s", "episode_length", "total_reward", "reward_progress",
                          "reward_speed", "reward_lateral_accel", "reward_prediction", "reward_terminal")
    cumulative_metrics += tuple(f"reward_{term}" for term in OPTIONAL_REWARD_TERMS
                                if any(f"reward_{term}" in row for row in episodes))
    return {
        "evaluation_episodes": len(episodes),
        "termination_reason_counts": dict(Counter(row["termination_reason"] for row in episodes)),
        **{f"{key}_rate": _mean(_samples(episodes, key)) for key in rates},
        **{key: _mean(_samples(episodes, key)) for key in variable_metrics},
        **{f"mean_{key}": _mean(_samples(episodes, key)) for key in cumulative_metrics},
    }
