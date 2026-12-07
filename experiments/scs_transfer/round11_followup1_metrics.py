"""Geometry and measured-speed outcomes for a branch of Round 11 follow-up 1."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from statistics import fmean
from typing import Any


DECELERATION_MIN_MPS2 = 0.1
DECELERATION_MIN_SECONDS = 0.3
SPEED_TRACKING_TOLERANCE_KMH = 3.0

Row = dict[str, Any]


def distance_to_entry(row: Row) -> float:
    """Signed distance on the fixed target-lane route. Positive is upstream."""
    return row["turn_start_s_m"] - row["route_s_m"]


def turn_crossing_indices(rows: Sequence[Row]) -> tuple[int | None, int | None]:
    """Locate the first physical entrance and first ordered exit, as in telemetry._turn_crossing."""
    first_entry = None
    in_crossing = False
    for index in range(1, len(rows)):
        previous, current = rows[index - 1], rows[index]
        if previous["turn_phase"] == "before" and current["turn_footprint"]:
            if first_entry is None:
                first_entry = index
            in_crossing = True
        if in_crossing and previous["turn_footprint"] and not current["turn_footprint"]:
            if current["turn_phase"] == "after" and current["on_route_road"]:
                return first_entry, index
            in_crossing = False
    return first_entry, None


def _target_speed(row: Row) -> float | None:
    if "target_speed_kmh" in row:
        return row["target_speed_kmh"]
    desired = row["speed_reward_details"]["desired_speed_mps"]
    return None if desired is None else desired * 3.6


def _sample(row: Row | None) -> Row | None:
    if row is None:
        return None
    speed, target = row["speed_kmh"], _target_speed(row)
    return {
        "step": row["step"], "time_s": row["time_s"],
        "route_s_m": row["route_s_m"], "distance_to_entry_m": distance_to_entry(row),
        "position_xy": [row["x_m"], row["y_m"]],
        "in_target_lane": row["in_target_lane"],
        "speed_kmh": speed, "target_speed_kmh": target,
        "speed_error_kmh": None if target is None else speed - target,
    }


def _departure(row: Row | None) -> Row | None:
    if row is None:
        return None
    offset = row["lateral_offset_m"]
    direction = "right" if offset > 0 else "left" if offset < 0 else "indeterminate"
    return {**_sample(row), "lateral_offset_m": offset, "direction": direction}


def _speed_tracking(rows: Sequence[Row]) -> Row:
    errors = [
        row["speed_kmh"] - target
        for row in rows
        if (target := _target_speed(row)) is not None
    ]
    absolute_errors = [abs(error) for error in errors]
    return {
        "samples": len(rows), "target_samples": len(errors),
        "mean_error_kmh": fmean(errors) if errors else None,
        "mean_absolute_error_kmh": fmean(absolute_errors) if errors else None,
        "max_absolute_error_kmh": max(absolute_errors, default=None),
        "within_3_kmh_fraction": (
            fmean(error <= SPEED_TRACKING_TOLERANCE_KMH for error in absolute_errors)
            if errors else None
        ),
    }


def _deceleration_runs(rows: Sequence[Row]) -> Iterator[tuple[int, int, int]]:
    """Yield onset, first confirmation and last state of sustained speed decreases."""
    start = confirmed = None
    for index in range(1, len(rows)):
        before, after = rows[index - 1], rows[index]
        dt = after["time_s"] - before["time_s"]
        drop_mps = (before["speed_kmh"] - after["speed_kmh"]) / 3.6
        if drop_mps + 1e-9 >= DECELERATION_MIN_MPS2 * dt:
            if start is None:
                start = index - 1
            if confirmed is None and after["time_s"] - rows[start]["time_s"] + 1e-9 >= DECELERATION_MIN_SECONDS:
                confirmed = index
        else:
            if confirmed is not None:
                yield start, confirmed, index - 1
            start = confirmed = None
    if confirmed is not None:
        yield start, confirmed, len(rows) - 1


def _deceleration(
    rows: Sequence[Row], run: tuple[int, int, int] | None,
    branch: int, entry: int | None, exit_: int | None,
) -> Row | None:
    if run is None:
        return None
    start, confirmed, end = run
    row = rows[start]
    if start < branch:
        phase = "pre_branch"
    elif exit_ is not None and start >= exit_:
        phase = "after_exit"
    elif entry is not None and start >= entry:
        phase = "turn"
    elif row["turn_phase"] == "before":
        phase = "approach"
    else:
        phase = "entry_not_reached"
    return {
        **_sample(row), "phase": phase, "confirmed_step": rows[confirmed]["step"],
        "end_step": rows[end]["step"], "duration_s": rows[end]["time_s"] - row["time_s"],
        "speed_drop_kmh": row["speed_kmh"] - rows[end]["speed_kmh"],
    }


def measure_rollout(rows: Sequence[Row], *, branch_step: int, termination_reason: str) -> Row:
    """Measure one complete trace, including its common PPO prefix and reset row.

    The approach sample is the first observed state at or within 10 m while
    still before the physical turn. Tracking after the branch uses post-action
    samples before entry and samples on the curved-road footprint.
    """
    if not 0 <= branch_step < len(rows) or any(row["step"] != index for index, row in enumerate(rows)):
        raise ValueError("rollout rows must run from reset through the branch in step order")
    entry, exit_ = turn_crossing_indices(rows)
    through_exit = rows if exit_ is None else rows[:exit_ + 1]
    approach = [row for row in rows[branch_step:entry] if row["turn_phase"] == "before"]
    ten_m = next((row for row in approach if distance_to_entry(row) <= 10.0), None)
    departure_before_exit = next((row for row in through_exit if not row["in_target_lane"]), None)
    first_departure = next((row for row in rows if not row["in_target_lane"]), None)
    branch_departure = next(
        (row for before, row in zip(through_exit[branch_step:], through_exit[branch_step + 1:])
         if before["in_target_lane"] and not row["in_target_lane"]),
        None,
    )
    deceleration_runs = list(_deceleration_runs(rows))
    first_after_branch = next((run for run in deceleration_runs if run[0] >= branch_step), None)
    first_brake = next((index for index in range(branch_step + 1, len(rows)) if rows[index]["brake"] > 0), None)
    brake_start = None
    if first_brake is not None:
        brake_start = {**_sample(rows[first_brake - 1]), "applied_brake": rows[first_brake]["brake"]}
    return {
        "branch": _sample(rows[branch_step]),
        "turn_entered": entry is not None, "turn_passed": exit_ is not None,
        "turn_passed_in_target_lane": exit_ is not None and departure_before_exit is None,
        "entry": _sample(None if entry is None else rows[entry]),
        "approach_10m": _sample(ten_m),
        "exit": _sample(None if exit_ is None else rows[exit_]),
        "first_lane_departure": _departure(departure_before_exit),
        "first_lane_departure_after_branch": _departure(branch_departure),
        "first_lane_departure_anywhere": _departure(first_departure),
        "deceleration_start": _deceleration(
            rows, deceleration_runs[0] if deceleration_runs else None, branch_step, entry, exit_,
        ),
        "post_branch_deceleration_start": _deceleration(rows, first_after_branch, branch_step, entry, exit_),
        "decelerating_at_branch": any(start < branch_step <= end for start, _, end in deceleration_runs),
        "first_brake_command_post_branch": brake_start,
        "timeout": termination_reason == "max_step_truncation" or bool(rows[-1]["max_step"]),
        "termination_reason": termination_reason,
        "speed_tracking": {
            "approach": _speed_tracking([row for row in approach if row["step"] > branch_step]),
            "turn": _speed_tracking([row for row in through_exit[branch_step + 1:] if row["turn_footprint"]]),
        },
    }
