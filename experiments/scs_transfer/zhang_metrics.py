"""Footprint clearance and passage criteria for a static avoidance reference."""

from __future__ import annotations

import math

import numpy as np


PEDESTRIAN_CLEARANCE_M = 0.50


def _rotation(heading_rad: float) -> np.ndarray:
    cosine, sine = math.cos(heading_rad), math.sin(heading_rad)
    return np.array(((cosine, -sine), (sine, cosine)))


def planned_path_clearance(env, *, interval_m: float = 0.10) -> dict:
    """Sample nominal chassis poses on the reference before taking a physics step."""
    from .policy_a_evaluate import _StaticParticipants

    if not math.isfinite(interval_m) or interval_m <= 0.0:
        raise ValueError("planned clearance interval must be positive and finite")
    path = env.avoidance_path
    raw = env.unwrapped
    pedestrian = raw.participant_scene == "02"
    if pedestrian:
        manager = raw.engine.static_pedestrian_manager
    else:
        manager = raw.engine.lead_vehicle_manager
    participants = _StaticParticipants(manager, env.geometry, pedestrian=pedestrian)
    ego = raw.agent
    corners_local = (np.asarray(ego.bounding_box) - ego.position) @ _rotation(ego.heading_theta)
    intervals = max(1, math.ceil(path.total_length / interval_m))
    distances = np.linspace(0.0, path.total_length, intervals + 1)
    clearances = []
    for distance in distances:
        s_m = float(distance)
        corners = corners_local @ _rotation(path.heading_at(s_m)).T + path.position_at(s_m)
        clearances.append(participants.clearances(corners))
    minima = [min(values) for values in zip(*clearances)]
    return {
        "planned_path_length_m": float(path.total_length),
        "planned_clearance_samples": len(distances),
        "planned_clearance_sample_interval_m": float(path.total_length / intervals),
        "planned_participant_minimum_clearances_m": minima,
        "planned_minimum_clearance_m": min(minima),
    }


def avoidance_task_success(result: dict) -> bool:
    """Apply the scene-specific passage criteria to evaluated physics metrics."""
    terminal_failure = any(result[name] for name in ("crash_vehicle", "crash_human", "out_of_road"))
    if (terminal_failure or result["termination_reason"] not in ("success", "wrong_lane_arrival")
            or not result["passed_all_participants"] or not result["goal_reached"] or result["minimum_clearance_m"] <= 0):
        return False
    scene = result["participant_scene"]
    if scene == "01":
        return True
    if scene == "02":
        return bool(result["passed_in_start_lane"] and result["minimum_clearance_m"] >= PEDESTRIAN_CLEARANCE_M)
    if scene == "07":
        return_row = result["return_to_start_lane"]
        return return_row is not None and return_row["before_second_participant"]
    raise ValueError(f"unsupported avoidance scene: {scene!r}")
