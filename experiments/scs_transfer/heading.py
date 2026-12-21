"""Fixed-route heading reward options and post-action heading prediction."""

from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Real

from lookahead_learning.geometry import PreviewPath, angle_difference
from lookahead_learning.prediction import (
    MotionState, constant_acceleration_travel, estimate_acceleration, estimate_curvature,
)


HEADING_MODES = ("current", "predicted", "off")


def resolve_heading_mode(mode: str | None, enabled: bool, weight: float) -> str:
    """An explicit mode supersedes the legacy on/off switch."""
    if type(enabled) is not bool:
        raise ValueError("heading_reward_enabled must be a boolean")
    if isinstance(weight, bool) or not isinstance(weight, Real) or not math.isfinite(weight) or weight < 0.0:
        raise ValueError(f"heading_weight must be non-negative and finite: {weight!r}")
    if mode is None:
        return "current" if enabled else "off"
    if mode not in HEADING_MODES:
        raise ValueError(f"unsupported heading_mode: {mode!r}")
    return mode


def heading_reward_config(mode: str, weight: float) -> dict | None:
    """Keep current and off identical to their archived configuration formats."""
    if mode == "off":
        return None
    return {"enabled": True, "weight": weight, **({"mode": mode} if mode == "predicted" else {})}


def predicted_heading_errors(
    path: PreviewPath, reference_s_m: float, heading_ref_rad: float, current_error_rad: float, lookahead: Mapping,
) -> dict:
    """Compare turns over equal distances, even when the position goal is behind the car."""
    prediction = lookahead["prediction"]
    dt = prediction["dt_seconds"]
    times = lookahead.get("lookahead_times_s") or (lookahead["lookahead_time_s"],)
    before = lookahead["state_before"]
    pre = MotionState.from_mapping(before) if before is not None else None
    post = MotionState.from_mapping(lookahead["state_after"])
    estimate = estimate_curvature(pre, post, dt)
    curvature = estimate.kappa_hat_inv_m
    acceleration = 0.0
    if pre is not None and curvature is not None and prediction["motion_model"] == "constant_acceleration":
        acceleration = estimate_acceleration(pre.speed_mps, post.speed_mps, dt)

    remaining = path.total_length - reference_s_m
    horizons = []
    for time in times:
        fallback = estimate.skip_reason
        requested = 0.0 if fallback else constant_acceleration_travel(post.speed_mps, acceleration, time).distance_m
        clipped = requested > remaining and path.boundary_reason == "route_end"
        if requested > remaining and not clipped:
            fallback = "unvalidated_boundary"
        distance = remaining if clipped else requested
        target_s = min(path.total_length, reference_s_m + requested)
        if not fallback:
            try:
                target_heading = path.heading_at(target_s)
                if not math.isfinite(target_heading):
                    fallback = "nonfinite_reference_heading"
            except ValueError:
                fallback = "invalid_reference_heading"
        if fallback:
            distance, target_s, target_heading = 0.0, reference_s_m, heading_ref_rad

        # X turns are at most 90 degrees. Keep the ego turn unwrapped so that
        # a full extra revolution cannot cancel the heading penalty.
        turn = 0.0 if curvature is None else curvature * distance
        error = current_error_rad + turn - angle_difference(target_heading, heading_ref_rad)
        horizons.append({
            "time_s": time, "requested_distance_m": requested, "distance_m": distance,
            "reference_s_m": target_s, "heading_ref_rad": target_heading,
            "predicted_heading_rad": post.heading_rad + turn,
            "heading_error_rad": error, "capped_error_rad": min(abs(error), math.pi),
            "route_end_clipped": clipped, "fallback_reason": fallback,
        })
    return {
        "dpsi_rad": estimate.dpsi_rad, "ds_hist_m": estimate.ds_hist_m, "kappa_hat_inv_m": curvature,
        "acceleration_mps2": acceleration if curvature is not None else None,
        "horizons": horizons,
        "mean_capped_error_rad": math.fsum(point["capped_error_rad"] for point in horizons) / len(horizons),
    }
