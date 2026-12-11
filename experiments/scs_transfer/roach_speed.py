"""Roach speed target along the episode's tracking reference."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from lookahead_learning.adapter import HostContractError
from lookahead_learning.geometry import ContinuousReferencePath, PreviewPath, RouteCurvatureProfile, project_to_path


TARGET_DECELERATION_MPS2 = 2.0
SPEED_LOOKAHEAD_DISTANCE_M = 100
_SAMPLE_DISTANCES_M = np.arange(SPEED_LOOKAHEAD_DISTANCE_M + 1, dtype=float)


def roach_speed_quality(
    actual_speed_mps: float, desired_speed_mps: float, max_speed_mps: float, *, lambda_over: float = 0.0,
) -> float:
    """Evaluate the unweighted speed reward with an optional excess-speed penalty."""
    error_mps = actual_speed_mps - desired_speed_mps
    penalty_mps = abs(error_mps) + lambda_over * max(error_mps, 0.0)
    return 1.0 - penalty_mps / max_speed_mps


class RoachSpeedProfile:
    def __init__(self, path: PreviewPath, max_speed_mps: float, max_lateral_accel_mps2: float):
        if not math.isfinite(max_speed_mps) or max_speed_mps <= 0.0:
            raise ValueError(f"max_speed_mps must be positive and finite: {max_speed_mps}")
        self.path = path
        self.max_speed_mps = max_speed_mps
        self._max_speed_squared = max_speed_mps**2
        self._max_lateral_accel_mps2 = max_lateral_accel_mps2
        if not isinstance(path, ContinuousReferencePath):
            curvature = RouteCurvatureProfile.from_path(path)
            self._curvature = np.abs(curvature.curvatures_inv_m)
            self._lane_starts = np.asarray(path.lane_starts)
            self._curve_speed_squared = self._allowed_speed_squared(self._curvature)

    def _allowed_speed_squared(self, curvature: np.ndarray) -> np.ndarray:
        # Straight and near-straight lanes retain the exact speed ceiling.
        minimum_curvature = self._max_lateral_accel_mps2 / self._max_speed_squared
        allowed = np.full_like(curvature, self._max_speed_squared)
        np.divide(self._max_lateral_accel_mps2, curvature, out=allowed, where=curvature > minimum_curvature)
        return allowed

    def target_at(self, s_m: float) -> tuple[float, float | None, float | None, int]:
        """Return desired speed, limiting distance/curvature, and sample count."""
        if not 0.0 <= s_m <= self.path.total_length:
            raise ValueError(f"Roach speed projection {s_m} m is outside the reference route")

        remaining_m = self.path.total_length - s_m
        horizon_m = min(SPEED_LOOKAHEAD_DISTANCE_M, remaining_m)
        offsets = _SAMPLE_DISTANCES_M[:int(horizon_m) + 1]
        positions = s_m + offsets
        if remaining_m <= SPEED_LOOKAHEAD_DISTANCE_M:
            if horizon_m > offsets[-1]:
                offsets = np.append(offsets, horizon_m)
                positions = np.append(positions, self.path.total_length)
            else:
                positions[-1] = self.path.total_length

        if isinstance(self.path, ContinuousReferencePath):
            curvature = np.abs(self.path.curvatures_at(positions))
            curve_speed_squared = self._allowed_speed_squared(curvature)
        else:
            # A shared endpoint takes the following lane's curvature, as in ReferencePath.
            lanes = np.searchsorted(self._lane_starts, positions, side="right") - 1
            curvature = self._curvature[lanes]
            curve_speed_squared = self._curve_speed_squared[lanes]
        allowed_squared = curve_speed_squared + 2.0 * TARGET_DECELERATION_MPS2 * offsets
        limiting = int(allowed_squared.argmin())
        if allowed_squared[limiting] >= self._max_speed_squared:
            return self.max_speed_mps, None, None, len(offsets)
        return (
            math.sqrt(allowed_squared[limiting]),
            float(offsets[limiting]),
            float(curvature[limiting]),
            len(offsets),
        )

    def evaluate(
        self, position: Sequence[float], speed_mps: float, weight: float, *, lambda_over: float = 0.0,
    ) -> dict:
        projection = project_to_path(self.path, position)
        if not projection.valid:
            if projection.reason == "ambiguous_projection":
                # Follow the fixed-route preview policy for an ambiguous projection.
                return {"skip_reason": projection.reason}
            raise HostContractError(f"invalid Roach speed reward projection: {projection.reason}")
        assert projection.s_proj is not None
        desired, distance, curvature, count = self.target_at(projection.s_proj)
        quality = roach_speed_quality(speed_mps, desired, self.max_speed_mps, lambda_over=lambda_over)
        return {
            "desired_speed_mps": desired,
            "normalized_reward": quality,
            "weighted_reward": weight * quality,
            "limiting_distance_m": distance,
            "limiting_curvature_inv_m": curvature,
            "reference_s_m": projection.s_proj,
            "sample_count": count,
        }
