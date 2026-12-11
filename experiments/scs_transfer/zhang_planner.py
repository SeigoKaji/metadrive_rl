"""Static obstacle corridors and piecewise-jerk optimization on a straight road."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from typing import Sequence

import numpy as np
from osqp import OSQP
from scipy import sparse


@dataclass(frozen=True, slots=True)
class StaticObstacle:
    """Footprint bounds in road distance (s) and left-positive offset (l), in metres."""

    min_s_m: float
    max_s_m: float
    min_l_m: float
    max_l_m: float
    clearance_m: float = 0.20


@dataclass(frozen=True, slots=True)
class StaticPath:
    """Cubic segments with continuous offset, slope, and second derivative."""

    s_m: np.ndarray
    l_m: np.ndarray
    slope: np.ndarray
    second_derivative: np.ndarray

    def evaluate(self, s_m: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        query = np.asarray(s_m, dtype=float)
        if not np.all(np.isfinite(query) & (query >= self.s_m[0]) & (query <= self.s_m[-1])):
            raise ValueError("path query is outside the planned road interval")
        index = np.clip(np.searchsorted(self.s_m, query, side="right") - 1, 0, len(self.s_m) - 2)
        distance = query - self.s_m[index]
        segment_length = self.s_m[index + 1] - self.s_m[index]
        second = self.second_derivative[index]
        third = (self.second_derivative[index + 1] - second) / segment_length
        lateral = self.l_m[index] + distance * (
            self.slope[index] + distance * (second / 2.0 + distance * third / 6.0)
        )
        slope = self.slope[index] + distance * (second + distance * third / 2.0)
        return lateral, slope, second + distance * third


class StaticPathInfeasible(ValueError):
    """The given layout and limits admit no path through the tried corridors."""


def plan_static_path(
    *,
    start_s_m: float,
    end_s_m: float,
    start_l_m: float,
    road_bounds_m: tuple[float, float],
    ego_length_m: float,
    ego_width_m: float,
    obstacles: Sequence[StaticObstacle],
    start_slope: float = 0.0,
    interval_m: float = 0.5,
    curvature_limit_inv_m: float = 0.02,
) -> StaticPath:
    """Plan from the given pose to the start-lane centre using a static layout.

    Road bounds are the usable pavement edges before accounting for the ego
    footprint. The input frame is along a straight road with l=0 at the start
    lane centre. Pass only that lane's bounds when the vehicle must stay in it.
    Obstacle bounds may enclose any static footprint, including a circle.
    """

    road_lo, road_hi = road_bounds_m
    values = (start_s_m, end_s_m, start_l_m, start_slope, road_lo, road_hi,
              ego_length_m, ego_width_m, interval_m, curvature_limit_inv_m)
    if not all(map(math.isfinite, values)):
        raise ValueError("path parameters must be finite")
    if (end_s_m <= start_s_m or road_hi <= road_lo or
            min(ego_length_m, ego_width_m, interval_m, curvature_limit_inv_m) <= 0.0):
        raise ValueError("invalid straight-road interval, bounds, or vehicle dimensions")
    half_length = ego_length_m / 2.0
    half_width = ego_width_m / 2.0
    if road_hi - road_lo < ego_width_m:
        raise StaticPathInfeasible("road narrower than the vehicle")
    interval_count = math.ceil((end_s_m - start_s_m) / interval_m)
    s = np.linspace(start_s_m, end_s_m, interval_count + 1)
    ego_radius = math.hypot(half_length, half_width)
    obstacle_options = []
    for obstacle in sorted(obstacles, key=lambda box: box.min_s_m):
        values = (obstacle.min_s_m, obstacle.max_s_m, obstacle.min_l_m,
                  obstacle.max_l_m, obstacle.clearance_m)
        if (not all(map(math.isfinite, values)) or obstacle.min_s_m > obstacle.max_s_m
                or obstacle.min_l_m > obstacle.max_l_m or obstacle.clearance_m < 0.0):
            raise ValueError("invalid static obstacle bounds or clearance")
        # The ego's longitudinal reach at any yaw is bounded by its half-diagonal.
        longitudinal_pad = ego_radius + obstacle.clearance_m
        affected = (s[1:] >= obstacle.min_s_m - longitudinal_pad) & (
            s[:-1] <= obstacle.max_s_m + longitudinal_pad
        )
        if not np.any(affected):
            continue
        right_limit = min(road_hi, obstacle.min_l_m - obstacle.clearance_m)
        left_limit = max(road_lo, obstacle.max_l_m + obstacle.clearance_m)
        candidates = ((road_lo, right_limit), (left_limit, road_hi))
        options = sorted(
            (bounds for bounds in candidates if bounds[1] - bounds[0] >= ego_width_m),
            key=lambda bounds: bounds[1] - bounds[0],
            reverse=True,
        )
        if not options:
            raise StaticPathInfeasible("static obstacle leaves no corridor wide enough to pass")
        obstacle_options.append((affected, options))

    # Try the passage with more room first. Retry other sides if the full
    # corridor overlaps itself or cannot accommodate the endpoint/curvature constraints.
    for chosen_sides in product(*(options for _, options in obstacle_options)):
        lower = np.full(interval_count, road_lo)
        upper = np.full(interval_count, road_hi)
        for (affected, _), (side_lo, side_hi) in zip(obstacle_options, chosen_sides, strict=True):
            lower[affected] = np.maximum(lower[affected], side_lo)
            upper[affected] = np.minimum(upper[affected], side_hi)
        if np.any(upper - lower < ego_width_m):
            continue
        solution = _solve_corridor(
            s, lower + half_width, upper - half_width, half_length,
            start_l_m, start_slope, curvature_limit_inv_m,
        )
        if solution is not None:
            return StaticPath(s, *solution.T)
    raise StaticPathInfeasible("no static corridor satisfies the pose and curvature limits")


def _solve_corridor(
    s: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    half_length: float,
    start_l_m: float,
    start_slope: float,
    curvature_limit: float,
) -> np.ndarray | None:
    h = float(s[1] - s[0])
    size = 3 * len(s)
    rows: list[int] = []
    columns: list[int] = []
    coefficients: list[float] = []
    lower_limits: list[float] = []
    upper_limits: list[float] = []

    def constrain(indices: tuple[int, ...], values: tuple[float, ...], lo: float, hi: float) -> None:
        rows.extend([len(lower_limits)] * len(indices))
        columns.extend(indices)
        coefficients.extend(values)
        lower_limits.append(lo)
        upper_limits.append(hi)

    for i, (lo, hi) in enumerate(zip(lower, upper, strict=True)):
        l, slope, second = (3 * i, 3 * i + 1, 3 * i + 2)
        next_l, next_slope, next_second = (l + 3, slope + 3, second + 3)
        # A constant third derivative integrates to these two continuity equations.
        constrain((next_l, l, slope, second, next_second),
                  (1.0, -1.0, -h, -(h * h) / 3.0, -(h * h) / 6.0), 0.0, 0.0)
        constrain((next_slope, slope, second, next_second),
                  (1.0, -1.0, -h / 2.0, -h / 2.0), 0.0, 0.0)

        # If all four Bézier control points for each cubic l ± a*l' stay
        # in bounds, so does the curve between the knots. Adding half the
        # width bounds the lateral reach of the rotating chassis since
        # |sin(atan(l'))| <= |l'| and |cos(atan(l'))| <= 1.
        for lever in (-half_length, half_length):
            constrain((l, slope), (1.0, lever), lo, hi)
            constrain((l, slope, second), (1.0, lever + h / 3.0, lever * h / 3.0), lo, hi)
            constrain((next_l, next_slope, next_second),
                      (1.0, lever - h / 3.0, -lever * h / 3.0), lo, hi)
            constrain((next_l, next_slope), (1.0, lever), lo, hi)

    for i in range(len(s)):
        # On a straight guide, curvature is l'' / (1 + l'^2)^1.5.
        constrain((3 * i + 2,), (1.0,), -curvature_limit, curvature_limit)
    for index, value in ((0, start_l_m), (1, start_slope), (2, 0.0),
                         (size - 3, 0.0), (size - 2, 0.0), (size - 1, 0.0)):
        constrain((index,), (1.0,), value, value)

    # Minimize squared offset, slope, second derivative, and third derivative.
    # A common knot spacing lets the common integration factor cancel.
    regularization = sparse.diags(np.tile((1.0, 20.0, 500.0), len(s)), format="csc")
    jerk_rows = np.arange(len(s) - 1)
    second_indices = 3 * jerk_rows + 2
    jerk = sparse.csc_matrix(
        (np.tile((-1.0 / h, 1.0 / h), len(jerk_rows)),
         (np.repeat(jerk_rows, 2), np.column_stack((second_indices, second_indices + 3)).ravel())),
        shape=(len(jerk_rows), size),
    )
    constraints = sparse.csc_matrix(
        (coefficients, (rows, columns)), shape=(len(lower_limits), size),
    )
    low = np.asarray(lower_limits)
    high = np.asarray(upper_limits)
    solver = OSQP()
    solver.setup(
        P=sparse.triu(regularization + 10000.0 * (jerk.T @ jerk), format="csc"),
        q=np.zeros(size), A=constraints, l=low, u=high,
        verbose=False, eps_abs=1e-6, eps_rel=1e-6, max_iter=20000, polishing=True,
    )
    result = solver.solve(raise_error=False)
    if result.info.status_val in (3, 4):
        return None
    if result.info.status_val not in (1, 2):
        raise RuntimeError(f"piecewise-jerk optimization failed: {result.info.status}")
    actual = constraints @ result.x
    if np.any(actual < low - 2e-5) or np.any(actual > high + 2e-5):
        raise RuntimeError("piecewise-jerk optimization returned a constraint violation")
    return result.x.reshape(-1, 3)
