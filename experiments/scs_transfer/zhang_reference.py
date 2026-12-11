"""Adapt a fixed straight-road avoidance plan to arc-length preview geometry."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize_scalar

from lookahead_learning.geometry import (
    ContinuousReferencePath, GeometryError, Point2, ProjectionResult, ReferencePath, angle_difference,
)

from .zhang_planner import StaticObstacle, StaticPathInfeasible, plan_static_path

if TYPE_CHECKING:
    from .zhang_planner import StaticPath


_PLAN_INTERVAL_M = 0.5
_ARC_LENGTH_SAMPLE_STEP_M = 0.1
_CURVATURE_LIMIT_INV_M = 0.02
_VEHICLE_CLEARANCE_M = 0.45
_PEDESTRIAN_CLEARANCE_M = 0.60


def zhang_planner_description() -> dict[str, str | float | int]:
    return {
        "version": 1,
        "interval_m": _PLAN_INTERVAL_M,
        "arc_length_sample_step_m": _ARC_LENGTH_SAMPLE_STEP_M,
        "curvature_limit_inv_m": _CURVATURE_LIMIT_INV_M,
        "vehicle_clearance_m": _VEHICLE_CLEARANCE_M,
        "pedestrian_clearance_m": _PEDESTRIAN_CLEARANCE_M,
        "lane_selection": "start_lane_first",
    }


class ZhangReferencePath(ContinuousReferencePath):
    """Keep the planner's cubic curve and index it by the curve's arc length."""

    def __init__(self, plan: StaticPath, origin: np.ndarray, heading_rad: float):
        self.plan = plan
        self._origin = origin
        self._heading_rad = heading_rad
        self._forward = np.array([math.cos(heading_rad), math.sin(heading_rad)])
        self._left = np.array([-self._forward[1], self._forward[0]])

        # Subdivide each cubic for a dense, monotone arc-length lookup. Position
        # and derivative queries then evaluate the original cubic at the mapped s.
        intervals = np.diff(plan.s_m)
        count = math.ceil(float(intervals.max()) / _ARC_LENGTH_SAMPLE_STEP_M)
        fractions = np.arange(count) / count
        samples = plan.s_m[:-1, None] + intervals[:, None] * fractions
        self._road_s = np.r_[samples.ravel(), plan.s_m[-1]]
        self._lateral, slopes, second_derivatives = plan.evaluate(self._road_s)
        arc_scale = np.hypot(1.0, slopes)
        self._arc_s = np.r_[0.0, np.cumsum(np.diff(self._road_s) * (arc_scale[:-1] + arc_scale[1:]) / 2.0)]
        self._abs_curvatures = np.abs(second_derivatives) / arc_scale**3
        self._projection_cache: tuple[Point2, ProjectionResult] | None = None

    @property
    def total_length(self) -> float:
        return float(self._arc_s[-1])

    def _road_distance_at(self, s: float) -> float:
        if not 0.0 <= s <= self.total_length:
            raise GeometryError(f"s={s} is outside the finite avoidance path [0, {self.total_length}]")
        return float(np.interp(s, self._arc_s, self._road_s))

    def position_at(self, s: float) -> Point2:
        road_s = self._road_distance_at(s)
        lateral, _, _ = self.plan.evaluate(road_s)
        x, y = self._origin + road_s * self._forward + lateral * self._left
        return float(x), float(y)

    def heading_at(self, s: float) -> float:
        _, slope, _ = self.plan.evaluate(self._road_distance_at(s))
        return angle_difference(self._heading_rad + math.atan(slope), 0.0)

    def curvature_at(self, s: float) -> float:
        _, slope, second_derivative = self.plan.evaluate(self._road_distance_at(s))
        return float(second_derivative / math.hypot(1.0, slope)**3)

    def curvatures_at(self, distances: Sequence[float]) -> np.ndarray:
        distances = np.asarray(distances, dtype=float)
        if np.any((distances < 0.0) | (distances > self.total_length) | ~np.isfinite(distances)):
            raise GeometryError("curvature distances are outside the finite avoidance path")
        _, slope, second_derivative = self.plan.evaluate(np.interp(distances, self._arc_s, self._road_s))
        return second_derivative / np.hypot(1.0, slope)**3

    def max_abs_curvature(self, s_proj_m: float, s_goal_m: float) -> float:
        """Read the sampled maximum, including the exact interval end values."""
        if not 0.0 <= s_proj_m <= s_goal_m <= self.total_length:
            raise GeometryError("curvature interval is outside the finite avoidance path")
        first = np.searchsorted(self._arc_s, s_proj_m, side="left")
        last = np.searchsorted(self._arc_s, s_goal_m, side="right")
        return max(
            abs(self.curvature_at(s_proj_m)),
            abs(self.curvature_at(s_goal_m)),
            float(np.max(self._abs_curvatures[first:last], initial=0.0)),
        )

    def project(self, point: Point2) -> ProjectionResult:
        if self._projection_cache is not None and self._projection_cache[0] == point:
            return self._projection_cache[1]
        offset = point - self._origin
        road_s = float(offset @ self._forward)
        l = float(offset @ self._left)

        def distance_squared(s: float) -> float:
            lateral, _, _ = self.plan.evaluate(s)
            return (s - road_s)**2 + (lateral - l)**2

        # Seed the local refinement with the nearest point over the whole curve.
        distances = (self._road_s - road_s)**2 + (self._lateral - l)**2
        index = int(np.argmin(distances))
        lo, hi = self._road_s[max(0, index - 1)], self._road_s[min(len(self._road_s) - 1, index + 1)]
        optimized = minimize_scalar(distance_squared, bounds=(lo, hi), method="bounded",
                                    options={"xatol": 1e-7})
        nearest = min((lo, float(self._road_s[index]), hi, float(optimized.x)), key=distance_squared)
        lateral, slope, _ = self.plan.evaluate(nearest)
        distance = math.hypot(road_s - nearest, l - lateral)
        signed_lateral = (l - lateral - (road_s - nearest) * slope) / math.hypot(1.0, slope)
        arc_s = float(np.interp(nearest, self._road_s, self._arc_s))
        result = ProjectionResult(True, arc_s, None, float(signed_lateral), distance, None)
        self._projection_cache = (point, result)
        return result


def build_zhang_reference(env, route: ReferencePath) -> ZhangReferencePath:
    """Use the simulator's installed actors and same-direction lane extents."""
    if not route.diagnostics.route_end or any(lane.lane_type != "StraightLane" for lane in route.metadata):
        raise ValueError("Zhang avoidance requires a complete straight navigation route")
    host = env.unwrapped
    ego = host.agent
    start_lane = route.lanes[0]
    heading = float(start_lane.heading_theta_at(0.0))
    forward = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-forward[1], forward[0]])
    # This origin gives road s=0 at the spawn projection and l=0 at the
    # start-lane center. It does not depend on MetaDrive's lateral sign.
    lane_start = np.asarray(start_lane.position(0.0, 0.0), dtype=float)
    origin = lane_start + float((np.asarray(ego.position) - lane_start) @ forward) * forward
    start_l = float((np.asarray(ego.position) - origin) @ left)
    end_s = float((np.asarray(route.position_at(route.total_length)) - origin) @ forward)
    graph = host.current_map.road_network.graph
    start_lane_bounds = []
    road_bounds = []
    for lane in route.lanes:
        if not math.isclose(angle_difference(lane.heading_theta_at(0.0), heading), 0.0, abs_tol=1e-3):
            raise ValueError("Zhang avoidance requires collinear navigation lanes")
        spans = []
        for same_direction_lane in graph[lane.index[0]][lane.index[1]]:
            center = float((np.asarray(same_direction_lane.position(0.0, 0.0)) - origin) @ left)
            half_width = float(same_direction_lane.width_at(0.0)) / 2
            span = (center - half_width, center + half_width)
            spans.append(span)
            if same_direction_lane is lane:
                start_lane_bounds.append(span)
        spans.sort()
        if not spans or any(next_span[0] - previous[1] > 1e-3 for previous, next_span in zip(spans, spans[1:])):
            raise ValueError("Zhang avoidance requires contiguous same-direction lanes")
        road_bounds.append((spans[0][0], max(span[1] for span in spans)))
    if (len(start_lane_bounds) != len(route.lanes)
            or not np.allclose(start_lane_bounds, start_lane_bounds[0], atol=1e-3, rtol=0.0)
            or not np.allclose(road_bounds, road_bounds[0], atol=1e-3, rtol=0.0)):
        raise ValueError("Zhang avoidance requires consistent road bounds along the straight route")

    obstacles = []
    vehicle_manager = getattr(host.engine, "lead_vehicle_manager", None)
    pedestrian_manager = getattr(host.engine, "static_pedestrian_manager", None)
    for participant in getattr(vehicle_manager, "vehicles", ()):
        delta = np.asarray(participant.bounding_box) - origin
        longitudinal, lateral = delta @ forward, delta @ left
        obstacles.append(StaticObstacle(
            float(longitudinal.min()), float(longitudinal.max()), float(lateral.min()), float(lateral.max()),
            clearance_m=_VEHICLE_CLEARANCE_M,
        ))
    for participant in getattr(pedestrian_manager, "pedestrians", ()):
        delta = np.asarray(participant.position) - origin
        s_center, l_center = float(delta @ forward), float(delta @ left)
        radius = float(participant.RADIUS)
        obstacles.append(StaticObstacle(
            s_center - radius, s_center + radius, l_center - radius, l_center + radius,
            clearance_m=_PEDESTRIAN_CLEARANCE_M,
        ))
    if not obstacles:
        raise ValueError("Zhang avoidance requires the stationary participants to be placed before planning")

    max_curvature = math.tan(math.radians(ego.max_steering)) / (ego.FRONT_WHEELBASE + ego.REAR_WHEELBASE)
    options = dict(
        start_s_m=0.0, end_s_m=end_s, start_l_m=start_l,
        start_slope=math.tan(angle_difference(ego.heading_theta, heading)),
        ego_length_m=float(ego.LENGTH), ego_width_m=float(ego.WIDTH), obstacles=obstacles,
        interval_m=_PLAN_INTERVAL_M, curvature_limit_inv_m=min(_CURVATURE_LIMIT_INV_M, max_curvature),
    )
    try:
        plan = plan_static_path(road_bounds_m=start_lane_bounds[0], **options)
    except StaticPathInfeasible:
        plan = plan_static_path(road_bounds_m=road_bounds[0], **options)
    return ZhangReferencePath(plan, origin, heading)
