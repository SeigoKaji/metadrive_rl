"""Export the actual PG road graph and measure travel along the reset lane."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from functools import cached_property
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from lookahead_learning.adapter import build_fixed_navigation_route
from lookahead_learning.geometry import ReferencePath


MAPS = (
    ("SCS", 1, "seen"), ("SCS", 5, "seen"), ("SCS", 10, "seen"),
    ("SCS", 2, "held_out"), ("SCS", 9, "held_out"),
    ("SXS", 0, "sxs"), ("SXS", 1, "sxs"),
)
STRAIGHT_MAPS = ("S", "SSS")
_BOUNDARY_EPS_M = 1.0e-6


@dataclass(frozen=True, slots=True)
class RouteMeasurement:
    route_s_m: float
    lateral_offset_m: float
    in_target_lane: bool
    turn_phase: str
    turn_footprint: bool
    segment_index: int
    intersection_footprint: bool
    on_route_road: bool


@dataclass(frozen=True, slots=True)
class RouteProjection:
    route_s_m: float
    lateral_offset_m: float
    lane_width_m: float
    segment_index: int


@dataclass(frozen=True, slots=True)
class _LaneSpan:
    lane: Any
    length: float
    width: float
    start: tuple[float, float]
    end: tuple[float, float]

    @classmethod
    def from_lane(cls, lane: Any) -> _LaneSpan:
        length = float(lane.length)
        return cls(lane, length, float(lane.width_at(length / 2)), _xy(lane.start), _xy(lane.end))

    def contains(self, point: Sequence[float]) -> bool:
        s, lateral = self.lane.local_coordinates(point)
        return -_BOUNDARY_EPS_M <= s <= self.length + _BOUNDARY_EPS_M and (
            abs(lateral) <= self.width / 2 + _BOUNDARY_EPS_M
        )

    def project(self, point: Sequence[float]) -> tuple[float, float, float]:
        """Finite lane projection as local distance, signed offset, and distance²."""
        s, lateral = self.lane.local_coordinates(point)
        if 0.0 <= s <= self.length:
            return float(s), float(lateral), float(lateral * lateral)
        x, y = point
        start_d2 = (x - self.start[0]) ** 2 + (y - self.start[1]) ** 2
        end_d2 = (x - self.end[0]) ** 2 + (y - self.end[1]) ** 2
        local_s, d2 = (0.0, start_d2) if start_d2 <= end_d2 else (self.length, end_d2)
        return local_s, math.copysign(math.sqrt(d2), lateral), d2


def _xy(point: Sequence[float]) -> tuple[float, float]:
    return float(point[0]), float(point[1])


def _sample_lane(lane: Any, lateral_m: float = 0.0) -> np.ndarray:
    positions = np.linspace(0.0, lane.length, max(2, math.ceil(lane.length / 2) + 1))
    return np.asarray([_xy(lane.position(s, lateral_m)) for s in positions])


@dataclass(frozen=True)
class RouteGeometry:
    path: ReferencePath
    lane_index: tuple[str, str, int]
    spawn_position: tuple[float, float]
    spawn_heading_rad: float
    spawn_s_m: float
    turn_index: int | None
    turn_start_m: float | None
    turn_end_m: float | None
    tolerance_ratio: float
    _segments: tuple[_LaneSpan, ...]
    _road_lanes: tuple[tuple[_LaneSpan, ...], ...]
    _intersection_lanes: tuple[_LaneSpan, ...]
    _intersection_bounds: tuple[float, float, float, float] | None

    @classmethod
    def from_env(cls, env: Any, *, reference_path: ReferencePath | None = None) -> RouteGeometry:
        from metadrive.type import MetaDriveType

        raw = env.unwrapped if hasattr(env, "unwrapped") else env
        agent = raw.agent
        path = reference_path if reference_path is not None else build_fixed_navigation_route(raw).path
        if not path.diagnostics.route_end:
            raise ValueError(f"Incomplete reset lane route: {path.diagnostics.as_dict()}")
        if tuple(path.lanes[0].index) != tuple(agent.lane_index):
            raise ValueError("The supplied reference path does not start at the reset lane")
        turn_indices = [index for index, md in enumerate(path.metadata) if md.lane_type == "CircularLane"]
        map_name = raw.config["map"]
        expected_turn_count = 0 if map_name in STRAIGHT_MAPS else 1
        if len(turn_indices) != expected_turn_count:
            raise ValueError(f"Expected {expected_turn_count} target curves in {map_name}, found {len(turn_indices)}")
        turn_index = turn_indices[0] if turn_indices else None
        graph = agent.navigation.map.road_network.graph
        segments = tuple(_LaneSpan.from_lane(lane) for lane in path.lanes)
        roads = tuple(
            tuple(_LaneSpan.from_lane(lane) for lane in graph[segment.lane.index[0]][segment.lane.index[1]])
            for segment in segments
        )
        intersections = tuple(
            _LaneSpan.from_lane(lane)
            for successors in graph.values()
            for lanes in successors.values()
            for lane in lanes
            if lane.metadrive_type == MetaDriveType.LANE_SURFACE_UNSTRUCTURE
        )
        if intersections:
            # Conservative union bounds avoid testing nearby connector geometry
            # for positions far from the intersection.
            boxes = [_connector_bounds(span) for span in intersections]
            bounds = (
                min(box[0] for box in boxes), max(box[1] for box in boxes),
                min(box[2] for box in boxes), max(box[3] for box in boxes),
            )
        else:
            bounds = None
        spawn = _xy(agent.position)
        spawn_s, _ = segments[0].lane.local_coordinates(spawn)
        return cls(
            path, tuple(agent.lane_index), spawn, float(agent.heading_theta), float(spawn_s),
            turn_index, path.lane_starts[turn_index] if turn_index is not None else None,
            path.lane_ends[turn_index] if turn_index is not None else None,
            float(raw.config.get("start_lane_tolerance_ratio", 0.05)), segments, roads,
            intersections, bounds,
        )

    @property
    def total_length_m(self) -> float:
        return self.path.total_length

    @cached_property
    def centerline(self) -> np.ndarray:
        return np.concatenate([_sample_lane(segment.lane) for segment in self._segments])

    @cached_property
    def turn_centerline(self) -> np.ndarray:
        if self.turn_index is None:
            return np.empty((0, 2))
        return _sample_lane(self._segments[self.turn_index].lane)

    def project(self, position: Sequence[float]) -> RouteProjection:
        """Project the vehicle centre onto the finite reset-lane route."""
        point = _xy(position)
        if not all(math.isfinite(value) for value in point):
            raise ValueError(f"Non-finite ego position: {point}")
        candidates = (segment.project(point) for segment in self._segments)
        index, (local_s, offset, _) = min(enumerate(candidates), key=lambda item: item[1][2])
        segment = self._segments[index]
        return RouteProjection(self.path.lane_starts[index] + local_s, offset, segment.width, index)

    def measure(self, position: Sequence[float], *, projection: RouteProjection | None = None) -> RouteMeasurement:
        """Compare ego centre to the fixed lane geometry across road boundaries.

        Distances and target lane membership refer to the nearest finite part of
        the reset-lane route. The curve footprint includes every same-direction
        lane on the target curved edge. The X footprint also includes other
        generated intersection connector surfaces, allowing stops on wrong
        paths to be counted when the ego is inside the intersection.
        """
        point = _xy(position)
        if projection is None:
            projection = self.project(point)
        index = projection.segment_index
        route_s = projection.route_s_m
        offset = projection.lateral_offset_m
        segment = self._segments[index]
        in_target = (
            abs(offset) <= segment.width / 2 * (1.0 + self.tolerance_ratio)
            and (0.0 < route_s < self.total_length_m or segment.contains(point))
        )
        belongs_to_road = any(lane.contains(point) for lane in self._road_lanes[index])
        turn_footprint = False
        phase = "straight"
        if self.turn_index is not None:
            assert self.turn_start_m is not None and self.turn_end_m is not None
            turn_footprint = any(lane.contains(point) for lane in self._road_lanes[self.turn_index])
            if turn_footprint or self.turn_start_m <= route_s < self.turn_end_m:
                phase = "in"
            elif route_s < self.turn_start_m:
                phase = "before"
            else:
                phase = "after"
        intersection_footprint = False
        if self._intersection_bounds is not None:
            x_lo, x_hi, y_lo, y_hi = self._intersection_bounds
            x, y = point
            if turn_footprint or (x_lo <= x <= x_hi and y_lo <= y <= y_hi):
                intersection_footprint = turn_footprint or any(lane.contains(point) for lane in self._intersection_lanes)
        return RouteMeasurement(
            float(route_s), float(offset), bool(in_target), phase, turn_footprint, index,
            intersection_footprint, belongs_to_road,
        )


def _connector_bounds(span: _LaneSpan) -> tuple[float, float, float, float]:
    half = span.width / 2
    radius = getattr(span.lane, "radius", 0.0)
    if radius:
        x, y = _xy(span.lane.center)
        limit = float(radius) + half
        return x - limit, x + limit, y - limit, y + limit
    x0, y0 = span.start
    x1, y1 = span.end
    return min(x0, x1) - half, max(x0, x1) + half, min(y0, y1) - half, max(y0, y1) + half


def _lane_record(lane: Any) -> dict[str, Any]:
    x, y = _xy(lane.position(0.0, 0.0))
    radius = getattr(lane, "radius", 0.0)
    return {
        "lane_index": list(lane.index), "type": type(lane).__name__,
        "metadrive_type": str(lane.metadrive_type), "length_m": float(lane.length),
        "width_m": float(lane.width_at(0.0)), "start_xy_m": [x, y],
        "end_xy_m": _xy(lane.position(lane.length, 0.0)),
        "centerline_xy_m": _sample_lane(lane).round(6).tolist(),
        "radius_m": float(radius) if radius else None,
        "turn_angle_deg": math.degrees(float(lane.direction * lane.angle)) if radius else 0.0,
    }


def _collect(map_name: str, seed: int, classification: str) -> tuple[dict[str, Any], list[np.ndarray]]:
    from .environment import make_env

    env = make_env(map_name, (seed,), 0)
    try:
        _, info = env.reset(seed=seed)
        raw = env.unwrapped
        route = env.geometry
        graph = raw.agent.navigation.map.road_network.graph
        all_lanes = [lane for successors in graph.values() for lanes in successors.values() for lane in lanes]
        road_edges = [
            np.concatenate((
                _sample_lane(lane, float(lane.width_at(0.0)) / 2),
                _sample_lane(lane, -float(lane.width_at(0.0)) / 2)[::-1],
            ))
            for lane in all_lanes
        ]
        target_lanes = [_lane_record(lane) for lane in route.path.lanes]
        curve = target_lanes[route.turn_index]
        turn_m = route.turn_end_m - route.turn_start_m
        results = {
            "map_name": map_name, "map_seed": seed, "classification": classification,
            "turn_direction": "left" if curve["turn_angle_deg"] > 0 else "right",
            "turn_angle_deg": curve["turn_angle_deg"], "turn_radius_m": curve["radius_m"],
            "lane_count": len(route._road_lanes[0]), "lane_width_m": target_lanes[0]["width_m"],
            "spawn_x_m": route.spawn_position[0], "spawn_y_m": route.spawn_position[1],
            "target_lane_index": list(route.lane_index),
            "distance_to_turn_m": route.turn_start_m - route.spawn_s_m, "turn_length_m": turn_m,
            "route_length_m": route.total_length_m, "route_from_spawn_m": route.total_length_m - route.spawn_s_m,
            "diagram": f"geometry/{map_name}_{seed}.png", "geometry": f"geometry/{map_name}_{seed}.json",
            "runtime_seed": int(info.get("env_seed", raw.current_seed)),
            "spawn_s_m": route.spawn_s_m, "spawn_heading_rad": route.spawn_heading_rad,
            "turn_start_m": route.turn_start_m, "turn_end_m": route.turn_end_m,
            "target_lane_tolerance_ratio": route.tolerance_ratio,
            "checkpoints": list(raw.agent.navigation.checkpoints),
            "target_route_lanes": target_lanes, "road_lanes": [_lane_record(lane) for lane in all_lanes],
            "spawn_projection": asdict(route.measure(route.spawn_position)),
            "measurement_definitions": {
                "route_s_m": "Distance along the connected target-lane centerline from its first lane start",
                "lateral_offset_m": "Signed nearest finite centerline distance, positive on the right",
                "in_target_lane": "Ego center within half the target-lane width plus the configured tolerance ratio",
                "turn_footprint": "Ego center within the finite lane strips on the directed target curve edge",
                "intersection_footprint": "Ego center within the union of the generated X-block connector lane strips",
            },
        }
        if results["runtime_seed"] != seed:
            raise RuntimeError(f"Geometry reset returned seed {results['runtime_seed']} for {map_name}/{seed}")
        return results, road_edges
    finally:
        env.close()


def _figure(result: dict[str, Any], road_edges: list[np.ndarray], size_m: np.ndarray, path: Path) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.collections import PolyCollection

    fig, ax = plt.subplots(figsize=(9.5, 6.4), layout="constrained")
    ax.add_collection(PolyCollection(road_edges, facecolor="#e1e7ee", edgecolor="#b7c4d0", linewidth=0.35))
    turn_handle = None
    for lane in result["target_route_lanes"]:
        x, y = np.asarray(lane["centerline_xy_m"]).T
        if lane["radius_m"]:
            turn_handle, = ax.plot(x, y, color="#c45327", linewidth=2.8, label="Turn / intersection route")
        else:
            route_handle, = ax.plot(x, y, color="#16758b", linewidth=2.1, label="Target lane centreline")
    sx, sy = result["spawn_x_m"], result["spawn_y_m"]
    spawn = ax.scatter(sx, sy, s=34, color="#161e32", zorder=5, label="Spawn")
    heading = result["spawn_heading_rad"]
    ax.arrow(sx, sy, 8 * math.cos(heading), 8 * math.sin(heading), width=0.55,
             head_width=3, length_includes_head=True, color="#161e32", zorder=4)
    end_x, end_y = result["target_route_lanes"][-1]["end_xy_m"]
    end = ax.scatter(end_x, end_y, s=40, marker="x", color="#161e32", zorder=5, label="Lane end")
    all_xy = np.concatenate(road_edges)
    centre = (all_xy.max(axis=0) + all_xy.min(axis=0)) / 2
    ax.set_xlim(centre[0] - size_m[0] / 2, centre[0] + size_m[0] / 2)
    ax.set_ylim(centre[1] - size_m[1] / 2, centre[1] + size_m[1] / 2)
    ax.set_aspect("equal")
    ax.set_xlabel("World x [m]")
    ax.set_ylabel("World y [m]")
    ax.set_title(
        f"{result['map_name']} · seed {result['map_seed']}  |  "
        f"{result['turn_direction']} {abs(result['turn_angle_deg']):.1f}°  ·  R = {result['turn_radius_m']:.1f} m"
    )
    ax.legend(handles=[route_handle, turn_handle, spawn, end], loc="best", framealpha=0.95)
    fig.savefig(path, dpi=128, facecolor="white")
    plt.close(fig)


def export_geometry(output_root: Path, map_name: str | None = None) -> None:
    directory = output_root / "geometry"
    directory.mkdir(parents=True, exist_ok=True)
    records = [_collect(*scenario) for scenario in MAPS if map_name is None or scenario[0] == map_name]
    size_m = np.max([np.ptp(np.concatenate(edges), axis=0) for _, edges in records], axis=0) + 20
    columns = (
        "map_name", "map_seed", "classification", "turn_direction", "turn_angle_deg", "turn_radius_m",
        "lane_count", "lane_width_m", "spawn_x_m", "spawn_y_m", "target_lane_index", "distance_to_turn_m",
        "turn_length_m", "route_length_m", "route_from_spawn_m", "diagram", "geometry",
    )
    for result, edges in records:
        (output_root / result["geometry"]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        _figure(result, edges, size_m, output_root / result["diagram"])
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            {**result, "target_lane_index": json.dumps(result["target_lane_index"])}
            for result, _ in records
        )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-root", type=Path, default=Path("outputs/scs_transfer"))
    cli.add_argument("--map", choices=("SCS", "SXS"), help="Export only this road family")
    args = cli.parse_args()
    export_geometry(args.output_root, args.map)


if __name__ == "__main__":
    main()
