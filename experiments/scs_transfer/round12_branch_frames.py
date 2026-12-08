"""Animate recorded ego poses on the actual X-course lane geometry."""

from __future__ import annotations

from contextlib import closing
from functools import lru_cache
from math import cos, sin
from pathlib import Path

from .geometry import _sample_lane
from .round11_followup1_replay import BRANCH_DISTANCE_M


@lru_cache(maxsize=16)
def course_geometry(profile: Path, checkpoint: Path, direction: str, map_seed: int, lane: int):
    from . import environment
    from .evaluate import Case

    previous_profile = environment.BASE_PROFILE
    environment.BASE_PROFILE = profile
    environment.base_selection.cache_clear()
    try:
        case = Case(direction, "X", map_seed, 0, "diagnostics", checkpoint, 0, 0, target_lane_number=lane)
        with closing(case.make_env()) as env:
            env.reset(seed=0)
            geometry = env.geometry
            if geometry.lane_index[-1] != lane:
                raise ValueError(f"{checkpoint}: measured reset lane differs")
            graph = env.unwrapped.current_map.road_network.graph
            roads = [
                (_sample_lane(road_lane), road_lane.width_at(road_lane.length / 2))
                for successors in graph.values() for lanes in successors.values() for road_lane in lanes
            ]
            route = [tuple(point) for point in geometry.centerline]
            markers = [
                geometry.path.position_at(max(0, geometry.turn_start_m - BRANCH_DISTANCE_M)),
                geometry.path.position_at(geometry.turn_start_m),
                geometry.path.position_at(geometry.turn_end_m),
            ]
            return roads, route, markers
    finally:
        environment.BASE_PROFILE = previous_profile
        environment.base_selection.cache_clear()


def render_trace(
    path: Path, rows: list[dict], geometry, *, dt: float, label: str, branch_step: int | None = None,
) -> dict:
    from PIL import Image, ImageDraw

    from input_attribution.visuals import _inspect_gif

    width, height = 540, 324
    roads, route, markers = geometry
    positions = [(row["x_m"], row["y_m"]) for row in rows]
    xs, ys = zip(*route, *positions)
    xmin, ymin = min(xs) - 8, min(ys) - 8
    span_x, span_y = max(xs) + 8 - xmin, max(ys) + 8 - ymin
    scale = min(width / span_x, (height - 64) / span_y)
    x_pad, y_pad = (width - span_x * scale) / 2, 39 + (height - 64 - span_y * scale) / 2

    def project(point) -> tuple[int, int]:
        x, y = point
        return round(x_pad + (x - xmin) * scale), round(y_pad + (span_y - (y - ymin)) * scale)

    canvas = Image.new("RGB", (width, height), "#142033")
    draw = ImageDraw.Draw(canvas)
    for road, lane_width in roads:
        draw.line([project(point) for point in road], fill="#475569", width=max(1, round(lane_width * scale)))
    draw.line([project(point) for point in route], fill="#5eead4", width=2)
    for point, name in zip(markers, ("-30 m", "Entry", "Exit"), strict=True):
        x, y = project(point)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#e2e8f0")
        draw.text((x + 5, y - 13), name, fill="#e2e8f0", stroke_width=1, stroke_fill="#142033")
    draw.rectangle((0, 0, width, 35), fill="#0f172a")
    draw.text((10, 4), label, fill="#ffffff")
    draw.text((10, 20), "Saved telemetry", fill="#94a3b8")
    screen_positions = [project(point) for point in positions]
    sample_steps = set(range(0, len(rows), 2)) | {len(rows) - 1}
    if branch_step is not None:
        sample_steps.add(branch_step)
    sample_steps = sorted(sample_steps)
    control_ms = round(dt * 1000)
    durations = [control_ms * (end - begin)
                 for begin, end in zip(sample_steps, [*sample_steps[1:], len(rows)], strict=True)]
    images = []
    for step in sample_steps:
        row = rows[step]
        image = canvas.copy()
        draw = ImageDraw.Draw(image)
        if step:
            draw.line(screen_positions[:step + 1], fill="#f7b24d", width=2)
        x, y = screen_positions[step]
        angle = row["heading_rad"]
        heading_x, heading_y = round(x + 11 * cos(angle)), round(y - 11 * sin(angle))
        draw.line((x, y, heading_x, heading_y), fill="#ffffff", width=2)
        marker = "#f7b24d" if row["in_target_lane"] else "#f87171"
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=marker, outline="#0f172a")
        draw.rectangle((0, height - 26, width, height), fill="#0f172a")
        distance = row["turn_start_s_m"] - row["route_s_m"]
        mode = "Target-speed pedal" if branch_step is not None and step > branch_step else "PPO pedal"
        draw.text((10, height - 20), f"{row['time_s']:5.1f} s   {row['speed_kmh']:5.1f} km/h   "
                  f"Entry {distance:+.1f} m   {mode}", fill="#ffffff")
        images.append(image)
    images[0].save(path, format="GIF", save_all=True, append_images=images[1:], duration=durations, loop=0)
    frame_count, encoded_durations = _inspect_gif(path)
    if frame_count != len(sample_steps) or encoded_durations != durations:
        raise ValueError(f"{path}: GIF frames or timing differ from the saved telemetry")
    return {
        "correspondence": "verified_saved_trace",
        "gif_frame_count": frame_count,
        "source_frame_count": len(rows),
        "total_duration_seconds": sum(durations) / 1000,
    }
