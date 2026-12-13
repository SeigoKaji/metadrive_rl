"""Record Policy A episodes with the established MetaDrive overview and telemetry."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from hashlib import file_digest
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from evaluation_visualization import (
    ACTION_HISTORY_SECONDS,
    ActionSwitchTracker,
    _font,
    decode_continuous_action,
    decode_discrete_action,
    derive_timing,
    make_step_telemetry,
    read_runtime_road_metrics,
)
from .evaluate import EpisodeFrames, _reset_panel


_HEADER_HEIGHT = 38
_START_COLOR = (117, 60, 163)
_GOAL_COLOR = (13, 122, 67)
_PARTICIPANT_COLOR = (152, 64, 25)
_TERMINAL_CAPTIONS = {
    "success": "GOAL",
    "wrong_lane_arrival": "GOAL | ADJACENT LANE",
    "crash_vehicle": "VEHICLE CONTACT",
    "crash_human": "PEDESTRIAN CONTACT",
    "max_step_truncation": "TIME LIMIT",
    "time_limit_truncation": "TIME LIMIT",
    "evaluation_step_limit": "EVALUATION LIMIT",
}


class _PolicyAFrames(EpisodeFrames):
    def __init__(self, host, route, directory, initial, *, avoidance_path=None):
        super().__init__(host, route, directory)
        if avoidance_path is not None:
            distances = np.linspace(0, avoidance_path.total_length, math.ceil(avoidance_path.total_length) + 1)
            self.route_xy = np.asarray([avoidance_path.position_at(s) for s in distances])
        x_min, x_max, y_min, y_max = host.current_map.road_network.get_bounding_box()
        span = max(x_max - x_min, y_max - y_min, 1.0) + 25
        self.view["scaling"] = min(self.view["screen_size"]) / span
        self.start_xy = (initial["x_m"], initial["y_m"])
        navigation = host.agent.navigation
        goal_lanes = navigation.final_road.get_lanes(navigation.map.road_network)
        left, right = goal_lanes[0], goal_lanes[-1]
        self.goal_edge = (
            left.position(left.length, -left.width_at(left.length) / 2),
            right.position(right.length, right.width_at(right.length) / 2),
        )
        self.goal_heading = left.heading_theta_at(left.length)
        vehicle_manager = getattr(host.engine, "lead_vehicle_manager", None)
        pedestrian_manager = getattr(host.engine, "static_pedestrian_manager", None)
        self.marked_actors = []
        if vehicle_manager is not None:
            self.marked_actors.extend((actor, f"VEHICLE {index}") for index, actor in enumerate(vehicle_manager.vehicles, 1))
        if pedestrian_manager is not None:
            self.marked_actors.extend((actor, "PEDESTRIAN") for actor in pedestrian_manager.pedestrians)

        self.seed = int(host.current_seed)
        self.timing = derive_timing(host.config)
        self.horizon = host.config["horizon"]
        history_length = math.ceil(ACTION_HISTORY_SECONDS / self.timing.action_duration_seconds)
        self.history = deque(maxlen=history_length)
        self.discrete = bool(host.config["discrete_action"])
        self.tracker = ActionSwitchTracker(history_length=history_length) if self.discrete else None
        self.total_reward = 0.0
        self.terminal_reason = None
        scene = host.participant_scene or f"{host.config['map']}-{self.seed}"
        if host.config["map"] == "X" and route.turn_index is not None:
            lane = route.path.lanes[route.turn_index]
            scene = "X-L" if lane.direction * lane.angle > 0 else "X-R"
        label = "POLICY B / ZHANG" if avoidance_path is not None else getattr(host, "evaluation_label", "POLICY A")
        self.title = f"{scene}  |  {label}"
        if host.speed_reward_mode == "roach_asymmetric":
            self.title += f"  |  OVERSPEED COEFF. {host.speed_reward_lambda_over}"
        self.capture(_reset_panel(initial, self.timing, self.horizon), ())

    def capture_step(self, row, action, info, *, terminal_reason):
        decode = decode_discrete_action if self.discrete else decode_continuous_action
        decoded = decode(action, self.host.config)
        switches = rate = 0
        if self.tracker is not None:
            switches, rate = self.tracker.observe(decoded.action_id, sim_time_seconds=row["time_s"])
        self.total_reward += row["reward"]
        telemetry = make_step_telemetry(
            episode=1, scenario_seed=self.seed, step=row["step"], horizon=self.horizon, timing=self.timing,
            decoded_action=decoded, info=info, reward=row["reward"], cumulative_reward=self.total_reward,
            terminated=row["terminated"], truncated=row["truncated"], road=read_runtime_road_metrics(self.host.agent),
            action_switch_count=switches, action_switches_per_second=rate,
        )
        self.terminal_reason = terminal_reason
        if terminal_reason == "crash_human":
            telemetry["status"] = "CRASH_HUMAN"
        elif terminal_reason == "evaluation_step_limit":
            telemetry["status"] = "EVAL_LIMIT"
        preview = info.get("lookahead_learning", {}).get("pre_step", {}).get("preview")
        self.history.append(decoded)
        self.capture(telemetry, self.history, preview["q_xy"] if preview and preview["preview_valid"] else None)

    def decorate_map(self, frame):
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        renderer = self.host.top_down_renderer
        canvas = renderer._frame_canvas
        center_x, center_y = canvas.pos2pix(*renderer.position)
        # Use the same integer viewport as the native map and route overlay.
        left, top = int(center_x - image.width / 2), int(center_y - image.height / 2)

        def pixel(point):
            x, y = canvas.pos2pix(*point)
            return x - left, y - top

        def label(point, dy, text, color):
            x, y = point
            font = _font(13, bold=True)
            width = int(draw.textlength(text, font=font))
            label_x = max(4, min(image.width - width - 10, x - width // 2))
            label_y = min(image.height - 23, max(4, y + dy))
            draw.rounded_rectangle((label_x - 4, label_y - 2, label_x + width + 4, label_y + 16),
                                   radius=4, fill=(255, 255, 255), outline=color)
            draw.text((label_x, label_y), text, fill=color, font=font)

        x, y = pixel(self.start_xy)
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=(255, 255, 255), width=3)
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=_START_COLOR, width=2)
        label((x, y), -30, "START", _START_COLOR)
        first, last = (pixel(point) for point in self.goal_edge)
        draw.line((first, last), fill=(255, 255, 255), width=7)
        draw.line((first, last), fill=_GOAL_COLOR, width=4)
        midpoint = tuple(round((a + b) / 2) for a, b in zip(first, last))
        goal_label = (
            midpoint[0] + round(23 * math.cos(self.goal_heading)),
            midpoint[1] - round(23 * math.sin(self.goal_heading)),
        )
        # Leave the actual goal line visible when the label would be clipped at the edge.
        if 30 < goal_label[0] < image.width - 30:
            label(goal_label, -8, "GOAL", _GOAL_COLOR)
        else:
            label(midpoint, -30, "GOAL", _GOAL_COLOR)

        # Highlight the native actor glyph without obscuring the actual footprint.
        for actor, text in self.marked_actors:
            x, y = pixel(actor.position)
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=_PARTICIPANT_COLOR, width=2)
            label((x, y), 17, text, _PARTICIPANT_COLOR)
        return np.asarray(image)

    def decorate_panel(self, image, telemetry):
        output = Image.new("RGB", (image.width, image.height + _HEADER_HEIGHT), (20, 24, 31))
        output.paste(image, (0, _HEADER_HEIGHT))
        draw = ImageDraw.Draw(output)
        draw.line((0, _HEADER_HEIGHT - 1, image.width, _HEADER_HEIGHT - 1), fill=(59, 72, 86))
        draw.text((14, 10), self.title, font=_font(15, bold=True), fill=(232, 236, 242))
        if self.terminal_reason is not None:
            caption = _TERMINAL_CAPTIONS.get(self.terminal_reason, self.terminal_reason.replace("_", " ").upper())
            draw.text((445, 11), caption, font=_font(14, bold=True), fill=(255, 195, 101))
        draw.text((654, 11), f"1x SIM TIME  |  {self.timing.control_hz:g} FPS",
                  font=_font(13), fill=(107, 213, 225))
        return output

    def publish(self, path: Path, dt: float) -> dict:
        if dt != self.timing.action_duration_seconds:
            raise RuntimeError("GIF playback interval differs from the recorded control interval")
        staged = self.directory / "episode.gif"
        metadata = self.save(staged, dt)
        with Image.open(staged) as image:
            metadata["width_px"], metadata["height_px"] = image.size
        with staged.open("rb") as file:
            metadata["sha256"] = file_digest(file, "sha256").hexdigest()
        staged.replace(path)
        return {"gif": path.name, "gif_metadata": metadata}


@contextmanager
def record_policy_a(host, route, initial, gif_path: Path, *, avoidance_path=None):
    """Stage any intermediate frames beside the final GIF for atomic publication."""
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".policy-a-gif-", dir=gif_path.parent) as directory:
        yield _PolicyAFrames(host, route, Path(directory), initial, avoidance_path=avoidance_path)
