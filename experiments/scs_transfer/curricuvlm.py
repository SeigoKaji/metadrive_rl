"""CurricuVLM adapted to stationary, one-scene-at-a-time MetaDrive training.

Sheng et al., https://arxiv.org/html/2502.15119v1, sections 4.2 to 4.4.
The background trajectories here are constant. Instead of extrapolating moving
WOMD vehicles using DenseTNT, estimate the distribution of their static poses
from this run's recent placements. Evaluation does not call this module.
"""

from __future__ import annotations

import base64
from collections import deque
from collections.abc import Sequence
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .curricuvlm_server import AREAS, query, write_json


ROLLOUTS = 5
EVENTS = 20
CANDIDATES = 32
DECAY = 0.99
KAPPA = 2.0
P_MAX = 0.9
BANDWIDTH = np.array([5.0, 0.4])
POSE_FIELDS = ("x", "y", "heading", "length", "width")


def event_png(rows: list[dict], *, pedestrian: bool) -> bytes:
    """Three overhead views of the actual training poses, ordered top to bottom."""
    image = Image.new("RGB", (448, 420), "#788974")
    for panel, age in enumerate((20, 10, 0)):
        row = rows[max(0, len(rows) - 1 - age)]
        ego = row["ego"]
        frame = Image.new("RGB", (448, 140), "#788974")
        draw = ImageDraw.Draw(frame)
        origin_y = 52.5
        draw.rectangle((0, 35, 447, 105), fill="#424954")
        for y in (35, 105):
            draw.line((0, y, 447, y), fill="white", width=2)
        for x in range(0, 448, 28):
            draw.line((x, 70, x + 15, 70), fill="white", width=2)
        for index, actor in enumerate([*row["participants"], ego]):
            is_ego = index == len(row["participants"])
            x = 88 + (actor["x"] - ego["x"]) * 10
            y = origin_y - actor["y"] * 10
            if not is_ego and pedestrian:
                r = actor["width"] * 5
                draw.ellipse((x-r, y-r, x+r, y+r), fill="#1593ff", outline="white")
                continue
            length, width = actor["length"] * 5, actor["width"] * 5
            c, s = math.cos(actor["heading"]), math.sin(actor["heading"])

            def point(u, v):
                return (x + u*c - v*s, y - u*s - v*c)

            corners = [point(a*length, b*width) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            draw.polygon(corners, fill="#f03129" if is_ego else "#1593ff", outline="white")
            if is_ego:
                draw.polygon([point(0, -6), point(0, 6), point(14, 0)], fill="white")
        draw.line((0, 0, 447, 0), fill="black", width=3)
        image.paste(frame, (0, 140 * panel))
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _rollout(rows: list[dict]) -> np.ndarray:
    return np.asarray([[row["ego"][key] for key in POSE_FIELDS]
                       + [row["action_log_prob"]] for row in rows], dtype=float)


def _weights(rollouts: Sequence[np.ndarray]) -> np.ndarray:
    """Normalize the cumulative action likelihoods across live rollouts at each time."""
    logs = np.full((len(rollouts), max(map(len, rollouts))), -np.inf)
    for i, trajectory in enumerate(rollouts):
        logs[i, :len(trajectory)] = np.cumsum(trajectory[:, 5])
    weights = np.exp(logs - logs.max(axis=0))
    return weights / weights.sum(axis=0)


def _score(candidates: np.ndarray, prior: np.ndarray, history: Sequence[np.ndarray],
           sizes: np.ndarray, area: str, pedestrian: bool) -> tuple[np.ndarray, str]:
    """Evaluate first overlaps in the ego frame. Fall back to the nearest aligned approach."""
    direction = AREAS.index(area) * math.pi / 4
    scores = np.zeros(len(candidates))
    closest = np.zeros(len(candidates))
    for track, weight in zip(history, _weights(history)):
        x, y, heading, length, width, _ = track.T[:, None, :]
        c, s = np.cos(heading), np.sin(heading)
        a, b = length / 2, width / 2
        temporal = weight[:len(track)] * DECAY ** np.arange(len(track))
        for poses, (front, side) in zip(candidates.transpose(1, 0, 2), sizes / 2):
            dx, dy = poses[:, 0, None] - x, poses[:, 1, None] - y
            u, v = dx*c + dy*s, dy*c - dx*s
            if pedestrian:
                # Distance between a disk and the oriented chassis rectangle.
                gap = np.hypot(np.maximum(abs(u) - a, 0), np.maximum(abs(v) - b, 0)) - side
            else:
                # Separating axes of the stationary car (parallel to the road) and the ego car.
                gap = np.maximum.reduce((
                    abs(u) - a - abs(c)*front - abs(s)*side,
                    abs(v) - b - abs(s)*front - abs(c)*side,
                    abs(dx) - front - abs(c)*a - abs(s)*b,
                    abs(dy) - side - abs(s)*a - abs(c)*b,
                ))
            angle = np.arctan2(v, u)
            alignment = np.cos(angle - direction)
            overlaps = gap <= 0
            first = overlaps.argmax(axis=1)
            matched = overlaps.any(axis=1) & (alignment[np.arange(len(poses)), first] >= math.cos(math.pi/8))
            scores += temporal[first] * matched
            # Preserve VLM direction in the no-hit branch, even for early road departures.
            proximity = np.exp(-np.maximum(0, gap) / 3 + 2 * (alignment - 1))
            closest += (proximity * temporal).max(axis=1)
    if scores.any():
        return scores * prior, "aligned_overlap"
    return closest * prior, "aligned_approach"


class Curriculum:
    def __init__(self, *, scene: str, seed: int, assets: Path, output_dir: Path, steps: int,
                 learning_starts: int = 0):
        # The isolated VLM process can render probe images without loading the simulator.
        from .static_td3 import FIXED

        self.scene = scene
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.steps = steps
        self.learning_starts = learning_starts
        self.excluded_warmup_episodes = 0
        self.regular = np.array(FIXED[scene])
        self.queue = assets / "vlm_queue"
        self.server = json.loads((self.queue / "ready.json").read_text(encoding="utf-8"))
        self.output = output_dir
        (output_dir / "rollouts").mkdir(parents=True)
        self.rollouts = deque(maxlen=ROLLOUTS)
        self.placements = deque(maxlen=EVENTS)
        self.events = deque(maxlen=EVENTS)
        self.first_review = learning_starts + 5000
        self.interval = max(1, min(steps // 3, max(5000, steps // 16)))
        self.last_analysis = 0
        self.analyses = 0
        self.generated = 0
        self.area = None
        self.generated_by_area = {area: 0 for area in AREAS}

    def description(self) -> dict:
        return {
            "method": "CurricuVLM static adaptation", "paper": "https://arxiv.org/html/2502.15119v1",
            "reference": "https://github.com/zihaosheng/CurricuVLM", "scene": self.scene, "seed": self.seed,
            "steps": self.steps, "learning_starts": self.learning_starts,
            "regular_positions": self.regular.tolist(), "candidates": CANDIDATES,
            "rollouts": ROLLOUTS, "decay_per_control_step": DECAY, "kappa": KAPPA, "p_max": P_MAX,
            "server": self.server, "event_batch_limit": EVENTS, "analysis_interval_steps": self.interval,
            "first_review_at_full_batch_or_step": self.first_review, "minimum_events": 2,
            "rollout_columns": {"ego": [*POSE_FIELDS, "action_log_prob"], "participants": POSE_FIELDS},
            "prior_bandwidth_m": BANDWIDTH.tolist(), "prior_history": EVENTS,
            "adaptations": [
                "Local Qwen2-VL-2B instead of GPT-4o for visual reports, joint review and sector choice.",
                "Exclude episodes starting before learning_starts from both analysis and scoring, "
                "including episodes spanning the end of random exploration. The first review waits for "
                "20 failures or at least two failures and 5,000 steps after learning_starts.",
                "Three poses per incident from training telemetry. Include departures and timeouts. "
                "Use up to 20 recent failures per review, throttled to limit GPU work.",
                "Single static scene. Empirical Gaussian kernel prior for stationary poses replaces "
                "WOMD and DenseTNT. Keep participant count, order, type and lane neighbourhood.",
                "Normalize cumulative TD3 exploration likelihoods across live rollouts at each time. "
                "Use the first oriented overlap. Without a sector match, score direction and proximity.",
                "Mix generated placements only after the first VLM review. Fixed evaluation is separate.",
            ],
        }

    def _proposals(self) -> tuple[np.ndarray, np.ndarray]:
        # Anchor half the probability mass at the original scene to prevent feedback drift.
        past = np.stack(self.placements)
        centers = np.concatenate((past, np.broadcast_to(self.regular, past.shape)))
        index = self.rng.integers(len(centers), size=CANDIDATES)
        poses = self.rng.normal(centers[index], BANDWIDTH)
        # A weak directional offset also distinguishes sectors when no collision is yet reachable.
        angle = AREAS.index(self.area) * math.pi / 4
        poses += BANDWIDTH * 0.5 * np.array([math.cos(angle), math.sin(angle)])
        poses = np.clip(poses, self.regular - [14.0, 0.7], self.regular + [14.0, 0.7])
        poses[:, :, 1] = np.clip(poses[:, :, 1], -4.2, 1.4 if self.scene == "02" else 0.7)
        distances = (poses[:, None] - centers[None]) / BANDWIDTH
        prior = np.exp(-0.5 * np.square(distances).sum(axis=(2, 3))).mean(axis=1)
        return poses, prior / prior.sum()

    def generate(self, *, episode: int, step: int) -> dict:
        probability = min(P_MAX, P_MAX * KAPPA * step / self.steps) if self.area else 0.0
        draw = self.rng.random()
        metadata = {"analysis": self.analyses, "critical_area": self.area,
                    "trigger_probability": probability, "draw": draw}
        if draw >= probability:
            return {**metadata, "positions": self.regular.tolist(), "generated": False}
        poses, prior = self._proposals()
        source, history = zip(*self.rollouts)
        score, reason = _score(poses, prior, history, self.sizes, self.area, self.scene == "02")
        best = int(score.argmax())
        self.generated += 1
        self.generated_by_area[self.area] += 1
        return {
            **metadata, "positions": poses[best].tolist(), "generated": True, "selection": reason,
            "chosen_index": best, "candidate_positions": poses.tolist(), "prior": prior.tolist(),
            "scores": score.tolist(), "source_rollouts": list(source),
        }

    def observe(self, *, episode: int, step: int, trace: list[dict], terminated: bool, truncated: bool) -> None:
        if not (terminated or truncated):
            return
        # trace[0] is the reset pose. SB3 samples the first policy action when
        # the count *before* that action equals learning_starts.
        start_step = step - (len(trace) - 1)
        if start_step < self.learning_starts:
            self.excluded_warmup_episodes += 1
            return
        initial = np.array([[actor[key] for key in POSE_FIELDS] for actor in trace[0]["participants"]])
        self.sizes = initial[:, 3:5]
        self.placements.append(initial[:, :2])
        track = _rollout(trace)
        self.rollouts.append((episode, track))
        # Preserve the numerical inputs so selected scores can be replayed after training.
        np.savez_compressed(self.output / "rollouts" / f"{episode:06d}.npz", ego=track, participants=initial)
        index = next((i for i, row in enumerate(trace) if row["crash"] or row["out_of_road"]), None)
        if index is not None or not trace[-1]["arrive_dest"]:
            if index is None:
                index = len(trace) - 1
                kind = "goal not reached"
            else:
                kind = "contact" if trace[index]["crash"] else "road departure"
            self.events.append((episode, kind, trace[max(0, index - 20):index + 1]))
        if step >= self.steps or len(self.events) < 2:
            return
        if self.analyses:
            if step - self.last_analysis < self.interval:
                return
        elif len(self.events) < EVENTS and step < self.first_review:
            return
        self._analyse(step)

    def _analyse(self, step: int) -> None:
        folder = self.output / f"analysis-{self.analyses + 1:04d}"
        folder.mkdir()
        events = []
        audit = []
        for episode, kind, rows in self.events:
            png = event_png(rows, pedestrian=self.scene == "02")
            path = folder / f"episode-{episode:06d}.png"
            path.write_bytes(png)
            audit.append({"episode": episode, "kind": kind, "image": path.name, "sha256": sha256(png).hexdigest()})
            events.append({"kind": kind, "png": base64.b64encode(png).decode("ascii")})
        result = query(self.queue, self.server["server_id"], events)
        write_json(folder / "analysis.json", {"step": step, "events": audit, **result})
        self.analyses += 1
        self.last_analysis = step
        self.area = result["critical_area"]
        self.events.clear()

    def close(self) -> None:
        write_json(self.output / "summary.json", {
            "analyses": self.analyses, "last_analysis_step": self.last_analysis,
            "excluded_warmup_episodes": self.excluded_warmup_episodes,
            "generated": self.generated, "generated_by_area": self.generated_by_area,
            "unreviewed_recent_failures": len(self.events),
        })


def build_generator(*, scene: str, seed: int, assets: Path, output_dir: Path, steps: int,
                    learning_starts: int = 0) -> Curriculum:
    return Curriculum(scene=scene, seed=seed, assets=assets, output_dir=output_dir, steps=steps,
                      learning_starts=learning_starts)
