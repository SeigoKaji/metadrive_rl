"""Measure classical tracking of the static Zhang reference in MetaDrive."""

from __future__ import annotations

import argparse
from contextlib import closing, redirect_stdout
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from evaluation_results import _write_json
from lookahead_learning.adapter import MetaDrivePPProvider
from lookahead_learning.geometry import project_to_path

from .policy_a_evaluate import evaluate_policy_a


SCENES = ("01", "02", "07")
TARGET_SPEED_KMH = 25.0
LOOKAHEAD_M = 4.0
FULL_PEDAL_ERROR_KMH = 10.0
COLLISION_PENALTY = 20.0


class PursuitProbe:
    """Follow the reference using Pure Pursuit and proportional speed feedback."""

    def __init__(self, env, speed_cap_kmh: float, lookahead_m: float):
        self.env = env
        self.speed_cap_kmh = speed_cap_kmh
        self.lookahead_m = lookahead_m
        self.pursuit = MetaDrivePPProvider()
        self.reference_error = None
        self.maximum_tracking_error_m = 0.0

    def predict(self, observation, *, deterministic):
        raw = self.env.unwrapped
        vehicle = raw.agent
        path = self.env.avoidance_path
        position = tuple(vehicle.position)
        projection = project_to_path(path, position)
        space = self.env.action_space
        if not projection.valid:
            self.reference_error = projection.reason
        if self.reference_error is not None:
            return np.array([0.0, space.low[1]], dtype=space.dtype), None

        self.maximum_tracking_error_m = max(self.maximum_tracking_error_m, projection.distance_m)
        reference_s = min(projection.s_proj + self.lookahead_m, path.total_length)
        preview = SimpleNamespace(
            preview_valid=True, q_xy=path.position_at(reference_s),
            details={"p_xy": position, "psi_rad": vehicle.heading_theta},
        )
        steering = self.pursuit(raw, preview)
        if not steering["pp_valid"]:
            self.reference_error = steering["invalid_reason"]
            return np.array([0.0, space.low[1]], dtype=space.dtype), None

        speed_target_mps = raw.roach_speed_profile.target_at(projection.s_proj)[0]
        speed_target_kmh = min(3.6 * speed_target_mps, self.speed_cap_kmh)
        pedal = (speed_target_kmh - vehicle.speed_km_h) / FULL_PEDAL_ERROR_KMH
        action = np.array([steering["u_pp"], pedal], dtype=space.dtype)
        return np.clip(action, space.low, space.high), None


def _run(scenes: list[str], target_speed_kmh: float, lookahead_m: float) -> dict:
    from .run_policy_a import RECIPE_ZHANG, SPAWN_SPEED_KMH, _profile, environment_options, scene_spec
    from .zhang_planner import StaticPathInfeasible
    from .zhang_reference import zhang_planner_description

    with TemporaryDirectory(prefix="zhang-control-") as directory:
        profile = Path(directory).resolve() / "input_profile.toml"
        content = _profile(False, RECIPE_ZHANG)
        common = b"\n[environment.common]\n"
        if content.count(common) != 1:
            raise RuntimeError("Expected a common environment section in the trial D profile")
        penalties = (
            f"crash_vehicle_penalty = {COLLISION_PENALTY}\n"
            f"crash_human_penalty = {COLLISION_PENALTY}\n"
        ).encode("ascii")
        profile.write_bytes(content.replace(common, common + penalties, 1))
        os.environ["SCS_TRANSFER_PROFILE"] = str(profile)

        from .environment import BASE_PROFILE, make_env

        if BASE_PROFILE != profile:
            raise RuntimeError("Load the probe profile before importing the experiment environment")
        results = {}
        for scene_id in scenes:
            scene = scene_spec(scene_id)
            options = {**environment_options(RECIPE_ZHANG), "participant_scene": scene.participant_scene}
            with closing(make_env(scene.map_name, (scene.map_seed,), SPAWN_SPEED_KMH, **options)) as env:
                controller = PursuitProbe(env, target_speed_kmh, lookahead_m)
                try:
                    report = evaluate_policy_a(controller, env, seed=scene.map_seed)
                except StaticPathInfeasible as error:
                    results[scene_id] = {
                        "map_name": scene.map_name,
                        "map_seed": scene.map_seed,
                        "participant_scene": scene_id,
                        "termination_reason": "planning_failure",
                        "planning_error": str(error),
                        "avoidance_task_success": False,
                    }
                    continue
                report.pop("step_trace")
                results[scene_id] = {
                    **report,
                    "controller_reference_error": controller.reference_error,
                    "maximum_tracking_error_m": controller.maximum_tracking_error_m,
                }
    return {
        "recipe": RECIPE_ZHANG,
        "planner": zhang_planner_description(),
        "participant_collision_penalty": COLLISION_PENALTY,
        "controller": {
            "steering": "pure_pursuit",
            "speed": "proportional_feedback",
            "target_speed_cap_kmh": target_speed_kmh,
            "lookahead_m": lookahead_m,
            "full_pedal_error_kmh": FULL_PEDAL_ERROR_KMH,
        },
        "scenes": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", choices=SCENES, nargs="+", default=list(SCENES))
    parser.add_argument("--target-speed-kmh", type=float, default=TARGET_SPEED_KMH)
    parser.add_argument("--lookahead-m", type=float, default=LOOKAHEAD_M)
    parser.add_argument("--output-path", type=Path, help="Write JSON to this file instead of stdout")
    args = parser.parse_args()
    if not all(math.isfinite(value) and value > 0.0 for value in (args.target_speed_kmh, args.lookahead_m)):
        parser.error("target speed and lookahead must be positive and finite")
    with redirect_stdout(sys.stderr):
        report = _run(list(dict.fromkeys(args.scenes)), args.target_speed_kmh, args.lookahead_m)
    if args.output_path is None:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(args.output_path, report)


if __name__ == "__main__":
    main()
