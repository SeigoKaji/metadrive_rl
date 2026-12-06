"""Opt-in from-rest control probes on the two original round 8 X courses."""

from __future__ import annotations

import argparse
import fcntl
from importlib.metadata import version
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from evaluation_results import _json_value, _write_json
from lookahead_learning.adapter import MetaDrivePPProvider

from .from_rest_diagnostics import DEFAULT_SOURCE, INITIAL_SPEED_KMH, LAUNCH_SPEED_KMH, _checked_source, _episode_row
from .from_rest_extension import DIAGNOSTIC_DIR
from .round8_settings import MAP_SEEDS
from .telemetry import REWARD_TERMS, STOP_SECONDS, STOP_SPEED_KMH


DEFAULT_OUTPUT = DIAGNOSTIC_DIR / "controls"
TARGET_SPEED_KMH = 15.0
LOOKAHEAD_M = 4.0
SPEED_ERROR_FOR_FULL_PEDAL_KMH = 10.0
GAMMA = 0.99
CONTROLS = (
    ("policy_policy", "policy", "policy"),
    ("zero_zero", "zero", "zero"),
    ("pursuit_speed", "pursuit", "speed"),
    ("pursuit_policy", "pursuit", "policy"),
    ("policy_speed", "policy", "speed"),
)


class ProbePolicy:
    """Replace selected action axes while the original policy sees the live observation."""

    def __init__(self, model, env, steering, pedal, target_speed_kmh, lookahead_m):
        self.model = model
        self.env = env
        self.steering = steering
        self.pedal = pedal
        self.target_speed_kmh = target_speed_kmh
        self.lookahead_m = lookahead_m
        self.pursuit = MetaDrivePPProvider()
        self.decisions = []

    def predict(self, observation, deterministic):
        vehicle = self.env.unwrapped.agent
        measured_speed_kmh = float(vehicle.speed_km_h)
        policy_action = None
        space = self.model.action_space
        action = np.zeros(space.shape, dtype=space.dtype)
        if "policy" in (self.steering, self.pedal):
            policy_action, _ = self.model.predict(observation, deterministic=deterministic)
            action[:] = policy_action

        goal_s = pp_reference = None
        if self.steering == "pursuit":
            geometry = self.env.geometry
            position = tuple(vehicle.position)
            projection = geometry.measure(position)
            goal_s = min(projection.route_s_m + self.lookahead_m, geometry.path.total_length)
            goal = geometry.path.position_at(goal_s)
            preview = SimpleNamespace(preview_valid=True, q_xy=goal,
                                      details={"p_xy": position, "psi_rad": vehicle.heading_theta})
            pp_reference = self.pursuit(self.env.unwrapped, preview)
            if not pp_reference["pp_valid"]:
                raise RuntimeError(f"invalid pursuit geometry at s={projection.route_s_m}: {pp_reference}")
            action[0] = pp_reference["u_pp"]

        if self.pedal == "speed":
            action[1] = (self.target_speed_kmh - measured_speed_kmh) / SPEED_ERROR_FOR_FULL_PEDAL_KMH
        action = np.clip(action, space.low, space.high)
        self.decisions.append({
            "policy_steering": None if policy_action is None else float(policy_action[0]),
            "policy_pedal": None if policy_action is None else float(policy_action[1]),
            "pursuit_goal_s_m": goal_s,
            "pursuit_steering": None if pp_reference is None else pp_reference["u_pp"],
            "measured_speed_before_kmh": measured_speed_kmh,
        })
        return action, None


def _run_probe(model, case, steering, pedal, target_speed_kmh, lookahead_m):
    from stable_baselines3.common.utils import check_for_correct_spaces

    from .evaluate import _rollout
    from .replay_check import _end_road_checks

    env = case.make_env()
    try:
        check_for_correct_spaces(env, model.observation_space, model.action_space)
        controller = ProbePolicy(model, env, steering, pedal, target_speed_kmh, lookahead_m)
        rows, episode, timing, obs, _ = _rollout(controller, env, case, None)
        if rows[0]["speed_kmh"] != INITIAL_SPEED_KMH:
            raise RuntimeError(f"{case.id}: expected exact rest, measured {rows[0]['speed_kmh']} km/h")
        end = _end_road_checks(env, rows[-1])
        horizon = int(env.unwrapped.config["horizon"])
        dt = timing.action_duration_seconds
    finally:
        env.close()
    return rows, episode, end, horizon, dt, obs, controller.decisions


def _reward_breakdown(rows):
    weights = [GAMMA ** i for i in range(len(rows) - 1)]
    return {
        **{f"sum_reward_{term}": math.fsum(row[f"reward_{term}"] for row in rows[1:])
           for term in REWARD_TERMS},
        **{f"discounted_reward_{term}": math.fsum(
            w * row[f"reward_{term}"] for w, row in zip(weights, rows[1:], strict=True)
        ) for term in REWARD_TERMS},
        **{f"final_step_reward_{term}": rows[-1][f"reward_{term}"] for term in REWARD_TERMS},
    }


def _run_course(source, direction, target_speed_kmh, lookahead_m, controls):
    from .evaluate import _load_policy

    case = _checked_source(source, direction)
    model = _load_policy(case.checkpoint)
    if not (np.array_equal(model.action_space.low, [-1, -1])
            and np.array_equal(model.action_space.high, [1, 1])):
        raise ValueError(f"{case.id}: expected a 2-D action Box in [-1, 1]")
    episodes = []
    traces = []
    first_reset = None
    baseline_steps = None
    for label, steering, pedal in controls:
        rows, episode, end, horizon, dt, obs, decisions = _run_probe(
            model, case, steering, pedal, target_speed_kmh, lookahead_m,
        )
        reset = (_json_value(rows[0]), obs, horizon, dt)
        if first_reset is None:
            first_reset = reset
            baseline_steps = episode["episode_length"]
        if reset != first_reset:
            raise RuntimeError(f"{case.id}: reset state, horizon or timing differs in {label}")
        metrics = _episode_row(direction, label, None, None, rows, episode, end, baseline_steps)
        for k in ("noise_seed", "steering_sigma", "neutral_extension_steps"):
            del metrics[k]
        episodes.append({
            **metrics, "steering_source": steering, "pedal_source": pedal,
            "horizon_s": horizon * dt, "target_lane_time_ratio": episode["time_in_target_lane_ratio"],
            "strict_success": episode["strict_success"], "goal_within_horizon": episode["success"],
            **_reward_breakdown(rows),
        })
        flags = ("arrive_dest", "wrong_lane_arrival", "start_lane_departure", "out_of_road",
                 "crash", "terminated", "truncated", "max_step")
        episodes[-1].update({f"end_{flag}": rows[-1][flag] for flag in flags})
        fields = ("step", "time_s", "x_m", "y_m", "heading_rad", "speed_kmh", "route_s_m", "lateral_offset_m",
                  "in_target_lane", "on_route_road", "turn_phase", "turn_footprint", "intersection_footprint",
                  "requested_action", "steering", "accelerator", "brake",
                  *(f"reward_{term}" for term in REWARD_TERMS), *flags)
        traces.extend({"direction": direction, "condition": label, **{k: row[k] for k in fields}, **decision}
                      for row, decision in zip(rows, [{}, *decisions], strict=True))
        print(f"{direction} {label}: {episode['episode_length']} steps, end={episode['termination_reason']}, "
              f"lane={episode['time_in_target_lane_ratio']:.3f}, progress={metrics['in_lane_progress_m']:.3f} m, "
              f"return={episode['total_reward']:.3f}", flush=True)
    return episodes, traces, case, first_reset[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target-speed-kmh", type=float, default=TARGET_SPEED_KMH)
    parser.add_argument("--lookahead-m", type=float, default=LOOKAHEAD_M)
    parser.add_argument("--positive-only", action="store_true", help="pilot only the pursuit and speed control")
    args = parser.parse_args()
    if not all(math.isfinite(value) and value > 0 for value in (args.target_speed_kmh, args.lookahead_m)):
        parser.error("target speed and lookahead must be positive and finite")
    source, output = args.source.resolve(), args.output_dir.resolve()
    if args.positive_only and output == DEFAULT_OUTPUT.resolve():
        parser.error("choose a separate --output-dir for the positive-control pilot")
    os.environ["SCS_TRANSFER_PROFILE"] = str(source / "input_profile.toml")

    from .evaluate import EVALUATION_SEED, _csv

    torch.set_num_threads(1)
    controls = tuple(row for row in CONTROLS if row[0] == "pursuit_speed") if args.positive_only else CONTROLS
    output.mkdir(parents=True, exist_ok=True)
    episodes, traces, courses = [], [], {}
    with (output / ".controls.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for direction in MAP_SEEDS:
            group, trace, case, initial = _run_course(
                source, direction, args.target_speed_kmh, args.lookahead_m, controls,
            )
            episodes.extend(group)
            traces.extend(trace)
            courses[direction] = {
                "model_sha256": case.expected_sha256, "profile_sha256": case.profile_sha256,
                "map_seed": case.map_seed, "target_lane": case.target_lane_number,
                "reset": {k: initial[k] for k in ("speed_kmh", "x_m", "y_m", "heading_rad", "vehicle_lane_index")},
            }
        _csv(output / "episodes.csv", episodes)
        _csv(output / "steps.csv", traces)
        _write_json(output / "summary.json", {
            "experimental_control_probe": True, "positive_only_pilot": args.positive_only,
            "versions": {p: version(p) for p in ("metadrive-simulator", "stable-baselines3", "torch", "numpy")},
            "device": "cpu", "evaluation_seed": EVALUATION_SEED, "initial_speed_kmh": INITIAL_SPEED_KMH,
            "controller": {
                "target_speed_kmh": args.target_speed_kmh, "lookahead_m": args.lookahead_m,
                "speed_error_for_full_pedal_kmh": SPEED_ERROR_FOR_FULL_PEDAL_KMH,
                "pursuit": "Fixed reset-lane ReferencePath sampled ahead of the projected ego position with a route-end clamp. "
                           "The existing MetaDrivePPProvider uses the measured axle geometry and steering sign +1.",
                "speed": "Clip (target speed minus measured speed) divided by the full-pedal speed error to [-1, 1].",
                "policy": "Use the corresponding deterministic PPO output on the current observation of the same rollout.",
                "zero": "Command zero steer and zero pedal for the whole rollout.",
            },
            "measurement": {
                "discount_gamma": GAMMA, "first_reward_discount_exponent": 0,
                "horizon_and_termination": "Original round 8 environment and telemetry, including its 500-control-step horizon.",
                "launch_threshold_kmh": LAUNCH_SPEED_KMH,
                "stop_speed_kmh": STOP_SPEED_KMH, "stop_duration_s": STOP_SECONDS,
                "lane": "Round 8 target-lane membership and maximum fixed-route progress before the first lane departure.",
                "turn": "Round 8 entry and exit through the target curved-road footprint.",
            },
            "courses": courses, "episodes": episodes,
        })


if __name__ == "__main__":
    main()
