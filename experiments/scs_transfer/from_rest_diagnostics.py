"""Evaluate the final round 8 X policies from rest with controlled steering interventions."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
from itertools import groupby
import math
import os
from pathlib import Path
from statistics import median

import numpy as np
import torch

from evaluation_results import _json_value, _write_json

from .from_rest_extension import DEFAULT_ROUND8, DIAGNOSTIC_DIR
from .round8_settings import CHECKPOINTS, MAP_SEEDS, POINTS_VARIANT
from .telemetry import STOP_SECONDS, STOP_SPEED_KMH


DEFAULT_SOURCE = DEFAULT_ROUND8 / POINTS_VARIANT.name
DEFAULT_OUTPUT = DIAGNOSTIC_DIR / "diagnostics"
INITIAL_SPEED_KMH = 0.0
LAUNCH_SPEED_KMH = STOP_SPEED_KMH
TRIALS = {"X-R": "D", "X-L": "A"}
SIGMAS = (1.0, 0.25)


class SteeringIntervention:
    """Use the fresh policy mean for steering and a fixed, indexed pedal schedule."""

    def __init__(self, policy, pedal: np.ndarray, sigma: float | None, noise: np.ndarray):
        self.policy = policy
        self.pedal = pedal
        self.sigma = sigma
        self.noise = noise
        self.actions = []

    def predict(self, observation, deterministic):
        index = len(self.actions)
        mean = z = None
        unclipped = 0.0
        if self.sigma is not None:
            with torch.inference_mode():
                obs_tensor, _ = self.policy.obs_to_tensor(observation)
                distribution = self.policy.get_distribution(obs_tensor)
                mean = float(distribution.distribution.mean[0, 0].item())
            z = float(self.noise[index])
            unclipped = mean + self.sigma * z
        space = self.policy.action_space
        action = np.clip([unclipped, self.pedal[index]], space.low, space.high).astype(space.dtype)
        self.actions.append({"steering_mean": mean, "noise_z": z, "steering_unclipped": unclipped,
                             "steering_clipped": bool(unclipped < space.low[0] or unclipped > space.high[0])})
        return action, None


class RecordedActions:
    """Replay the recorded steering and pedal without consulting the observation."""

    def __init__(self, policy, rows):
        self.policy = policy
        self.actions = iter(np.asarray([row["requested_action"] for row in rows[1:]],
                                       dtype=policy.action_space.dtype))

    def predict(self, observation, deterministic):
        try:
            return next(self.actions), None
        except StopIteration:
            raise RuntimeError("open-loop replay requested an action after the reference ended") from None


def _checked_source(source: Path, direction: str):
    from .environment import base_selection
    from .evaluate import Case, _sha256_file
    from .train import ROUND8_CONDITIONS, _read_json

    model_root = source / direction
    settings = _read_json(model_root / "effective_config.json")
    training = _read_json(model_root / "training_summary.json")
    condition = ROUND8_CONDITIONS[direction]
    seed = MAP_SEEDS[direction]
    lane = 2 if direction == "X-R" else 0
    profile_digest = base_selection().source_sha256
    case = Case(direction, "X", seed, INITIAL_SPEED_KMH, "diagnostics_from_rest", model_root / "final.zip",
                0, 0, expected_sha256=training["model_sha256"], condition=condition,
                target_lane_number=lane, profile_sha256=profile_digest, x_timesteps=CHECKPOINTS[-1])
    env_settings = settings["environment"]
    if (settings["trial"] != TRIALS[direction] or training["status"] != "success"
            or training["actual_stage_timesteps"] != CHECKPOINTS[-1]
            or settings["ppo"]["vec_normalize"] is not False
            or env_settings["source"]["sha256"] != profile_digest
            or env_settings["scenario_seeds"] != [seed] or env_settings["map_name"] != "X"
            or env_settings["spawn_speed_kmh"] != condition.speed_kmh
            or env_settings["observation_space"]["shape"] != [277]):
        raise ValueError(f"{model_root}: unexpected training configuration")
    if _sha256_file(case.checkpoint) != case.expected_sha256:
        raise ValueError(f"{case.checkpoint}: model ZIP differs from the training metadata")
    return case


def _fresh_rollout(policy, case):
    from stable_baselines3.common.utils import check_for_correct_spaces

    from .evaluate import _rollout
    from .replay_check import _end_road_checks

    # Reusing a simulator changes subsequent physics rollouts even if reset observations match.
    env = case.make_env()
    base_policy = policy.policy
    try:
        check_for_correct_spaces(env, base_policy.observation_space, base_policy.action_space)
        rows, episode, timing, obs, _ = _rollout(policy, env, case, None)
        if rows[0]["speed_kmh"] != INITIAL_SPEED_KMH:
            raise RuntimeError(f"{case.id}: expected exact rest, measured {rows[0]['speed_kmh']} km/h")
        end = _end_road_checks(env, rows[-1])
        horizon = int(env.unwrapped.config["horizon"])
    finally:
        env.close()
    return rows, episode, end, horizon, obs, timing.action_duration_seconds


def _episode_row(direction, condition, seed, sigma, rows, episode, end, baseline_steps):
    origin = rows[0]["route_s_m"]
    departure_step = next((r["step"] for r in rows[1:] if r["in_target_lane"] is False), None)
    in_lane = rows[:departure_step] if departure_step is not None else rows
    road_departure_step = next((r["step"] for r in rows[1:] if r["out_of_road"]), None)
    on_road = rows[:road_departure_step] if road_departure_step is not None else rows
    first_curve = next((r for r in rows[1:] if r["turn_footprint"]), None)
    first_launch = next((r for r in rows[1:] if r["speed_kmh"] >= LAUNCH_SPEED_KMH), None)
    dt = rows[1]["time_s"]
    low_speed_runs = [list(group) for slow, group in groupby(
        rows[1:], lambda row: row["speed_kmh"] < STOP_SPEED_KMH
    ) if slow]
    stops = [run for run in low_speed_runs if len(run) * dt + 1e-9 >= STOP_SECONDS]
    first_stop = stops[0][0] if stops else None
    return {
        "direction": direction, "condition": condition, "noise_seed": seed, "steering_sigma": sigma,
        "steps": episode["episode_length"], "time_s": episode["episode_time_s"],
        "termination_reason": episode["termination_reason"], "end_out_of_road_inputs": end["end_active_out_of_road_inputs"],
        "turn_entered": episode["turn_enter_speed_kmh"] is not None, "turn_pass": episode["turn_pass"],
        "intended_curve_footprint_reached": first_curve is not None, "goal": episode["success"],
        "turn_enter_speed_kmh": episode["turn_enter_speed_kmh"],
        "first_curve_footprint_step": None if first_curve is None else first_curve["step"],
        "first_curve_footprint_progress_m": None if first_curve is None else first_curve["route_s_m"] - origin,
        "first_lane_departure_step": departure_step,
        "first_lane_departure_progress_m": None if departure_step is None else rows[departure_step]["route_s_m"] - origin,
        "in_lane_progress_m": max(r["route_s_m"] for r in in_lane) - origin,
        "in_lane_progress_at_reference_horizon_m": max(r["route_s_m"] for r in in_lane[:baseline_steps + 1]) - origin,
        "distance_traveled_before_lane_departure_m": math.fsum(
            math.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"]) for a, b in zip(in_lane, in_lane[1:])
        ),
        "in_road_progress_m": max(r["route_s_m"] for r in on_road) - origin,
        "maximum_route_progress_m": max(r["route_s_m"] for r in rows) - origin,
        "end_route_progress_m": rows[-1]["route_s_m"] - origin,
        "turn_entrance_from_reset_m": rows[0]["turn_start_s_m"] - origin,
        "end_lateral_offset_m": rows[-1]["lateral_offset_m"],
        "end_x_m": rows[-1]["x_m"], "end_y_m": rows[-1]["y_m"], "end_heading_rad": rows[-1]["heading_rad"],
        "initial_speed_kmh": rows[0]["speed_kmh"], "peak_speed_kmh": max(r["speed_kmh"] for r in rows),
        "launched": first_launch is not None,
        "first_launch_step": None if first_launch is None else first_launch["step"],
        "first_launch_time_s": None if first_launch is None else first_launch["time_s"],
        "first_launch_speed_kmh": None if first_launch is None else first_launch["speed_kmh"],
        "minimum_speed_kmh": min(r["speed_kmh"] for r in rows),
        "end_speed_kmh": rows[-1]["speed_kmh"],
        "stopped": bool(stops),
        "stopped_after_launch": first_launch is not None and any(
            run[0]["step"] > first_launch["step"] for run in stops
        ),
        "on_route_stop": bool(episode["stops"]),
        "pre_turn_stop": episode["pre_turn_stop"], "turn_stop": episode["turn_stop"],
        "first_stop_step": None if first_stop is None else first_stop["step"],
        "first_stop_region": None if first_stop is None else first_stop["region"],
        "first_stop_progress_m": None if first_stop is None else first_stop["route_s_m"] - origin,
        "first_stop_xy_m": None if first_stop is None else [first_stop["x_m"], first_stop["y_m"]],
        "longest_stop_s": max((len(run) * dt for run in stops), default=None),
        "neutral_extension_steps": max(0, episode["episode_length"] - baseline_steps),
        "total_reward": episode["total_reward"],
    }


def _step_rows(episode_row, rows, controls):
    fields = ("step", "time_s", "x_m", "y_m", "heading_rad", "speed_kmh", "route_s_m", "lateral_offset_m",
              "in_target_lane", "turn_phase", "intersection_footprint", "turn_footprint", "out_of_road",
              "steering", "accelerator", "brake", "terminated", "truncated")
    labels = {key: episode_row[key] for key in ("direction", "condition", "noise_seed", "steering_sigma")}
    return [
        {**labels, **{k: row[k] for k in fields},
         "requested_steering": None if row["step"] == 0 else row["requested_action"][0],
         "requested_pedal": None if row["step"] == 0 else row["requested_action"][1],
         **control}
        for row, control in zip(rows, controls, strict=True)
    ]


def _run_course(source, direction, seed_count):
    from stable_baselines3.common.distributions import DiagGaussianDistribution

    from .evaluate import _load_policy

    case = _checked_source(source, direction)
    model = _load_policy(case.checkpoint)
    if (not isinstance(model.policy.action_dist, DiagGaussianDistribution) or model.policy.squash_output
            or not np.array_equal(model.action_space.low, [-1, -1])
            or not np.array_equal(model.action_space.high, [1, 1])):
        raise ValueError(f"{case.id}: expected an unsquashed 2-D diagonal Gaussian PPO Box in [-1, 1]")
    reference = _fresh_rollout(model, case)
    replay = _fresh_rollout(_load_policy(case.checkpoint), case)
    if _json_value(replay) != _json_value(reference):
        raise RuntimeError(f"{case.id}: the two independent from-rest deterministic rollouts differ")
    rows, episode, end, horizon, obs, dt = reference
    open_loop_replay = _fresh_rollout(RecordedActions(model.policy, rows), case)
    if _json_value(open_loop_replay) != _json_value(reference):
        raise RuntimeError(f"{case.id}: replay of the recorded from-rest controls differs from the reference")
    reset = _json_value(rows[0])
    baseline_steps = episode["episode_length"]
    baseline = _episode_row(direction, "deterministic", None, None, rows, episode, end, baseline_steps)
    print(
        f"{direction}: from-rest deterministic and recorded-action replays exact; {baseline_steps} steps, "
        f"launched={baseline['launched']}, end={baseline['termination_reason']}",
        flush=True,
    )
    episodes = [baseline]
    steps = _step_rows(baseline, rows, [{}] * len(rows))
    pairs = []
    pedal = np.zeros(horizon)
    pedal[:baseline_steps] = [row["requested_action"][1] for row in rows[1:]]

    def intervene(label, seed, sigma, noise):
        policy = SteeringIntervention(model.policy, pedal, sigma, noise)
        trace, episode, end, control_horizon, actual_obs, actual_dt = _fresh_rollout(policy, case)
        if (actual_obs != obs or _json_value(trace[0]) != reset
                or actual_dt != dt or control_horizon != horizon):
            raise RuntimeError(f"{case.id}: initial state or timing differs from the from-rest reference")
        summary = _episode_row(direction, label, seed, sigma, trace, episode, end, baseline_steps)
        summary["steering_clipped_steps"] = sum(a["steering_clipped"] for a in policy.actions)
        episodes.append(summary)
        step_rows = _step_rows(summary, trace, [{}, *policy.actions])
        steps.extend(step_rows)
        return summary, step_rows

    intervene("zero_steering", None, None, np.zeros(horizon))
    for seed in range(seed_count):
        noise = np.random.Generator(np.random.PCG64(seed)).standard_normal(horizon)
        wide, wide_trace = intervene("sigma_1.0", seed, SIGMAS[0], noise)
        narrow, narrow_trace = intervene("sigma_0.25", seed, SIGMAS[1], noise)
        for wide_step, narrow_step in zip(wide_trace[1:], narrow_trace[1:]):
            if any(wide_step[k] != narrow_step[k] for k in ("requested_pedal", "accelerator", "brake", "noise_z")):
                raise RuntimeError(f"{case.id}, noise seed {seed}: paired controls disagree")
        pairs.append({
            "direction": direction, "noise_seed": seed, "initial_speed_kmh": reset["speed_kmh"],
            "shared_steps": min(wide["steps"], narrow["steps"]),
            **{f"{metric}_delta_narrow_minus_wide": narrow[metric] - wide[metric]
               for metric in ("in_lane_progress_m", "in_lane_progress_at_reference_horizon_m",
                              "maximum_route_progress_m", "steps")},
        })
        if (seed + 1) % 8 == 0 or seed + 1 == seed_count:
            print(f"{direction}: {seed + 1}/{seed_count} noise pairs", flush=True)

    settings = {"model_sha256": case.expected_sha256, "profile_sha256": case.profile_sha256,
                "trial": TRIALS[direction], "map_seed": case.map_seed,
                "target_lane": case.target_lane_number, "spawn_speed_kmh": case.speed_kmh,
                "training_initial_speed_kmh": case.condition.speed_kmh,
                "reset_state": {k: reset[k] for k in ("x_m", "y_m", "heading_rad", "speed_kmh", "vehicle_lane_index")},
                "initial_observation": obs,
                "horizon_steps": horizon, "control_dt_s": dt,
                "recorded_pedal_steps": baseline_steps, "deterministic_runs": 2, "deterministic_replay_exact": True,
                "open_loop_replay_steps": baseline_steps, "open_loop_replay_exact": True,
                "learned_action_std": model.policy.log_std.detach().exp().tolist()}
    return settings, episodes, steps, pairs


def _condition_results(episodes):
    return {
        label: {
            "count": len(group),
            "termination_reasons": dict(Counter(ep["termination_reason"] for ep in group)),
            **{metric: sum(ep[metric] for ep in group) for metric in
               ("launched", "turn_entered", "intended_curve_footprint_reached", "turn_pass", "goal",
                "stopped", "stopped_after_launch",
                "on_route_stop", "pre_turn_stop")},
            **{f"median_{metric}": median(ep[metric] for ep in group) for metric in
               ("in_lane_progress_m", "in_lane_progress_at_reference_horizon_m", "maximum_route_progress_m", "steps")},
        }
        for label in ("deterministic", "zero_steering", "sigma_1.0", "sigma_0.25")
        if (group := [ep for ep in episodes if ep["condition"] == label])
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="round 8 selected variant directory")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed-count", type=int, default=32, help="number of paired seeds per course, starting at 0")
    args = parser.parse_args()
    if args.seed_count < 1:
        parser.error("--seed-count must be positive")
    source, output = args.source.resolve(), args.output_dir.resolve()
    for previous in (source, DEFAULT_ROUND8.resolve()):
        if output.is_relative_to(previous) or previous.is_relative_to(output):
            parser.error("use a separate output directory for the from-rest evaluation")
    os.environ["SCS_TRANSFER_PROFILE"] = str(source / "input_profile.toml")

    from .evaluate import EVALUATION_SEED, _csv
    from .train import _read_json

    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    settings, stats, all_episodes, all_steps, all_pairs = {}, {}, [], [], []
    with (output / ".diagnostics.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary_path = output / "summary.json"
        if summary_path.is_file() and _read_json(summary_path).get("evaluation_initial_speed_kmh") != INITIAL_SPEED_KMH:
            raise ValueError(f"{summary_path}: choose an output directory for evaluation from rest")
        for direction in MAP_SEEDS:
            settings[direction], episodes, steps, pairs = _run_course(source, direction, args.seed_count)
            stats[direction] = _condition_results(episodes)
            all_episodes.extend(episodes)
            all_steps.extend(steps)
            all_pairs.extend(pairs)
        _csv(output / "episodes.csv", all_episodes)
        _csv(output / "steps.csv", all_steps)
        _csv(output / "pairs.csv", all_pairs)
        _write_json(summary_path, {
            "source_variant": POINTS_VARIANT.name, "versions": {p: version(p) for p in
                ("metadrive-simulator", "stable-baselines3", "torch", "numpy")},
            "device": "cpu", "evaluation_seed": EVALUATION_SEED, "noise_seeds": list(range(args.seed_count)),
            "evaluation_initial_speed_kmh": INITIAL_SPEED_KMH, "launch_speed_threshold_kmh": LAUNCH_SPEED_KMH,
            "methods": {
                "start": "Each fresh simulator reads exact 0 km/h and matches the from-rest deterministic reset state",
                "reference": "New deterministic execution from rest independently replayed using a reloaded model and fresh simulator",
                "open_loop_replay": "The full recorded steering and pedal sequence is replayed in a fresh simulator "
                                    "and compared with the reference reset observation, trajectory, rewards and termination",
                "pedal": "Replay the clipped pedal from the deterministic from-rest rollout by step, then use neutral pedal 0",
                "steering": "Zero, or the unclipped learned mean on each episode's current observation plus sigma times z",
                "noise": "PCG64 seeded once per pair; one shared standard_normal float64 draw per scheduled control step",
                "clamp": "Both action axes clipped to [-1, 1] and passed as float32",
                "progress": "Maximum fixed-route projection from reset before first target-lane departure",
                "reference_horizon": "A second progress measurement using at most the number of from-rest deterministic steps",
                "turn_entry": "Round 8 entry from the approach into any same-direction lane on the target curved edge",
                "intended_curve_footprint_reached": "Any sample on that curved edge, regardless of its preceding phase",
                "launch": f"First post-step sample at or above {LAUNCH_SPEED_KMH} km/h",
                "stop": f"Speed below {STOP_SPEED_KMH} km/h for at least {STOP_SECONDS} s anywhere, including continued rest",
                "stopped_after_launch": "A sustained low-speed sequence beginning after the first launch sample",
                "on_route_stop": "The round 8 criterion with low-speed samples contained in one on-route region",
            },
            "courses": settings, "condition_results": stats,
        })


if __name__ == "__main__":
    main()
