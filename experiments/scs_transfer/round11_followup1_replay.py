"""Replay a saved CPU Round 11 rollout and replace individual action components."""

from __future__ import annotations

from contextlib import closing
import math

import numpy as np

from evaluation_results import _json_value


BRANCH_DISTANCE_M = 30.0
CONTROLLERS = (
    ("ppo_ppo", "policy", "policy"),
    ("ppo_speed", "policy", "speed"),
    ("pursuit_ppo", "pursuit", "policy"),
    ("pursuit_speed", "pursuit", "speed"),
)
_EXACT_FIELDS = (
    "step", "time_s", "map_seed", "requested_action", "vehicle_lane_index", "navigation_reference_road",
    "in_target_lane", "turn_phase", "turn_footprint", "intersection_footprint", "on_route_road",
    "steering", "accelerator", "brake", "terminated", "truncated", "max_step", "arrive_dest", "out_of_road",
)
_POSITION_FIELDS = ("x_m", "y_m", "heading_rad", "speed_kmh", "route_s_m", "lateral_offset_m")
_REWARD_FIELDS = ("progress", "speed", "lateral_accel", "prediction", "terminal", "total")


def _distance_to_entry(row):
    return row["turn_start_s_m"] - row["route_s_m"]


def _find_branch(rows):
    return next((row["step"] for row in rows if _distance_to_entry(row) <= BRANCH_DISTANCE_M), None)


def _branch_state(env, observation):
    host = env.unwrapped
    vehicle = host.agent
    return _json_value({
        "episode_step": host.episode_step,
        "map_seed": host.current_seed,
        "position_xy_m": list(vehicle.position),
        "position_z_m": vehicle.get_z(),
        "heading_rad": vehicle.heading_theta,
        "roll_rad": vehicle.roll,
        "pitch_rad": vehicle.pitch,
        "linear_velocity_mps": list(vehicle.body.get_linear_velocity()),
        "angular_velocity_radps": list(vehicle.body.get_angular_velocity()),
        "previous_position_xy_m": list(vehicle.last_position),
        "previous_velocity_xy_mps": vehicle.last_velocity,
        "previous_heading": list(vehicle.last_heading_dir),
        "current_action": vehicle.current_action,
        "previous_action": vehicle.last_action,
        "vehicle_lane_index": vehicle.lane_index,
        "navigation_reference_lanes": [lane.index for lane in vehicle.navigation.current_ref_lanes],
        "observation": np.asarray(observation),
    })


class _BranchPolicy:
    """Run the original PPO prefix, then replace only the requested action components."""

    def __init__(self, model, env, branch_step, steering, pedal, reference_state):
        from .from_rest_control_probe import LOOKAHEAD_M, ProbePolicy

        self.model = model
        self.env = env
        self.branch_step = branch_step
        self.reference_state = reference_state
        self.steering = steering
        self.pedal = pedal
        self.step = 0
        self.state = None
        self.probe = ProbePolicy(model, env, steering, pedal, None, LOOKAHEAD_M)
        self.decisions = {}

    def predict(self, observation, deterministic):
        if self.step == self.branch_step:
            self.state = _branch_state(self.env, observation)
            if self.reference_state is not None:
                differences = [key for key, value in self.state.items() if value != self.reference_state[key]]
                if differences:
                    raise RuntimeError(f"branch state differs before intervention on {differences}")

        self.step += 1
        if self.step <= self.branch_step:
            return self.model.predict(observation, deterministic=deterministic)

        host = self.env.unwrapped
        if self.pedal == "speed":
            route_s = self.env.geometry.project(host.agent.position).route_s_m
            self.probe.target_speed_kmh = host.roach_speed_profile.target_at(route_s)[0] * 3.6
        action, state = self.probe.predict(observation, deterministic=deterministic)
        self.decisions[self.step] = {
            **self.probe.decisions[-1],
            "target_speed_before_kmh": self.probe.target_speed_kmh,
            "requested_steer_source": self.steering,
            "requested_pedal_source": self.pedal,
        }
        return action, state


def _validate_saved_rows(expected, observed, label):
    from .replay_check import POSITION_TOLERANCE_M, REWARD_TOLERANCE

    if len(expected) != len(observed):
        raise RuntimeError(f"{label}: expected {len(expected)} records, got {len(observed)}")
    peak = dict.fromkeys((*_POSITION_FIELDS, *(f"reward_{term}" for term in _REWARD_FIELDS)), 0.0)
    for saved, live in zip(expected, observed, strict=True):
        for key in _EXACT_FIELDS:
            if saved[key] != live[key]:
                raise RuntimeError(f"{label}, step {saved['step']}: saved {key} {saved[key]!r} != {live[key]!r}")
        for key in peak:
            wanted, got = saved[key], live[key]
            if wanted is None and got is None:
                continue
            tolerance = REWARD_TOLERANCE if key.startswith("reward_") else POSITION_TOLERANCE_M
            if wanted is None or got is None or not math.isclose(wanted, got, rel_tol=0, abs_tol=tolerance):
                raise RuntimeError(f"{label}, step {saved['step']}: saved {key} {wanted!r} != {got!r}")
            peak[key] = max(peak[key], abs(wanted - got))
    return peak


def _record_controllers(rows, policy, profile):
    maximum_target_difference = 0.0
    applied_count = 0
    for row in rows:
        target, limiting_distance, _, _ = profile.target_at(row["route_s_m"])
        target *= 3.6
        reward_target = row["speed_reward_details"]["desired_speed_mps"]
        if reward_target is not None:
            maximum_target_difference = max(maximum_target_difference, abs(target - reward_target * 3.6))
        decision = policy.decisions.get(row["step"])
        if decision is not None:
            row.update(decision)
            steer, pedal = row["requested_action"]
            if steer != row["steering"] or pedal != row["accelerator"] - row["brake"]:
                raise RuntimeError(f"step {row['step']}: the simulator applied a different control")
            applied_count += 1
        row.update(target_speed_kmh=target, target_limiting_distance_m=limiting_distance)
    return {"recorded_applied_steps": applied_count, "max_reward_target_difference_kmh": maximum_target_difference}


def run_case(case, original, saved_rows):
    """Return one case's replay checks, four episode summaries and full per-controller traces."""

    from stable_baselines3.common.utils import check_for_correct_spaces

    from .environment import BASE_PROFILE
    from .evaluate import EVALUATION_SEED, _load_policy, _rollout, _sha256_file
    from .replay_check import REWARD_TOLERANCE
    from .round11_followup1_metrics import measure_rollout

    case_id = case.id
    saved_episode, = original["episodes"]
    if not (case_id == original["case_id"] and case.map_seed == original["map_seed"]
            and original["evaluation_seed"] == EVALUATION_SEED and original["deterministic"] is True
            and original["arrival_reward_mode"] == case.training_environment["arrival_reward_mode"] == "metadrive"
            and original["profile_sha256"] == case.profile_sha256 == _sha256_file(BASE_PROFILE)
            and saved_episode["episode_length"] + 1 == len(saved_rows)):
        raise ValueError(f"{case_id}: inconsistent saved evaluation metadata or active profile")
    checkpoint_sha = _sha256_file(case.checkpoint)
    if checkpoint_sha != original["model_sha256"] or checkpoint_sha != case.expected_sha256:
        raise ValueError(f"{case_id}: checkpoint does not match saved evaluation")
    branch_step = _find_branch(saved_rows)
    if branch_step is None or branch_step >= len(saved_rows) - 1:
        raise ValueError(f"{case_id}: the saved rollout has no actionable 30 m branch state")

    model = _load_policy(case.checkpoint, case.algorithm)
    if (not np.array_equal(model.action_space.low, [-1, -1])
            or not np.array_equal(model.action_space.high, [1, 1]) or model.get_vec_normalize_env() is not None):
        raise ValueError(f"{case_id}: expected direct PPO inference with a two-element continuous action")
    results, traces, checks = [], {}, {}
    reference_state = None
    for label, steering, pedal in CONTROLLERS:
        with closing(case.make_env()) as env:
            check_for_correct_spaces(env, model.observation_space, model.action_space)
            policy = _BranchPolicy(model, env, branch_step, steering, pedal, reference_state)
            rows, episode, timing, reset, _ = _rollout(policy, env, case, None)
            rows = _json_value(rows)
            if env.unwrapped.agent.enable_reverse or env.unwrapped.roach_speed_profile is None:
                raise ValueError(f"{case_id}: expected the original speed profile and reverse disabled")
            if (timing.action_duration_seconds != original["control_dt_s"] or reset != original["initial_observation"]
                    or policy.state is None or policy.state["episode_step"] != branch_step
                    or _find_branch(rows) != branch_step):
                raise RuntimeError(f"{case_id}/{label}: reset, control interval or first 30 m state differs")

            baseline = label == "ppo_ppo"
            comparison_length = len(saved_rows) if baseline else branch_step + 1
            if baseline and len(rows) != comparison_length:
                raise RuntimeError(f"{case_id}/{label}: saved episode length differs")
            peak = _validate_saved_rows(saved_rows[:comparison_length], rows[:comparison_length], f"{case_id}/{label}")
            if baseline:
                reference_state = policy.state
                if (episode["termination_reason"] != saved_episode["termination_reason"]
                        or not math.isclose(episode["total_reward"], saved_episode["total_reward"],
                                            rel_tol=0, abs_tol=REWARD_TOLERANCE)):
                    raise RuntimeError(f"{case_id}: baseline termination or total reward differs")
            checks[label] = {
                "compared_steps": comparison_length - 1,
                "max_saved_row_differences": peak,
                "branch_state_exact": True,
                **_record_controllers(rows, policy, env.unwrapped.roach_speed_profile),
            }

        result = measure_rollout(rows, branch_step=branch_step, termination_reason=episode["termination_reason"])
        results.append({
            **result, "controller": label, "steering_source": steering, "pedal_source": pedal,
            "episode_length": episode["episode_length"], "total_reward": episode["total_reward"],
            "goal": episode["success"], "termination_reason": episode["termination_reason"],
        })
        traces[label] = rows

    return {
        "case_id": case_id,
        "map_seed": case.map_seed,
        "evaluation_seed": EVALUATION_SEED,
        "checkpoint_sha256": checkpoint_sha,
        "branch_step": branch_step,
        "branch_distance_m": _distance_to_entry(saved_rows[branch_step]),
        "previous_branch_distance_m": _distance_to_entry(saved_rows[branch_step - 1]) if branch_step else None,
        "branch_state": reference_state,
        "controllers": checks,
    }, results, traces
