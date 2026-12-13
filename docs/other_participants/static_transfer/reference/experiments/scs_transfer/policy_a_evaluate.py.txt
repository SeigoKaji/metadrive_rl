"""Deterministic same-scene evaluation of the policy A final checkpoint."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import math
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon

from .round11_followup1_metrics import turn_crossing_indices
from .safety_cost import CONTACT_FLAGS
from .telemetry import STOP_SECONDS, STOP_SPEED_KMH


Row = dict[str, Any]
FAILURE_FLAGS = (
    "out_of_road", "crash_vehicle", "crash_human", "crash_object", "crash_building", "crash_sidewalk",
    "crash", "start_lane_departure", "wrong_lane_arrival",
)
TERMINAL_FLAGS = (*FAILURE_FLAGS, "arrive_dest", "max_step", "TimeLimit.truncated")


class _StaticParticipants:
    """Physical footprints and longitudinal extents on the straight road."""

    def __init__(self, manager, geometry, *, pedestrian=False):
        lane = geometry.path.lanes[0]
        self.origin = np.asarray(lane.start)
        heading = lane.heading_theta_at(0.0)
        self.forward = np.array([math.cos(heading), math.sin(heading)])
        self.lateral = np.array([-self.forward[1], self.forward[0]])
        self.half_lane_width = lane.width_at(0.0) / 2
        self.pedestrian = pedestrian
        self.footprints: list[tuple[Point | Polygon, float]] = []
        self.records = []
        actors = manager.pedestrians if pedestrian else manager.vehicles
        actors_by_id = {actor.id: actor for actor in actors}
        id_field = "pedestrian_id" if pedestrian else "vehicle_id"
        for source in manager.records:
            if source["speed_kmh"] != 0.0:
                raise ValueError("policy A static evaluation requires stopped participants")
            actor = actors_by_id[source[id_field]]
            if pedestrian:
                center = np.asarray(actor.position)
                radius = float(actor.RADIUS)
                longitudinal_center = float((center - self.origin) @ self.forward)
                footprint = Point(center)
                rear, front = longitudinal_center - radius, longitudinal_center + radius
                dimensions = {
                    "radius_m": radius, "height_m": float(actor.HEIGHT),
                    "position_xy_m": center.tolist(), "spawn_lateral_m": float(source["spawn_lateral_m"]),
                }
            else:
                corners = np.asarray(actor.bounding_box)
                extent = (corners - self.origin) @ self.forward
                footprint = Polygon(corners)
                radius = 0.0
                rear, front = float(extent.min()), float(extent.max())
                dimensions = {"length_m": float(actor.LENGTH), "width_m": float(actor.WIDTH)}
            self.footprints.append((footprint, radius))
            self.records.append({
                id_field: str(actor.id), "lane_index": list(source["lane_index"]),
                "distance_from_spawn_m": float(source["distance_m"]),
                **dimensions, "rear_s_m": rear, "front_s_m": front,
            })
        if not self.records or len(self.records) != len(actors_by_id):
            raise ValueError("policy A requires one placement record per static participant")

    def sample(self, ego) -> Row:
        corners = np.asarray(ego.bounding_box)
        rear, front = self.longitudinal_extents(corners)
        return {
            "ego_rear_s_m": rear, "ego_front_s_m": front,
            "ego_fully_in_start_lane": self.fully_in_start_lane(corners),
            "participant_clearances_m": self.clearances(corners),
        }

    def longitudinal_extents(self, corners) -> tuple[float, float]:
        extent = (corners - self.origin) @ self.forward
        return float(extent.min()), float(extent.max())

    def fully_in_start_lane(self, corners) -> bool:
        return bool(np.max(abs((corners - self.origin) @ self.lateral)) <= self.half_lane_width)

    def clearances(self, corners) -> list[float]:
        ego_polygon = Polygon(corners)
        # For the pedestrian, distance to its center minus the physical radius
        # gives the exact circle clearance, including at a vehicle corner.
        return [max(0.0, float(ego_polygon.distance(footprint)) - radius) for footprint, radius in self.footprints]


@contextmanager
def _observe_physics_ticks(engine, observe):
    """Observe each completed physics tick while leaving the engine managers alone."""
    name = "step_physics_world"
    step = engine.step_physics_world
    overridden = name in vars(engine)

    def step_and_observe():
        step()
        observe()

    engine.step_physics_world = step_and_observe
    try:
        yield
    finally:
        if overridden:
            engine.step_physics_world = step
        else:
            del engine.step_physics_world


def _sample(raw, info, *, step, dt, reward=None, action=None, terminated=False, truncated=False) -> Row:
    ego = raw.agent
    measured = info["scs_transfer"]
    target = measured["speed_reward_details"].get("desired_speed_mps")
    # The reward omits speed targeting on reset and terminal overrides. Query
    # the very same profile for those poses when there was no target sample.
    if target is None and raw.roach_speed_profile is not None:
        details = raw.roach_speed_profile.evaluate(ego.position, measured["speed_kmh"] / 3.6, 0.0)
        target = details.get("desired_speed_mps")
    return {
        "step": step, "time_s": step * dt, "x_m": float(ego.position[0]), "y_m": float(ego.position[1]),
        "heading_rad": float(ego.heading_theta), "vehicle_lane_index": list(ego.lane_index),
        "action": None if action is None else np.asarray(action).tolist(), "reward": reward,
        "speed_kmh": float(measured["speed_kmh"]), "target_speed_kmh": None if target is None else 3.6 * target,
        "route_s_m": measured["reference_s_m"], "lateral_offset_m": measured["lateral_offset_m"],
        **{key: measured[key] for key in ("tracking_s_m", "tracking_lateral_offset_m") if key in measured},
        "acceleration_mps2": measured["acceleration_mps2"],
        "measured_lateral_accel_mps2": measured["measured_lateral_accel_mps2"],
        "in_target_lane": measured["in_target_lane"], "on_route_road": measured["on_route_road"],
        "turn_phase": {"turn": "in"}.get(measured["turn_region"], measured["turn_region"]),
        "turn_footprint": measured["turn_footprint"],
        "terminated": bool(terminated), "truncated": bool(truncated),
        **{flag: bool(info.get(flag, False)) for flag in TERMINAL_FLAGS},
    }


def _termination_reason(final: Row, *, truncate_as_terminate: bool, nonterminal_contacts: tuple[str, ...] = ()) -> str:
    ignore_aggregate_crash = any(final[flag] for flag in nonterminal_contacts)
    for flag in FAILURE_FLAGS:
        if final[flag] and flag not in nonterminal_contacts and not (flag == "crash" and ignore_aggregate_crash):
            return flag
    if final["arrive_dest"]:
        return "success"
    if final["terminated"] and not (truncate_as_terminate and final["max_step"]):
        return "other_termination"
    if final["max_step"] and (final["truncated"] or final["terminated"]):
        return "max_step_truncation"
    if final["truncated"]:
        return "time_limit_truncation" if final["TimeLimit.truncated"] else "other_truncation"
    return "evaluation_step_limit"


def _arrival_lane(raw) -> list[str | int] | None:
    ego = raw.agent
    # The host can clear both arrival flags when a failure occurs on this pose.
    if not raw._is_arrive_destination(ego):
        return None
    navigation = ego.navigation
    final_lanes = navigation.final_road.get_lanes(navigation.map.road_network)
    position = ego.position
    nearest = min(final_lanes, key=lambda lane: abs(lane.local_coordinates(position)[1]))
    return list(nearest.index)


def _curve_metrics(geometry, rows: list[Row]) -> Row:
    if geometry.turn_index is None:
        return dict.fromkeys(("turn_direction", "turn_entered", "turn_passed", "turn_passed_in_target_lane",
                              "turn_entry_step", "turn_exit_step"))
    lane = geometry.path.lanes[geometry.turn_index]
    entry, exit_ = turn_crossing_indices(rows)
    # Match the archived Round 12 definition, including the approach from reset.
    lane_kept = exit_ is not None and all(row["in_target_lane"] for row in rows[:exit_ + 1])
    return {
        "turn_direction": "left" if lane.direction * lane.angle > 0.0 else "right",
        "turn_entered": entry is not None, "turn_passed": exit_ is not None,
        "turn_passed_in_target_lane": lane_kept, "turn_entry_step": entry, "turn_exit_step": exit_,
    }


def _can_record_pass(on_route_road: bool, flags: Row) -> bool:
    return on_route_road and not any(flags.get(flag, False)
                                     for flag in ("out_of_road", *CONTACT_FLAGS))


def _participant_metrics(participants: _StaticParticipants | None, rows: list[Row]) -> Row:
    if participants is None:
        return {
            "participants": [], "passed_all_participants": None, "minimum_clearance_m": None,
            "minimum_sampled_clearance_m": None, "minimum_physics_sampled_clearance_m": None,
            "return_to_start_lane": None,
        }

    records = []
    for index, participant in enumerate(participants.records):
        passing = next((row for row in rows[1:] if row["ego_rear_s_m"] >= participant["front_s_m"]
                        and _can_record_pass(row["on_route_road"], row)), None)
        records.append({
            **participant, "pass_step": None if passing is None else passing["step"],
            "minimum_sampled_clearance_m": min(row["participant_clearances_m"][index] for row in rows),
            "minimum_physics_sampled_clearance_m": min(
                row["participant_physics_min_clearances_m"][index] for row in rows
            ),
        })
        if participants.pedestrian:
            records[-1]["pass_lane_index"] = None if passing is None else passing["vehicle_lane_index"]
    return_row = None
    if len(records) == 2 and records[0]["pass_step"] is not None:
        left_start_lane = False
        for row in rows:
            left_start_lane |= not row["ego_fully_in_start_lane"]
            if (left_start_lane and row["ego_fully_in_start_lane"] and row["on_route_road"]
                    and not row["out_of_road"] and row["step"] >= records[0]["pass_step"]):
                return_row = {
                    "step": row["step"], "route_s_m": row["route_s_m"],
                    "position_xy_m": [row["x_m"], row["y_m"]],
                    "route_distance_from_spawn_m": row["route_s_m"] - rows[0]["route_s_m"],
                    "before_second_participant": row["ego_front_s_m"] <= records[1]["rear_s_m"],
                }
                break
    physics_minimum = min(record["minimum_physics_sampled_clearance_m"] for record in records)
    # Bullet can resolve a contact during the tick before its final sample.
    contact = any(row[flag] for row in rows[1:] for flag in CONTACT_FLAGS)
    passed = not contact and all(record["pass_step"] is not None for record in records)
    metrics = {
        "participants": records, "passed_all_participants": passed,
        "minimum_clearance_m": 0.0 if contact else physics_minimum,
        "minimum_sampled_clearance_m": min(record["minimum_sampled_clearance_m"] for record in records),
        "minimum_physics_sampled_clearance_m": physics_minimum,
        "return_to_start_lane": return_row,
    }
    if participants.pedestrian:
        metrics["passed_in_start_lane"] = passed and all(
            row["ego_fully_in_start_lane_through_step"] for row in rows[:max(r["pass_step"] for r in records) + 1]
        )
    return metrics


def _stop_runs(rows: list[Row], dt: float) -> list[Row]:
    stops = []
    for stopped, group in groupby(rows[1:], lambda row: row["speed_kmh"] < STOP_SPEED_KMH):
        run = list(group)
        duration = len(run) * dt
        if stopped and duration + 1e-9 >= STOP_SECONDS:
            stops.append({"start_step": run[0]["step"], "end_step": run[-1]["step"], "duration_s": duration})
    return stops


def _p95_absolute(values) -> float | None:
    samples = [abs(value) for value in values if value is not None]
    return float(np.quantile(samples, 0.95)) if samples else None


def _motion_metrics(rows: list[Row], dt: float) -> Row:
    executed = rows[1:]
    return {
        "lateral_offset_abs_p95_m": _p95_absolute(row["lateral_offset_m"] for row in executed),
        "speed_error_abs_p95_kmh": _p95_absolute(
            row["speed_kmh"] - row["target_speed_kmh"] for row in executed if row["target_speed_kmh"] is not None
        ),
        "longitudinal_jerk_abs_p95_mps3": _p95_absolute(
            (after["acceleration_mps2"] - before["acceleration_mps2"]) / dt
            for before, after in zip(executed, executed[1:])
        ),
        "lateral_jerk_abs_p95_mps3": _p95_absolute(
            (after["measured_lateral_accel_mps2"] - before["measured_lateral_accel_mps2"]) / dt
            for before, after in zip(executed, executed[1:])
            if before["measured_lateral_accel_mps2"] is not None and after["measured_lateral_accel_mps2"] is not None
        ),
    }


def evaluate_policy_a(model, env, *, seed: int, max_steps: int | None = None, gif_path: Path | None = None) -> Row:
    """Evaluate one deterministic episode, optionally recording that same drive to GIF."""
    if max_steps is not None and (type(max_steps) is not int or max_steps <= 0):
        raise ValueError("max_steps must be a positive integer or None")
    observation, info = env.reset(seed=seed)
    raw = env.unwrapped
    if int(info["env_seed"]) != seed:
        raise ValueError(f"policy A requested map seed {seed}, got {info['env_seed']}")
    geometry = env.geometry
    avoidance_path = getattr(env, "avoidance_path", None)
    if avoidance_path is not None:
        from .zhang_metrics import avoidance_task_success, planned_path_clearance

        planned = planned_path_clearance(env)
    pedestrian_manager = getattr(raw.engine, "static_pedestrian_manager", None)
    vehicle_manager = getattr(raw.engine, "lead_vehicle_manager", None)
    participants = None
    if pedestrian_manager is not None:
        participants = _StaticParticipants(pedestrian_manager, geometry, pedestrian=True)
    elif vehicle_manager is not None:
        participants = _StaticParticipants(vehicle_manager, geometry)
    if raw.participant_scene == "02" and pedestrian_manager is None:
        raise RuntimeError("scene 02 requires the static pedestrian manager")
    dt = float(raw.config["physics_world_step_size"] * raw.config["decision_repeat"])
    nonterminal_contacts = tuple(flag for flag in CONTACT_FLAGS if not raw.config[f"{flag}_done"])
    rows = [_sample(raw, info, step=0, dt=dt)]
    samples_this_step = []
    full_lane_this_step = []
    physics_observer = nullcontext()
    if participants is not None:
        rows[0].update(participants.sample(raw.agent))
        rows[0]["participant_physics_min_clearances_m"] = rows[0]["participant_clearances_m"]
        if participants.pedestrian:
            rows[0]["ego_fully_in_start_lane_through_step"] = rows[0]["ego_fully_in_start_lane"]

        def observe_tick():
            corners = raw.agent.bounding_box
            samples_this_step.append(participants.clearances(corners))
            if participants.pedestrian:
                full_lane_this_step.append(participants.fully_in_start_lane(corners))

        physics_observer = _observe_physics_ticks(raw.engine, observe_tick)

    recording = nullcontext()
    if gif_path is not None:
        from .policy_a_visuals import record_policy_a

        recording = record_policy_a(raw, geometry, rows[0], gif_path, avoidance_path=avoidance_path)
    with recording as frames, physics_observer:
        while True:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            row = _sample(raw, info, step=len(rows), dt=dt, reward=float(reward), action=action,
                          terminated=terminated, truncated=truncated)
            if participants is not None:
                row.update(participants.sample(raw.agent))
                if len(samples_this_step) != raw.config["decision_repeat"]:
                    raise RuntimeError(f"unexpected physics tick count: {len(samples_this_step)} at step {row['step']}")
                row["physics_ticks"] = len(samples_this_step)
                row["participant_physics_min_clearances_m"] = [min(values) for values in zip(*samples_this_step)]
                samples_this_step.clear()
                if participants.pedestrian:
                    row["ego_fully_in_start_lane_through_step"] = all(full_lane_this_step) and row["ego_fully_in_start_lane"]
                    full_lane_this_step.clear()
            rows.append(row)
            ended = terminated or truncated or row["step"] == max_steps
            if frames is not None:
                terminal_reason = (
                    _termination_reason(row, truncate_as_terminate=bool(raw.config["truncate_as_terminate"]),
                                        nonterminal_contacts=nonterminal_contacts)
                    if ended else None
                )
                frames.capture_step(row, action, info, terminal_reason=terminal_reason)
            if ended:
                break
        media = frames.publish(gif_path, dt) if frames is not None else {}

    final = rows[-1]
    reason = _termination_reason(final, truncate_as_terminate=bool(raw.config["truncate_as_terminate"]),
                                 nonterminal_contacts=nonterminal_contacts)
    arrival_lane = _arrival_lane(raw)
    goal_reached = arrival_lane is not None
    stops = _stop_runs(rows, dt)
    timeout = reason in {"max_step_truncation", "time_limit_truncation"}
    terminal_stop = stops[-1] if timeout and stops and stops[-1]["end_step"] == final["step"] else None
    curve = _curve_metrics(geometry, rows)
    static = _participant_metrics(participants, rows)
    contact_flags = {flag: any(row[flag] for row in rows[1:]) for flag in CONTACT_FLAGS}
    ever_contact = any(contact_flags.values())
    out_of_road = any(row["out_of_road"] for row in rows[1:])
    success = reason == "success" and (participants is None or (not ever_contact and not out_of_road))
    stopped_before = False
    if terminal_stop is not None and participants is not None:
        stop_front = max(row["ego_front_s_m"] for row in rows[terminal_stop["start_step"]:])
        stopped_before = any(record["pass_step"] is None and stop_front <= record["rear_s_m"]
                             for record in static["participants"])
    outcome = reason
    if goal_reached and ever_contact and participants is not None:
        outcome = "goal_after_contact"
    elif goal_reached and reason in {"success", "wrong_lane_arrival"} and participants is not None:
        outcome = "passed_and_reached_goal" if static["passed_all_participants"] else "goal_without_passing"
    elif stopped_before:
        outcome = "stopped_before_participant_timeout"

    result = {
        "map_name": raw.config["map"], "map_seed": seed, "participant_scene": raw.participant_scene,
        "deterministic": True, "evaluation_episodes": 1,
        "episode_length": final["step"], "episode_time_s": final["time_s"], "control_dt_s": dt,
        "physics_dt_s": float(raw.config["physics_world_step_size"]),
        "clearance_physics_ticks": sum(row["physics_ticks"] for row in rows[1:]) if participants is not None else None,
        "initial_speed_kmh": rows[0]["speed_kmh"], "started": any(row["speed_kmh"] >= STOP_SPEED_KMH for row in rows),
        "total_reward": math.fsum(row["reward"] for row in rows[1:]),
        "outcome": outcome, "termination_reason": reason,
        "terminated": final["terminated"], "truncated": final["truncated"], "timeout": timeout,
        "terminal_flags": {flag: final[flag] for flag in TERMINAL_FLAGS},
        "passed": static["passed_all_participants"] if participants is not None else curve["turn_passed_in_target_lane"],
        "goal_reached": goal_reached, "success": success, "wrong_lane_arrival": final["wrong_lane_arrival"],
        "acceptance_passed": bool(goal_reached and success and static["passed_all_participants"])
        if participants is not None else None,
        "arrival_lane": arrival_lane[-1] if arrival_lane else None, "arrival_lane_index": arrival_lane,
        "start_lane_index": rows[0]["vehicle_lane_index"],
        **contact_flags, "ever_contact": ever_contact, "out_of_road": out_of_road,
        "lane_departure": any(not row["in_target_lane"] for row in rows[1:]),
        "maximum_route_progress_m": max(row["route_s_m"] for row in rows) - rows[0]["route_s_m"],
        "stop_runs": stops, "stop_duration_s": math.fsum(stop["duration_s"] for stop in stops),
        "stopped_until_timeout": terminal_stop is not None, "stopped_before_participant_timeout": stopped_before,
        "necessary_stop_duration_s": None, "avoidable_stop_duration_s": None,
        "measurement_definitions": {
            "clearance": "Minimum planar distance between physical chassis footprints at reset and after each "
                         "physics tick. A vehicle contact establishes zero episode clearance. "
                         "minimum_sampled_clearance_m uses reset/control samples only.",
            "stop": f"At least {STOP_SECONDS:g} s of consecutive control samples below {STOP_SPEED_KMH:g} km/h. "
                    "Necessity of a stop requires a separate assessment of whether safe motion was possible.",
            "passed": "Curves use the physical exit with start-lane membership through that exit. "
                      "Static scenes use the ego chassis rear reaching each participant chassis front along the road.",
            "arrival_lane": "Zero-based index of the nearest final-road lane center on physical arrival. "
                            "The destination check uses the final pose and success follows the environment flag.",
            "jerk": "Finite difference of consecutive post-action acceleration samples over one control interval.",
            "speed_error": "Absolute deviation from the fixed-route Roach target on states with a defined target.",
            **({
                "clearance": "Minimum planar clearance from the ego chassis to the pedestrian circle at reset "
                             "and after each physics tick. Pedestrian contact sets the episode minimum to zero. "
                             "minimum_sampled_clearance_m uses reset/control samples only.",
                "passed": "The ego chassis rear reaches or goes beyond the pedestrian circle's front along the road.",
                "passed_in_start_lane": "The entire ego chassis stays within the start lane at reset and at each "
                                        "physics/control sample through the first passing control sample.",
            } if raw.participant_scene == "02" else {}),
        },
        **curve, **static, **_motion_metrics(rows, dt), "step_trace": rows, **media,
    }
    if avoidance_path is not None:
        result.update(planned)
        result["avoidance_task_success"] = avoidance_task_success(result)
        result["tracking_error_abs_p95_m"] = _p95_absolute(row["tracking_lateral_offset_m"] for row in rows[1:])
        result["measurement_definitions"]["speed_error"] = "Absolute deviation from the avoidance path's Roach target."
    return result
