"""Measurements from the standard evaluator's reset and post-action poses."""

from __future__ import annotations

import math

from .geometry import RouteGeometry
from .lppo_scenes import SCENE_SPECS
from .round11_followup1_metrics import turn_crossing_indices
from .safety_cost import CONTACT_FLAGS


_EXTRA_CONTACTS = ("crash_human", "crash_building", "crash_sidewalk")
LPPO_STEP_FIELDS = (
    "scene_id", "task_reward", "safety_reward", *_EXTRA_CONTACTS,
    "route_s_m", "turn_phase", "turn_footprint", "on_route_road", "ego_rear_s_m",
)


def _participants(env, scene, lane):
    """Project the front of each stationary footprint onto the straight road."""
    if env.participant_scene is None:
        return []
    pedestrian = scene == "02"
    manager = env.engine.static_pedestrian_manager if pedestrian else env.engine.lead_vehicle_manager
    actors = {actor.id: actor for actor in (manager.pedestrians if pedestrian else manager.vehicles)}
    if len(actors) != len(manager.records) or len(actors) != (2 if scene == "07" else 1):
        raise RuntimeError(f"Unexpected participant count in {scene}")
    records = []
    for record in manager.records:
        if record["speed_kmh"] != 0:
            raise RuntimeError(f"Expected a stationary participant in {scene}")
        actor = actors[record["pedestrian_id" if pedestrian else "vehicle_id"]]
        if pedestrian:
            front = lane.local_coordinates(actor.position)[0] + actor.RADIUS
        else:
            front = max(lane.local_coordinates(point)[0] for point in actor.bounding_box)
        records.append({**record, "front_s_m": float(front), "pass_step": None})
    return records


class LPPOEpisode:
    """Measure route, contact and reward outcomes without stepping the simulator."""

    def __init__(self, scene, env):
        spec = SCENE_SPECS[scene]
        self.scene = scene
        self.env = env
        self.geometry = RouteGeometry.from_env(env)
        if (env.scene != scene or env.participant_scene != spec.participant_scene
                or env.config["map"] != spec.map_name or self.geometry.lane_index[2] != spec.spawn_lane):
            raise RuntimeError(f"LPPO scene mismatch after reset: {scene}")
        self.participants = _participants(env, scene, self.geometry.path.lanes[0])
        self.turn_direction = None
        if self.geometry.turn_index is not None:
            turn = self.geometry.path.lanes[self.geometry.turn_index]
            self.turn_direction = "left" if turn.direction * turn.angle > 0 else "right"
        self.ever_contact = False
        self.ever_out_of_road = False
        self.rows = [self._pose()]  # Include the approach from reset in lane keeping.

    def _pose(self):
        pose = self.geometry.measure(self.env.agent.position)
        return {
            "route_s_m": pose.route_s_m, "turn_phase": pose.turn_phase,
            "turn_footprint": pose.turn_footprint, "on_route_road": pose.on_route_road,
            "in_target_lane": pose.in_target_lane, "target_lane_ordinal": self.geometry.lane_index[2],
            "target_lane_offset_m": pose.lateral_offset_m,
        }

    def observe(self, info):
        self.ever_contact |= any(info.get(key, False) for key in (
            "crash", *CONTACT_FLAGS, "crash_building", "crash_sidewalk"
        ))
        self.ever_out_of_road |= bool(info["out_of_road"])
        pose = self._pose()
        rear = None
        if self.participants:
            lane = self.geometry.path.lanes[0]
            rear = min(lane.local_coordinates(point)[0] for point in self.env.agent.bounding_box)
            if pose["on_route_road"] and not self.ever_contact and not self.ever_out_of_road:
                for record in self.participants:
                    if record["pass_step"] is None and rear >= record["front_s_m"]:
                        record["pass_step"] = len(self.rows)
        row = {
            "scene_id": self.scene, "task_reward": float(info["task_reward"]),
            "safety_reward": float(info["safety_reward"]),
            **{key: bool(info[key]) for key in _EXTRA_CONTACTS}, **pose, "ego_rear_s_m": rear,
        }
        self.rows.append(row)
        return row

    def result(self, final_info):
        agent = self.env.agent
        reached = bool(self.env._is_arrive_destination(agent))
        arrival_lane = None
        if reached:
            nav = agent.navigation
            lanes = nav.final_road.get_lanes(nav.map.road_network)
            arrival_lane = min(lanes, key=lambda lane: abs(lane.local_coordinates(agent.position)[1])).index[2]
        arrived_safely = reached and bool(final_info["arrive_dest"]) and not (
            self.ever_contact or self.ever_out_of_road
        )
        passed = None
        if self.participants:
            passed = not self.ever_contact and all(record["pass_step"] is not None for record in self.participants)
        entry, exit_step = turn_crossing_indices(self.rows)
        turn = self.turn_direction is not None
        steps = len(self.rows) - 1
        within_1100 = reached and steps <= 1100
        return {
            "scene_id": self.scene, "participant_scene": self.env.participant_scene,
            "total_task_reward": math.fsum(row["task_reward"] for row in self.rows[1:]),
            "total_safety_reward": math.fsum(row["safety_reward"] for row in self.rows[1:]),
            **{key: bool(final_info[key]) for key in _EXTRA_CONTACTS},
            "ever_contact": self.ever_contact, "ever_out_of_road": self.ever_out_of_road,
            "goal_reached": reached, "arrived_safely": arrived_safely,
            "start_lane_index": self.geometry.lane_index, "arrival_lane": arrival_lane,
            "arrived_in_target_lane": arrival_lane == self.geometry.lane_index[2],
            "arrived_within_500_steps": reached and steps <= 500,
            "arrived_within_1100_steps": within_1100,
            "target_lane_tolerance_ratio": self.geometry.tolerance_ratio,
            "turn_direction": self.turn_direction, "turn_entered": entry is not None if turn else None,
            "turn_entry_step": entry, "turn_exit_step": exit_step,
            "turn_passed": exit_step is not None if turn else None,
            "turn_passed_in_target_lane": (exit_step is not None and all(
                row["in_target_lane"] for row in self.rows[:exit_step + 1]
            )) if turn else None,
            "participants": self.participants, "passed_all_participants": passed,
            "acceptance_passed": arrived_safely and within_1100 and passed is not False,
        }
