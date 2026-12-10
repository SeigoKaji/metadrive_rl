"""Measure encounters with stationary participants during training rollouts."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from .policy_a_evaluate import _StaticParticipants, _can_record_pass, _observe_physics_ticks


APPROACH_DISTANCE_M = 10.0
PARTICIPANT_EPISODE_FIELDS = (
    "approached_participant_10m", "minimum_clearance_m", "passed_all_participants",
    "maximum_route_progress_m", "clearance_physics_ticks", "crash_vehicle",
    "crash_human", "out_of_road", "participants",
)


class ParticipantTrainingMetrics(gym.Wrapper):
    """Attach an episode summary before the vector worker resets the environment."""

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        raw = self.unwrapped
        pedestrian = raw.participant_scene == "02"
        manager = raw.engine.static_pedestrian_manager if pedestrian else raw.engine.lead_vehicle_manager
        self._footprints = _StaticParticipants(manager, self.env.geometry, pedestrian=pedestrian)
        self._records = [dict(record, approach_step=None, pass_step=None) for record in self._footprints.records]
        self._clearances = self._footprints.clearances(raw.agent.bounding_box)
        self._physics_ticks = 0
        self._step = 0
        self._spawn_s = self._max_s = info["scs_transfer"]["reference_s_m"]
        self._record_positions(info)
        return observation, info

    def _observe_tick(self):
        clearances = self._footprints.clearances(self.unwrapped.agent.bounding_box)
        self._clearances = [min(old, new) for old, new in zip(self._clearances, clearances, strict=True)]
        self._physics_ticks += 1

    def _record_positions(self, info):
        measured = info["scs_transfer"]
        self._max_s = max(self._max_s, measured["reference_s_m"])
        rear, front = self._footprints.longitudinal_extents(np.asarray(self.unwrapped.agent.bounding_box))
        can_pass = self._step > 0 and _can_record_pass(measured["on_route_road"], info)
        for record in self._records:
            if record["approach_step"] is None and record["rear_s_m"] - front <= APPROACH_DISTANCE_M:
                record["approach_step"] = self._step
            if can_pass and record["pass_step"] is None and rear >= record["front_s_m"]:
                record["pass_step"] = self._step

    def step(self, action):
        with _observe_physics_ticks(self.unwrapped.engine, self._observe_tick):
            observation, reward, terminated, truncated, info = self.env.step(action)
        self._step += 1
        self._record_positions(info)
        if terminated or truncated:
            # MetaDrive flags the participant type. In 07, it does not say which
            # stopped vehicle caused the flag. The per-participant fields retain
            # physical samples; a contact sets the overall clearance to zero.
            contact = bool(info.get(self._footprints.contact_flag, False))
            for record, clearance in zip(self._records, self._clearances, strict=True):
                record["minimum_physics_sampled_clearance_m"] = clearance
            info["training_participant_metrics"] = {
                "approached_participant_10m": any(record["approach_step"] is not None for record in self._records),
                "minimum_clearance_m": 0.0 if contact else min(self._clearances),
                "passed_all_participants": all(record["pass_step"] is not None for record in self._records),
                "maximum_route_progress_m": self._max_s - self._spawn_s,
                "clearance_physics_ticks": self._physics_ticks,
                "crash_vehicle": bool(info.get("crash_vehicle", False)),
                "crash_human": bool(info.get("crash_human", False)),
                "out_of_road": bool(info.get("out_of_road", False)),
                "participants": self._records,
            }
        return observation, reward, terminated, truncated, info
