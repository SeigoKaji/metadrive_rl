"""Two-objective MetaDrive adaptation of Mayoral-Macau et al. (2025), §5.1."""

from __future__ import annotations

from contextlib import closing
import math
from pathlib import Path

import gymnasium as gym
from metadrive.engine.engine_utils import engine_initialized, get_global_config, initialize_global_config
from metadrive.obs.state_obs import LidarStateObservation
import numpy as np

from .environment import _ExperimentEnv, _box_description, _json_config
from .policy_a_evaluate import evaluate_policy_a
from .sr_crpo_env import _StaticSafeEnv


HORIZON = 1100
MAX_SPEED_KMH = 80.0
SIDE_RAYS = 40


class _LPPOObservation(LidarStateObservation):
    """Keep native lidar and navigation, and expose six ego features."""

    @property
    def observation_space(self):
        return gym.spaces.Box(0, 1, shape=(296,), dtype=np.float32)

    def state_observe(self, vehicle):
        # With 40 side rays MetaDrive emits 40 + 7 ego + 10 navigation values.
        # Replace the previous action pair by both boundary distances using
        # StateObservation's normalization, and omit the extra lane offset.
        state = super().state_observe(vehicle)
        heading, speed, steering, _, _, yaw, _ = state[SIDE_RAYS:-10]
        road = self.engine.current_map
        scale = (road.MAX_LANE_NUM + 1) * road.MAX_LANE_WIDTH
        left = min(1, max(0, vehicle.dist_to_left_side / scale))
        right = min(1, max(0, vehicle.dist_to_right_side / scale))
        ego = (heading, speed, steering, left, right, yaw)
        return np.concatenate((state[:SIDE_RAYS], ego, state[-10:]))


class _LPPOEnv(_StaticSafeEnv):
    evaluation_label = "LPPO"

    def _post_process_config(self, config):
        # Apply these before MetaDrive copies vehicle_config into agent_configs.
        config.update({
            "horizon": HORIZON,
            "crash_vehicle_done": True, "crash_object_done": True, "crash_human_done": True,
            "out_of_road_done": True, "agent_observation": _LPPOObservation,
        })
        config["vehicle_config"]["side_detector"]["num_lasers"] = SIDE_RAYS
        config["vehicle_config"]["lidar"]["distance"] = 70
        return super()._post_process_config(config)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        if self.agent.max_speed_km_h != MAX_SPEED_KMH or obs.shape != self.observation_space.shape:
            raise RuntimeError("Unexpected vehicle speed limit or LPPO observation shape")
        return obs, info

    def reward_function(self, vehicle_id):
        vehicle = self.agents[vehicle_id]
        step = self.episode_lengths[vehicle_id]
        nav = vehicle.navigation
        width = nav.get_current_lane_width()
        speed = vehicle.speed_km_h
        position = vehicle.position
        # NodeNetworkNavigation uses the midpoint of the current road's end.
        # Measure both poses against the same target, including at road changes.
        checkpoint = nav.get_checkpoints()[0]
        progress = math.dist(vehicle.last_position, checkpoint) - math.dist(position, checkpoint)
        task = 0.2 * speed / MAX_SPEED_KMH + 0.3 * progress
        if self._is_arrive_destination(vehicle):
            task += 300 * (1 - 0.9 * step / HORIZON)

        if (vehicle.crash_vehicle or vehicle.crash_object or vehicle.crash_human or vehicle.crash_building
                or vehicle.crash_sidewalk or self._is_out_of_road(vehicle)):
            safety = -2000.0
        else:
            _, lateral = vehicle.lane.local_coordinates(position)
            center = max(0.0, 1 - 2 * abs(lateral) / width)
            right = center if vehicle.lane_index[2] == nav.get_current_lane_num() - 1 else 0.0
            safety = 0.125 * center + 0.5 * right - 0.7 * max(0.0, 1 - speed / 20)
        # Gymnasium's scalar reward is task only. LPPO consumes both info fields.
        return float(task), {
            "task_reward": float(task), "safety_reward": float(safety),
            "step_reward": float(task), "route_completion": nav.route_completion,
        }


def make_env(scene: str) -> gym.Env:
    return _LPPOEnv(scene)


def env_description(scene: str) -> dict:
    """Resolve simulator settings without affecting an existing global configuration."""
    if engine_initialized():
        raise RuntimeError("Resolve the LPPO configuration before starting MetaDrive")
    previous = get_global_config()
    try:
        with closing(make_env(scene)) as env:
            config = env.config
            return {
                "map_name": config["map"], "scenario_seeds": [config["start_seed"]],
                "spawn_speed_kmh": 0, "participant_scene": scene, "horizon": config["horizon"],
                "vehicle_max_speed_kmh": MAX_SPEED_KMH,
                "control_dt": config["physics_world_step_size"] * config["decision_repeat"],
                "physical_dt": config["physics_world_step_size"],
                "host": _json_config(config.get_serializable_dict()),
                "observation_space": _box_description(env.observation_space),
                "action_space": _box_description(env.action_space),
                "observation_order": ["side_lidar_40", "heading", "speed", "steering",
                                      "distance_left", "distance_right", "yaw_rate", "navigation_10", "lidar_240"],
                "action_order": ["steering", "throttle_brake"],
                "reward": {
                    "gym_scalar": "task only. The LPPO update uses safety_reward and task_reward separately.",
                    "task": "0.2 * speed_kmh / 80 + 0.3 * distance_reduced_m + arrival * 300 * (1 - 0.9 * t / 1100)",
                    "safety": "(0.125 + 0.5 * rightmost_lane) * center - 0.7 * max(0, 1 - speed_kmh / 20)",
                    "failure": "Terminate on any collision or road departure and replace safety reward by -2000.",
                    "host_reward": "MetaDrive scalar reward settings are inactive.",
                },
                "paper_adaptations": [
                    "Fixed straight two-lane map S with the local static participants and common acceptance test.",
                    "The installed MetaDrive emits 297 values with 40 side rays. Use its default 50 m side range, "
                    "replace previous controls by boundary distances, omit lane offset and retain yaw rate.",
                    "Linear center factor max(0, 1 - 2 * abs(lateral_m) / lane_width_m) for both lane terms.",
                    "Use Euclidean distances of both poses to the post-step navigation checkpoint. "
                    "Add the arrival bonus to the dense task terms.",
                ],
            }
    finally:
        initialize_global_config(previous)


class _EvaluationEnv(_ExperimentEnv):
    def __init__(self, host):
        super().__init__(host, (0,), 0, target_speed_observation=False, heading_reward_enabled=False, heading_weight=0)
        self.safety_rewards = []

    def step(self, action):
        result = super().step(action)
        self.safety_rewards.append(result[-1]["safety_reward"])
        return result


def evaluate(model, scene: str, *, gif_path: Path | None = None) -> dict:
    """Reuse the common clearance, passing and arrival measurements on one drive."""
    with closing(make_env(scene)) as host:
        env = _EvaluationEnv(host)
        result = evaluate_policy_a(model, env, seed=0, gif_path=gif_path)
        result["total_cost"] = float(host.episode_cost)
    rows = result["step_trace"][1:]
    for row, safety in zip(rows, env.safety_rewards, strict=True):
        row.update(task_reward=row["reward"], safety_reward=safety, cost=int(row["crash"] or row["out_of_road"]))
    if sum(row["cost"] for row in rows) != result["total_cost"]:
        raise RuntimeError("Simulator cost disagrees with the evaluation trace")
    result.update(total_task_reward=result["total_reward"], total_safety_reward=math.fsum(env.safety_rewards))
    for key in ("crash_building", "crash_sidewalk"):
        result[key] = any(row[key] for row in rows)
    if result["crash_building"] or result["crash_sidewalk"]:
        result.update(ever_contact=True, success=False, acceptance_passed=False)
    return result
