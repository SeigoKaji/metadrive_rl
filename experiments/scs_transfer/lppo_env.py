"""Two-objective MetaDrive adaptation of Mayoral-Macau et al. (2025), §5.1."""

from __future__ import annotations

from contextlib import closing
import math
from pathlib import Path

import gymnasium as gym
from metadrive.engine.engine_utils import engine_initialized, get_global_config, initialize_global_config

from .environment import _ExperimentEnv, _box_description, _json_config
from .lppo_scenes import HORIZON, MAX_SPEED_KMH, SIDE_RAYS, _LPPOFeatures, _LPPOObservation
from .policy_a_evaluate import evaluate_policy_a
from .sr_crpo_env import _StaticSafeEnv


class _LPPOEnv(_LPPOFeatures, _StaticSafeEnv):
    """Original three-scene LPPO environment."""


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
