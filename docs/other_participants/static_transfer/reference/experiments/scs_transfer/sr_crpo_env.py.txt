"""SafeMetaDrive for the three fixed static scenes in the SR-CRPO experiment."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

from metadrive.engine.engine_utils import engine_initialized, get_global_config, initialize_global_config
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv

from lead_vehicle_env import LeadVehicleManager

from .environment import _ExperimentEnv, _box_description, _json_config
from .policy_a_evaluate import evaluate_policy_a
from .static_pedestrian import STATIC_PEDESTRIAN_CONFIG, StaticPedestrianManager


SCENES = ("01", "02", "07")


class _StaticSafeEnv(SafeMetaDriveEnv):
    # Only the evaluation wrapper reads these labels. No lookahead or speed profile is installed.
    evaluation_label = "SR-CRPO"
    progress_reward_mode = "current_lane"
    speed_reward_mode = "metadrive"
    roach_speed_profile = None

    def __init__(self, scene: str):
        if scene not in SCENES:
            raise ValueError(f"Unsupported static scene: {scene!r}")
        self.participant_scene = scene
        super().__init__({
            "map": "S", "start_seed": 0, "num_scenarios": 1, "random_spawn_lane_index": False,
            "traffic_density": 0.0, "accident_prob": 0.0, "log_level": 50,
            "vehicle_config": {"spawn_velocity": [0.0, 0.0], "spawn_velocity_car_frame": True},
            # SRPL Appendix A.4 describes lane keeping in addition to route progress and speed.
            "use_lateral_reward": True,
        })

    def _post_process_config(self, config):
        config = super()._post_process_config(config)
        # As in trial D, set the lane count after MetaDrive expands the block sequence.
        config["map_config"]["lane_num"] = 2
        config["random_lane_num"] = False
        if self.participant_scene == "02":
            config.update({"static_pedestrian": STATIC_PEDESTRIAN_CONFIG})
        else:
            count = 2 if self.participant_scene == "07" else 1
            config.update({"lead_vehicles": {
                "count": [count, count], "distance_m": [30, 30], "gap_m": [50, 50],
                "speed_kmh": [0, 0], "lane": "random" if count == 2 else "ego",
            }})
        return config

    def setup_engine(self):
        super().setup_engine()
        if self.participant_scene == "02":
            self.engine.register_manager("static_pedestrian_manager", StaticPedestrianManager())
        else:
            self.engine.register_manager("lead_vehicle_manager", LeadVehicleManager())

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError(f"Unsupported reset options: {sorted(options)}")
        # SB3 assigns worker-specific seeds. In MetaDrive the reset seed selects a map.
        if seed is not None:
            self.action_space.seed(seed)
            self.observation_space.seed(seed)
        observation, info = super().reset(seed=0)
        if info["env_seed"] != 0 or self.agent.speed_km_h != 0 or self.agent.lane_index[2] != 0:
            raise RuntimeError("Expected a stationary start on lane 0 of map seed 0")
        return observation, info

    def cost_function(self, vehicle_id):
        cost, info = super().cost_function(vehicle_id)
        vehicle = self.agents[vehicle_id]
        # SafeMetaDrive counts roads, vehicles and objects. Count any other impact once
        # as well, including a pedestrian even when the vehicle remains on the road.
        if not cost and (vehicle.crash_human or vehicle.crash_building or vehicle.crash_sidewalk):
            cost = 1.0
            self.episode_cost += cost
            info.update(cost=cost, total_cost=self.episode_cost)
        return cost, info


def make_env(scene: str) -> SafeMetaDriveEnv:
    """Return a single training environment with unmodified native observations and actions."""
    return _StaticSafeEnv(scene)


def env_description(scene: str) -> dict:
    """Resolve the exact training configuration without spawning a simulation."""
    if engine_initialized():
        raise RuntimeError("Resolve the SR-CRPO configuration before starting MetaDrive")
    previous = get_global_config()
    try:
        with closing(make_env(scene)) as env:
            config = env.config
            return {
                "map_name": config["map"], "scenario_seeds": [config["start_seed"]],
                "spawn_speed_kmh": 0, "participant_scene": scene, "horizon": config["horizon"],
                "cost": "1 per step with any collision or out_of_road, otherwise 0",
                "control_dt": config["physics_world_step_size"] * config["decision_repeat"],
                "physical_dt": config["physics_world_step_size"],
                "host": _json_config(config.get_serializable_dict()),
                "observation_space": _box_description(env.observation_space),
                "action_space": _box_description(env.action_space),
            }
    finally:
        initialize_global_config(previous)


def evaluate(model, scene: str, *, gif_path: Path | None = None) -> dict:
    """Measure the same deterministic drive that is optionally rendered to GIF."""
    with closing(make_env(scene)) as host:
        env = _ExperimentEnv(host, (0,), 0, target_speed_observation=False,
                             heading_reward_enabled=False, heading_weight=0.0)
        result = evaluate_policy_a(model, env, seed=0, gif_path=gif_path)
        result["total_cost"] = float(host.episode_cost)
    rows = result["step_trace"]
    for row in rows:
        row["cost"] = int(row["crash"] or row["out_of_road"])
    if sum(row["cost"] for row in rows[1:]) != result["total_cost"]:
        raise RuntimeError("Evaluation flags and simulator cost differ")
    # The shared evaluator tracks participant contacts. Also reject building/sidewalk hits.
    for key in ("crash_building", "crash_sidewalk"):
        result[key] = any(row[key] for row in rows[1:])
    if result["crash_building"] or result["crash_sidewalk"]:
        result.update(ever_contact=True, success=False, acceptance_passed=False)
    return result
