"""Fixed MetaDrive scenes for LPPO training and standard single-scene evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math

import gymnasium as gym
from metadrive.constants import DEFAULT_AGENT
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv
from metadrive.manager.pg_map_manager import PGMapManager
from metadrive.obs.state_obs import LidarStateObservation
import numpy as np

from lead_vehicle_env import LeadVehicleManager

from .static_pedestrian import STATIC_PEDESTRIAN_CONFIG, StaticPedestrianManager


@dataclass(frozen=True)
class Scene:
    map_name: str
    map_seed: int
    lane_count: int
    spawn_lane: int
    participant_scene: str | None = None


SCENE_SPECS = {
    **{scene: Scene("S", 0, 2, 0, scene) for scene in ("01", "02", "07")},
    **{f"C-{seed}": Scene("C", seed, 3, 0) for seed in (1, 5, 10)},
    "X-R": Scene("X", 0, 3, 2),
    "X-L": Scene("X", 5, 3, 0),
}
SCENES = tuple(SCENE_SPECS)
GROUPS = {"A": SCENES[:3], "B": SCENES[3:6], "C": SCENES[6:], "D": SCENES}
MAP_SEEDS = {scene: spec.map_seed for scene, spec in SCENE_SPECS.items()}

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


class _LPPOFeatures:
    """Shared observation, termination rules and objectives for both LPPO experiments."""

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
        if options:
            raise ValueError(f"Unsupported reset options: {sorted(options)}")
        obs, info = super().reset(seed=seed)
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


class _BlockMaps(PGMapManager):
    """Keep MetaDrive's seed-indexed cache separate for each block type."""

    def __init__(self):
        super().__init__()
        self._by_block = {}

    def reset(self):
        # S and X share seed 0, and C and X share seed 5.
        block = self.global_config["map"]
        if block not in self._by_block:
            self._by_block[block] = dict.fromkeys(self.maps)
        self.maps = self._by_block[block]
        super().reset()

    def clear_stored_maps(self):
        for cache in self._by_block.values():
            self.maps = cache
            super().clear_stored_maps()
        self._by_block.clear()


class _Vehicles(LeadVehicleManager):
    def after_reset(self):
        if "lead_vehicles" in self.global_config:
            super().after_reset()


class _Pedestrians(StaticPedestrianManager):
    def after_reset(self):
        if "static_pedestrian" in self.global_config:
            super().after_reset()


class _SceneEnv(_LPPOFeatures, SafeMetaDriveEnv):
    def __init__(self, scenes: tuple[str, ...]):
        self.scenes = scenes
        self.scene = scenes[0]
        seeds = [MAP_SEEDS[scene] for scene in scenes]
        # MetaDrive needs a contiguous range even though we select only fixed seeds.
        super().__init__({
            "map": SCENE_SPECS[self.scene].map_name, "start_seed": min(seeds),
            "num_scenarios": max(seeds) - min(seeds) + 1, "random_spawn_lane_index": False,
            "random_lane_num": False, "traffic_density": 0.0, "accident_prob": 0.0, "log_level": 50,
            "vehicle_config": {"spawn_velocity": [0.0, 0.0], "spawn_velocity_car_frame": True},
            "use_lateral_reward": True,
        })

    def _post_process_config(self, config):
        config = super()._post_process_config(config)
        self._configure_scene(config)
        return config

    def _configure_scene(self, config):
        spec = SCENE_SPECS[self.scene]
        self.participant_scene = spec.participant_scene
        config["map"] = config["map_config"]["config"] = spec.map_name
        config["map_config"]["lane_num"] = spec.lane_count
        agent = config["agent_configs"][DEFAULT_AGENT]
        start, end, _ = agent["spawn_lane_index"]
        agent["spawn_lane_index"] = (start, end, spec.spawn_lane)
        config.remove_keys(("lead_vehicles", "static_pedestrian"))
        if self.scene == "02":
            config.update({"static_pedestrian": STATIC_PEDESTRIAN_CONFIG})
        elif self.scene in ("01", "07"):
            count = 2 if self.scene == "07" else 1
            config.update({"lead_vehicles": {
                "count": [count, count], "distance_m": [30, 30], "gap_m": [50, 50],
                "speed_kmh": [0, 0], "lane": "random" if count == 2 else "ego",
            }})

    def setup_engine(self):
        super().setup_engine()
        if len({SCENE_SPECS[scene].map_name for scene in self.scenes}) > 1:
            self.engine.update_manager("map_manager", _BlockMaps())
        # Always run before_reset to clear old actors, but spawn only for the active scene.
        if "01" in self.scenes or "07" in self.scenes:
            self.engine.register_manager("lead_vehicle_manager", _Vehicles())
        if "02" in self.scenes:
            self.engine.register_manager("static_pedestrian_manager", _Pedestrians())

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.action_space.seed(seed)
            self.observation_space.seed(seed)
        spec = SCENE_SPECS[self.scene]
        obs, info = super().reset(seed=spec.map_seed, options=options)
        if (info["env_seed"] != spec.map_seed or self.agent.speed_km_h != 0
                or self.agent.lane_index[2] != spec.spawn_lane):
            raise RuntimeError(f"Unexpected initial state in LPPO scene {self.scene}")
        return obs, info

    def cost_function(self, vehicle_id):
        # Match the original static environment for contacts omitted by SafeMetaDrive.
        cost, info = super().cost_function(vehicle_id)
        vehicle = self.agents[vehicle_id]
        if not cost and (vehicle.crash_human or vehicle.crash_building or vehicle.crash_sidewalk):
            cost = 1.0
            self.episode_cost += cost
            info.update(cost=cost, total_cost=self.episode_cost)
        return cost, info


class _TrainingEnv(_SceneEnv):
    def __init__(self, group: str):
        self.scene_steps = dict.fromkeys(GROUPS[group], 0)
        self.reward_space = gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32)
        super().__init__(GROUPS[group])

    def reset(self, *, seed=None, options=None):
        # Dict insertion order breaks ties in GROUPS order.
        self.scene = min(self.scene_steps, key=self.scene_steps.__getitem__)
        self._configure_scene(self.config)
        return super().reset(seed=seed, options=options)

    def step(self, action):
        obs, task, terminated, truncated, info = super().step(action)
        self.scene_steps[self.scene] += 1
        reward = np.array([info["safety_reward"], task], dtype=np.float32)
        return obs, reward, terminated, truncated, info


def make_scene(scene: str) -> SafeMetaDriveEnv:
    """Return a fixed raw environment with scalar task reward and both objectives in info."""
    if scene not in SCENE_SPECS:
        raise ValueError(f"Unsupported LPPO scene: {scene!r}")
    return _SceneEnv((scene,))


def make_training_env(group: str) -> _TrainingEnv:
    """Balance transitions at episode boundaries and return [safety, task] rewards."""
    if group not in GROUPS:
        raise ValueError(f"Unsupported LPPO training group: {group!r}")
    return _TrainingEnv(group)
