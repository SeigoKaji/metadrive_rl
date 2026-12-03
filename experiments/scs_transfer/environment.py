"""Shared environment and reward accounting for the SCS, SXS, and X experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
import math
import os
from pathlib import Path

import gymnasium as gym
from metadrive.constants import DEFAULT_AGENT

from configs.experiment_config import load_experiment_config, validate_scenario_seeds
from lookahead_learning.adapter import wrap_lookahead_env
from lookahead_learning.checkpoint import route_points_spec
from project_paths import PROJECT_ROOT
from start_lane_env import StartLaneMetaDriveEnv


BASE_PROFILE = (PROJECT_ROOT / Path(os.environ.get(
    "SCS_TRANSFER_PROFILE", "lookahead_learning/examples/time_prediction_acceleration_lateral.toml",
))).resolve()
MAX_SPEED_KMH = 60.0
REWARD_KEYS = ("progress", "speed", "lateral_accel", "prediction", "terminal")
X_RIGHT_TURN_SEEDS = frozenset({0, 2, 7})
X_TURN_SEEDS = X_RIGHT_TURN_SEEDS | {5}


@lru_cache(maxsize=1)
def base_selection():
    return load_experiment_config(BASE_PROFILE, allow_continuous_actions=True)


def _environment_config(map_name: str, seeds: tuple[int, ...], speed_kmh: float):
    if map_name not in {"SCS", "SXS", "X"}:
        raise ValueError(f"unsupported experimental map: {map_name}")
    if speed_kmh not in {0.0, 30.0}:
        raise ValueError(f"unsupported experimental spawn speed: {speed_kmh}")
    if len(seeds) > 1 and (map_name != "SCS" or set(seeds) != {1, 5, 10}):
        raise ValueError("multi-map training uses exactly SCS seeds 1, 5 and 10")
    if map_name == "X" and not 0 <= seeds[0] <= 10:
        raise ValueError("X uses the verified road seeds 0 through 10")
    config = dict(base_selection().profile.train_env_config)
    config.update(
        map=map_name,
        start_seed=min(seeds),
        num_scenarios=max(seeds) - min(seeds) + 1,
        # Preserve return-mode termination and disable its dense lane-shaping terms.
        start_lane_center_coef=0.0,
        start_lane_wrong_coef=0.0,
        low_speed_penalty_rate=0.0,
        timeout_penalty=0.0,
        target_lane_progress_only=False,
    )
    config["vehicle_config"] = {
        **config.get("vehicle_config", {}),
        "max_speed_km_h": MAX_SPEED_KMH,
        "spawn_velocity": [speed_kmh / 3.6, 0.0],
        "spawn_velocity_car_frame": True,
    }
    return config


def speed_reward(speed_kmh: float, max_speed_kmh: float, weight: float, road_sign: int) -> float:
    return weight * (min(speed_kmh, max_speed_kmh) / max_speed_kmh) * road_sign


class _MeasuredHost(StartLaneMetaDriveEnv):
    """Keep the host reward and termination branches and apply the 60 km/h cap."""

    @classmethod
    def default_config(cls):
        config = super().default_config()
        # MetaDrive's closed environment schema omits the vehicle dynamics key.
        config["vehicle_config"].update({"max_speed_km_h": MAX_SPEED_KMH})
        return config

    def _post_process_config(self, config):
        if config["map"] == "X":
            config["random_spawn_lane_index"] = False
            agent_config = config["agent_configs"][DEFAULT_AGENT]
            start, end, _ = agent_config["spawn_lane_index"]
            # These seeds select the right-turn exit with default navigation.
            lane = 2 if config["start_seed"] in X_RIGHT_TURN_SEEDS else 0
            agent_config["spawn_lane_index"] = (start, end, lane)
        return super()._post_process_config(config)

    def reward_function(self, vehicle_id: str):
        base, info = super().reward_function(vehicle_id)
        vehicle = self.agents[vehicle_id]
        navigation = vehicle.navigation
        road_sign = 1
        if vehicle.lane not in navigation.current_ref_lanes and navigation.current_road.is_negative_road():
            road_sign = -1
        speed = vehicle.speed_km_h
        speed_limit = vehicle.max_speed_km_h
        weight = self.config["speed_reward"]
        original_speed_reward = weight * (speed / speed_limit) * road_sign
        capped_speed_reward = speed_reward(speed, speed_limit, weight, road_sign)
        progress = info["step_reward"] - original_speed_reward
        info["step_reward"] = progress + capped_speed_reward
        if not self._is_post_step(vehicle_id):
            info["scs_transfer_host"] = dict.fromkeys(("progress", "speed", "terminal"), 0.0)
            return base, info

        # Explicit branch checks also identify replacements numerically equal to dense reward.
        terminal_override = (
            self._has_upstream_terminal_failure(vehicle)
            or info["wrong_lane_arrival"]
            or info["start_lane_departure"]
            or self._is_arrive_destination(vehicle)
            or self._is_out_of_road(vehicle)
            or vehicle.crash_vehicle
            or vehicle.crash_object
            or vehicle.crash_sidewalk
        )
        if terminal_override:
            # Building/human failure can clamp a dense scalar to zero. Apply the
            # same clamp to the capped scalar when the stock host had no replacement.
            if (
                self._has_upstream_terminal_failure(vehicle)
                and self._upstream_terminal_reward(vehicle) is None
                and not self._is_arrive_destination(vehicle)
                and not self._is_out_of_road(vehicle)
                and not (vehicle.crash_vehicle or vehicle.crash_object or vehicle.crash_sidewalk)
            ):
                base = min(info["step_reward"], 0.0)
            info["scs_transfer_host"] = {"progress": 0.0, "speed": 0.0, "terminal": base}
        else:
            # Controlled ablations disable all host terms other than these two.
            # Check the parent response to catch extra shaping or an upstream change.
            original_dense = progress + original_speed_reward
            if not math.isclose(base, original_dense, abs_tol=1e-10):
                raise RuntimeError(f"unexpected host shaping: {base} vs {original_dense}")
            base = info["step_reward"]
            info["scs_transfer_host"] = {
                "progress": progress,
                "speed": capped_speed_reward,
                "terminal": 0.0,
            }
        return base, info


class _ExperimentEnv(gym.Wrapper):
    """Assign maps independently of SB3 RNGs and expose effective reward terms."""

    def __init__(self, env, seeds: tuple[int, ...], rank: int):
        super().__init__(env)
        self.scenario_seeds = seeds[rank % len(seeds):] + seeds[:rank % len(seeds)]
        self.scenario_reset_counts = dict.fromkeys(seeds, 0)
        self.scenario_episode_counts = dict.fromkeys(seeds, 0)
        self.scenario_step_counts = dict.fromkeys(seeds, 0)
        self.geometry = None
        self._scenario_seed = None
        self._compact_training_info = False

    def set_compact_training_info(self, enabled: bool):
        self._compact_training_info = enabled

    def restore_scenario_step_counts(self, counts: dict[int, int]):
        if self._scenario_seed is not None:
            raise RuntimeError("restore the scenario counts before the first reset")
        if set(counts) != set(self.scenario_seeds) or any(
            type(count) is not int or count < 0 for count in counts.values()
        ):
            raise ValueError(f"invalid transition counts for {self.scenario_seeds}: {counts}")
        self.scenario_step_counts.update(counts)

    def seed_usage(self):
        return {
            "resets": dict(self.scenario_reset_counts),
            "episodes": dict(self.scenario_episode_counts),
            "steps": dict(self.scenario_step_counts),
        }

    def reset(self, *, seed=None, options=None):
        from .geometry import RouteGeometry

        if options:
            raise ValueError(f"unsupported reset options: {sorted(options)}")
        if seed is not None:
            self.action_space.seed(seed)
            self.observation_space.seed(seed)
        scenario = min(self.scenario_seeds, key=self.scenario_step_counts.__getitem__)
        observation, info = self.env.reset(seed=scenario)
        actual = int(self.unwrapped.current_seed)
        if actual != scenario or int(info["env_seed"]) != scenario:
            raise RuntimeError(f"requested map seed {scenario}, got {actual}")
        self._scenario_seed = actual
        self.scenario_reset_counts[actual] += 1
        self.geometry = RouteGeometry.from_env(self, reference_path=self.env.reference_path)
        self._add_measurements(info, 0.0)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        actual = int(info["env_seed"])
        if actual != self._scenario_seed or actual not in self.scenario_step_counts:
            raise RuntimeError(f"unexpected map seed during transition: {actual}")
        self.scenario_step_counts[actual] += 1
        self.scenario_episode_counts[actual] += int(terminated or truncated)
        self._add_measurements(info, reward)
        if self._compact_training_info:
            del info["lookahead_learning"]
        return observation, reward, terminated, truncated, info

    def _add_measurements(self, info: dict, reward: float):
        lookahead = info["lookahead_learning"]
        dt = lookahead["dt_seconds"]
        vehicle = self.unwrapped.agent
        state = lookahead["state_after"]
        before = lookahead["state_before"]
        position = state["position_xy"]
        speed = state["speed_m_s"]
        previous_speed = speed if before is None else before["speed_m_s"]
        measured_lateral = None
        if before is not None:
            heading = state["heading_theta"]
            vx, vy = vehicle.velocity - vehicle.last_velocity
            measured_lateral = float((-math.sin(heading) * vx + math.cos(heading) * vy) / dt)
        measurement = self.geometry.measure(position)
        lateral_accel = lookahead["lateral_accel"]
        prediction = lookahead["prediction"]
        terms = {
            **info["scs_transfer_host"],
            "lateral_accel": lookahead["r_lateral_accel"],
            "prediction": lookahead["r_prediction"],
        }
        total = math.fsum(terms.values())
        if not math.isclose(total, reward, rel_tol=1e-8, abs_tol=1e-8) or lookahead["r_pp"] != 0.0:
            raise RuntimeError(f"five effective rewards do not reconcile: {terms} vs {reward}")
        info["scs_transfer"] = {
            "speed_kmh": speed * 3.6,
            "previous_speed_kmh": previous_speed * 3.6,
            "acceleration_mps2": (speed - previous_speed) / dt,
            "measured_lateral_accel_mps2": measured_lateral,
            "required_lateral_accel_mps2": lateral_accel["required_lateral_accel_mps2"],
            "prediction_error_m": prediction["error_m"],
            "reference_s_m": measurement.route_s_m,
            "lateral_offset_m": measurement.lateral_offset_m,
            "in_target_lane": measurement.in_target_lane,
            "on_route_road": measurement.on_route_road,
            "turn_region": "turn" if measurement.turn_phase == "in" else measurement.turn_phase,
            "turn_footprint": measurement.turn_footprint,
            "intersection_footprint": measurement.intersection_footprint,
            "turn_start_s_m": self.geometry.turn_start_m,
            "turn_end_s_m": self.geometry.turn_end_m,
            "rewards": terms,
        }


def make_env(map_name: str, seeds: Sequence[int], speed_kmh: float, rank: int = 0):
    """Return a single Gymnasium environment using only the supplied exact map seeds."""
    if rank < 0:
        raise ValueError("rank must be non-negative")
    seeds = tuple(validate_scenario_seeds(list(seeds)))
    config = _environment_config(map_name, seeds, speed_kmh)
    if map_name == "X" and seeds[0] not in X_TURN_SEEDS:
        raise ValueError(
            f"X seed {seeds[0]} selects a straight route, which is available in the preview. "
            "Use road seed 0, 2, 5, or 7 for a turn experiment."
        )
    host = _MeasuredHost(config)
    try:
        lookahead = wrap_lookahead_env(host, **base_selection().profile.lookahead_config)
        return _ExperimentEnv(lookahead, seeds, rank)
    except Exception:
        host.close()
        raise


def _json_config(value):
    if isinstance(value, Mapping):
        return {str(key): _json_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_config(item) for item in value]
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    return value


def _box_description(space: gym.spaces.Box) -> dict:
    return {
        "type": type(space).__name__, "shape": list(space.shape), "dtype": str(space.dtype),
        "low": space.low.tolist(), "high": space.high.tolist(),
    }


def env_description(map_name: str, seeds: Sequence[int], speed_kmh: float) -> dict:
    """Serialize resolved host and wrapper settings without starting the physics engine."""
    env = make_env(map_name, seeds, speed_kmh)
    try:
        config = env.unwrapped.config
        obs = env.observation_space
        action = env.action_space
        lookahead = dict(base_selection().profile.lookahead_config)
        return {
            "source": base_selection().source_metadata(),
            "map_name": map_name,
            "scenario_seeds": list(seeds),
            "spawn_speed_kmh": speed_kmh,
            "control_dt": config["physics_world_step_size"] * config["decision_repeat"],
            "physical_dt": config["physics_world_step_size"],
            "lookahead": lookahead,
            **({"route_points": route_points_spec()} if lookahead.get("route_points_enabled") else {}),
            "host": _json_config(config.get_serializable_dict()),
            "observation_space": _box_description(obs),
            "action_space": (_box_description(action) if isinstance(action, gym.spaces.Box)
                             else {"type": type(action).__name__, "n": int(action.n)}),
            "vec_observation_normalization": False,
            "vec_reward_normalization": False,
        }
    finally:
        env.close()
