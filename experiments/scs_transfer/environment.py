"""Shared environment and reward accounting for the road experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
import math
from numbers import Real
import os
from pathlib import Path
from typing import TYPE_CHECKING

import gymnasium as gym
from metadrive.constants import DEFAULT_AGENT
from metadrive.envs.metadrive_env import MetaDriveEnv
import numpy as np

from configs.experiment_config import load_experiment_config, validate_scenario_seeds
from lead_vehicle_env import LeadVehicleManager
from lookahead_learning.adapter import HostContractError, wrap_lookahead_env
from lookahead_learning.checkpoint import route_points_spec
from lookahead_learning.geometry import (
    ContinuousReferencePath, NonFiniteGeometryError, ROUTE_POINT_DISTANCES_M, angle_difference, project_to_path,
)
from project_paths import PROJECT_ROOT
from start_lane_env import StartLaneMetaDriveEnv, _lane_ordinal, start_lane_observation_values

from .geometry import STRAIGHT_MAPS
from .heading import heading_reward_config, predicted_heading_errors, resolve_heading_mode
from .roach_speed import RoachSpeedProfile
from .static_pedestrian import STATIC_PEDESTRIAN_CONFIG, StaticPedestrianManager

if TYPE_CHECKING:
    from lookahead_learning.geometry import PreviewPath

    from .geometry import RouteGeometry, RouteProjection


BASE_PROFILE = (PROJECT_ROOT / Path(os.environ.get(
    "SCS_TRANSFER_PROFILE", "lookahead_learning/examples/time_prediction_acceleration_lateral.toml",
))).resolve()
MAX_SPEED_KMH = 80.0
SPEED_REWARD_REFERENCE_KMH = 60.0
ASYMMETRIC_SPEED_REWARD_MODE = "roach_asymmetric"
ROACH_SPEED_REWARD_MODES = ("roach", ASYMMETRIC_SPEED_REWARD_MODE)
SPEED_REWARD_MODES = ("legacy", "metadrive", *ROACH_SPEED_REWARD_MODES)
PROGRESS_REWARD_MODES = ("current_lane", "target_route")
REWARD_KEYS = ("progress", "speed", "lateral_accel", "prediction", "terminal")
X_RIGHT_TURN_SEEDS = frozenset({0, 2, 7})
X_TURN_SEEDS = X_RIGHT_TURN_SEEDS | {5}


@lru_cache(maxsize=1)
def base_selection():
    return load_experiment_config(BASE_PROFILE, allow_continuous_actions=True)


def _environment_config(
    map_name: str,
    seeds: tuple[int, ...],
    speed_kmh: float,
    *,
    vehicle_max_speed_kmh: float = MAX_SPEED_KMH,
    start_lane_center_coef: float = 0.0,
):
    if map_name not in {"C", "SCS", "SXS", "X", *STRAIGHT_MAPS}:
        raise ValueError(f"unsupported experimental map: {map_name}")
    if speed_kmh not in {0.0, 30.0}:
        raise ValueError(f"unsupported experimental spawn speed: {speed_kmh}")
    if not math.isfinite(vehicle_max_speed_kmh) or vehicle_max_speed_kmh <= 0:
        raise ValueError(f"vehicle_max_speed_kmh must be positive and finite: {vehicle_max_speed_kmh}")
    if len(seeds) > 1 and (map_name != "SCS" or set(seeds) != {1, 5, 10}):
        raise ValueError("multi-map training uses exactly SCS seeds 1, 5 and 10")
    if map_name == "X" and not 0 <= seeds[0] <= 10:
        raise ValueError("X uses the verified road seeds 0 through 10")
    config = dict(base_selection().profile.train_env_config)
    config.update(
        map=map_name,
        start_seed=min(seeds),
        num_scenarios=max(seeds) - min(seeds) + 1,
        # Of the start-lane shaping terms, only the optional center penalty is used.
        start_lane_center_coef=start_lane_center_coef,
        start_lane_wrong_coef=0.0,
        low_speed_penalty_rate=0.0,
        timeout_penalty=0.0,
        target_lane_progress_only=False,
    )
    config["vehicle_config"] = {
        **config.get("vehicle_config", {}),
        "max_speed_km_h": vehicle_max_speed_kmh,
        "spawn_velocity": [speed_kmh / 3.6, 0.0],
        "spawn_velocity_car_frame": True,
    }
    return config


def speed_reward(speed_kmh: float, reward_reference_kmh: float, weight: float, road_sign: int) -> float:
    """Cap the speed contribution at the supplied reward reference speed."""
    return weight * (min(speed_kmh, reward_reference_kmh) / reward_reference_kmh) * road_sign


def target_route_progress_reward(
    delta_s_m: float, lateral_offset_m: float, lane_width_m: float, weight: float,
) -> tuple[float, float]:
    """Return the lateral factor and weighted progress for a route transition."""
    lateral_factor = max(0.0, 1.0 - 2.0 * abs(lateral_offset_m) / lane_width_m)
    forward = max(delta_s_m, 0.0) * lateral_factor
    return lateral_factor, weight * (forward + min(delta_s_m, 0.0))


def _heading_reward_details(
    path: PreviewPath,
    reference_s_m: float | None,
    ego_heading_rad: float,
    weight: float,
    skip_reason: str | None,
    *,
    prediction_lookahead: Mapping | None = None,
) -> dict:
    details = {
        "reference_s_m": reference_s_m if reference_s_m is not None and math.isfinite(reference_s_m) else None,
        "heading_ref_rad": None,
        "ego_heading_rad": ego_heading_rad if math.isfinite(ego_heading_rad) else None,
        "heading_error_rad": None,
        "weighted_reward": 0.0,
        "applied": False,
        "skip_reason": skip_reason,
    }
    preview_reason = None
    if prediction_lookahead is not None:
        prediction = prediction_lookahead["prediction"]
        preview_reason = prediction.get("preview_invalid_reason")
        details.update(mode="predicted", motion_model=prediction["motion_model"],
                       error_cap_rad=math.pi, mean_capped_error_rad=None, horizons=[])
    if skip_reason is not None:
        return details
    if not math.isfinite(ego_heading_rad):
        details["skip_reason"] = "nonfinite_ego_heading"
        return details
    if details["reference_s_m"] is None or preview_reason in ("ambiguous_projection", "projection_unavailable"):
        details["skip_reason"] = "invalid_projection"
        return details
    try:
        heading_ref_rad = path.heading_at(reference_s_m)
    except NonFiniteGeometryError:
        details["skip_reason"] = "nonfinite_reference_heading"
        return details
    except ValueError:
        details["skip_reason"] = "invalid_projection"
        return details
    if not math.isfinite(heading_ref_rad):
        details["skip_reason"] = "nonfinite_reference_heading"
        return details
    heading_error_rad = angle_difference(ego_heading_rad, heading_ref_rad)
    error = abs(heading_error_rad)
    if prediction_lookahead is not None:
        details.update(predicted_heading_errors(
            path, reference_s_m, heading_ref_rad, heading_error_rad, prediction_lookahead,
        ))
        error = details["mean_capped_error_rad"]
    reward = -weight * error
    if not math.isfinite(reward):
        raise HostContractError(f"heading reward is non-finite with weight {weight} and error {error}")
    details.update(
        heading_ref_rad=heading_ref_rad,
        heading_error_rad=heading_error_rad,
        weighted_reward=reward,
        applied=True,
    )
    return details


class _MeasuredHost(StartLaneMetaDriveEnv):
    """Keep host reward accounting with selectable progress and speed terms."""

    def __init__(self, config, *, speed_reward_mode: str, speed_reward_lambda_over: float,
                 road_speed_limit_kmh: float | None,
                 progress_reward_mode: str, arrival_reward_enabled: bool = True,
                 arrival_reward_mode: str | None = None, participant_scene: str | None = None):
        self.speed_reward_mode = speed_reward_mode
        self.speed_reward_lambda_over = speed_reward_lambda_over
        self.road_speed_limit_kmh = road_speed_limit_kmh
        self.progress_reward_mode = progress_reward_mode
        self.arrival_reward_enabled = arrival_reward_enabled
        self.arrival_reward_mode = arrival_reward_mode
        self.participant_scene = participant_scene
        # The upstream config schema has no dedicated human-collision penalty.
        config = dict(config)
        self.crash_human_penalty = config.pop("crash_human_penalty", None)
        if self.crash_human_penalty is not None and (
            isinstance(self.crash_human_penalty, bool)
            or not isinstance(self.crash_human_penalty, Real)
            or not math.isfinite(self.crash_human_penalty)
            or self.crash_human_penalty <= 0.0
        ):
            raise ValueError("crash_human_penalty must be positive and finite")
        self.roach_speed_profile: RoachSpeedProfile | None = None
        self.progress_geometry: RouteGeometry | None = None
        self._cached_progress_projection: tuple[tuple[float, float], RouteProjection] | None = None
        super().__init__(config)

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
        config = super()._post_process_config(config)
        if config["map"] in STRAIGHT_MAPS:
            # MetaDrive resolves the block sequence before we override its lane count.
            config["map_config"]["lane_num"] = 2
            config["random_lane_num"] = False
            config["random_spawn_lane_index"] = False
        if self.participant_scene in ("01", "07"):
            alternating = self.participant_scene == "07"
            # Catalog stopped_d30_g50 uses the random-lane draw at road seed 0.
            count = 2 if alternating else 1
            config.update({"lead_vehicles": {
                "count": [count, count], "distance_m": [30, 30], "gap_m": [50, 50],
                "speed_kmh": [0, 0], "lane": "random" if alternating else "ego",
            }})
        elif self.participant_scene == "02":
            config.update({"static_pedestrian": STATIC_PEDESTRIAN_CONFIG})
        if self.crash_human_penalty is not None:
            if not config["crash_human_done"]:
                raise ValueError("crash_human_penalty requires terminal human collisions")
            config.update({"crash_human_penalty": float(self.crash_human_penalty)})
        return config

    def _upstream_terminal_reward(self, vehicle) -> float | None:
        reward = super()._upstream_terminal_reward(vehicle)
        if reward is None and self.crash_human_penalty is not None and vehicle.crash_human:
            return -float(self.crash_human_penalty)
        return reward

    def setup_engine(self):
        super().setup_engine()
        if self.participant_scene in ("01", "07"):
            self.engine.register_manager("lead_vehicle_manager", LeadVehicleManager())
        elif self.participant_scene == "02":
            self.engine.register_manager("static_pedestrian_manager", StaticPedestrianManager())

    def _get_reset_return(self, reset_info):
        if self.road_speed_limit_kmh is not None:
            for lane in self.current_map.road_network.get_all_lanes():
                lane.set_speed_limit(self.road_speed_limit_kmh)
        self.roach_speed_profile = None
        self.progress_geometry = None
        self._cached_progress_projection = None
        return super()._get_reset_return(reset_info)

    def project_for_progress(self, position: Sequence[float]) -> RouteProjection:
        if self.progress_geometry is None:
            raise HostContractError("target route progress requires the fixed reference route from reset")
        key = (float(position[0]), float(position[1]))
        cached = self._cached_progress_projection
        if cached is not None and cached[0] == key:
            return cached[1]
        projection = self.progress_geometry.project(key)
        self._cached_progress_projection = key, projection
        return projection

    def reward_function(self, vehicle_id: str):
        if self.speed_reward_mode == "metadrive":
            return MetaDriveEnv.reward_function(self, vehicle_id)
        base, info = super().reward_function(vehicle_id)
        vehicle = self.agents[vehicle_id]
        navigation = vehicle.navigation
        road_sign = 1
        if vehicle.lane not in navigation.current_ref_lanes and navigation.current_road.is_negative_road():
            road_sign = -1
        speed = vehicle.speed_km_h
        weight = self.config["speed_reward"]
        original_speed_reward = weight * (speed / vehicle.max_speed_km_h) * road_sign
        capped_speed_reward = speed_reward(speed, SPEED_REWARD_REFERENCE_KMH, weight, road_sign)
        progress = info["step_reward"] - original_speed_reward
        info["step_reward"] = progress + capped_speed_reward
        lane_center_enabled = self.config["start_lane_center_coef"] != 0.0
        lane_center_reward = 0.0
        vx, vy = vehicle.velocity
        speed_mps = math.hypot(vx, vy)
        speed_details = {
            "actual_speed_mps": speed_mps,
            "desired_speed_mps": None,
            "normalized_reward": None,
            "weighted_reward": 0.0,
            "limiting_distance_m": None,
            "limiting_curvature_inv_m": None,
            "reference_s_m": None,
            "sample_count": None,
            "skip_reason": None,
        }
        if self.speed_reward_mode == ASYMMETRIC_SPEED_REWARD_MODE:
            speed_details.update(speed_reward_mode=self.speed_reward_mode,
                                 speed_reward_lambda_over=self.speed_reward_lambda_over)
        info["scs_transfer_speed_reward"] = speed_details
        progress_details = None
        if self.progress_reward_mode == "target_route":
            progress_details = {
                "previous_route_s_m": None,
                "route_s_m": None,
                "delta_s_m": None,
                "lateral_offset_m": None,
                "lane_width_m": None,
                "lateral_factor": None,
                "weighted_reward": 0.0,
                "skip_reason": None,
            }
            info["scs_transfer_progress_reward"] = progress_details
        if not self._is_post_step(vehicle_id):
            speed_details["skip_reason"] = "reset"
            if progress_details is not None:
                progress_details["skip_reason"] = "reset"
            info["scs_transfer_host"] = dict.fromkeys(("progress", "speed", "terminal"), 0.0)
            if lane_center_enabled:
                info["scs_transfer_host"]["start_lane_center"] = lane_center_reward
            return base, info

        # Explicit branch checks also identify replacements numerically equal to dense reward.
        upstream_failure = self._has_upstream_terminal_failure(vehicle)
        arrive_destination = self._is_arrive_destination(vehicle)
        wrong_lane_arrival = info.get("wrong_lane_arrival", False)
        start_lane_departure = info.get("start_lane_departure", False)
        terminal_override = (
            upstream_failure
            or wrong_lane_arrival
            or start_lane_departure
            or arrive_destination
            or self._is_out_of_road(vehicle)
            or vehicle.crash_vehicle
            or vehicle.crash_object
            or vehicle.crash_sidewalk
        )
        if terminal_override:
            speed_details["skip_reason"] = "terminal"
            if progress_details is not None:
                progress_details["skip_reason"] = "terminal"
            # Building/human failure can clamp a dense scalar to zero. Apply the
            # original terminal calculation to both modes.
            if self._start_lane_objective == "off" and self.crash_human_penalty is not None and vehicle.crash_human:
                # In off mode StartLaneMetaDriveEnv delegates directly to MetaDrive's reward.
                base = self._upstream_terminal_reward(vehicle)
            elif (
                upstream_failure
                and self._upstream_terminal_reward(vehicle) is None
                and not arrive_destination
                and not self._is_out_of_road(vehicle)
                and not (vehicle.crash_vehicle or vehicle.crash_object or vehicle.crash_sidewalk)
            ):
                base = min(info["step_reward"], 0.0)
            elif (not self.arrival_reward_enabled and arrive_destination
                  and not upstream_failure and not start_lane_departure):
                base = 0.0
            elif self.arrival_reward_mode == "metadrive" and wrong_lane_arrival:
                # The parent marks a wrong-lane arrival after checking for terminal failures.
                base = self.config["success_reward"]
            elif (lane_center_enabled and arrive_destination and not upstream_failure
                  and not (start_lane_departure or wrong_lane_arrival)):
                # StartLane retains its center cost on arrival. Restore the
                # unshaped MetaDrive success reward for these experiments.
                base = self.config["success_reward"]
            info["scs_transfer_host"] = {"progress": 0.0, "speed": 0.0, "terminal": base}
        else:
            # StartLane exposes the cost it already applied using the reset-lane geometry.
            if lane_center_enabled:
                lane_center_reward = -info.get("target_lane_cost", 0.0)
            original_dense = progress + original_speed_reward + lane_center_reward
            if not math.isclose(base, original_dense, abs_tol=1e-10):
                raise RuntimeError(f"unexpected host shaping: {base} vs {original_dense}")
            if progress_details is not None:
                previous = self.project_for_progress(vehicle.last_position)
                current = self.project_for_progress(vehicle.position)
                delta = current.route_s_m - previous.route_s_m
                factor, progress = target_route_progress_reward(
                    delta, current.lateral_offset_m, current.lane_width_m, self.config["driving_reward"],
                )
                progress_details.update(
                    previous_route_s_m=previous.route_s_m, route_s_m=current.route_s_m, delta_s_m=delta,
                    lateral_offset_m=current.lateral_offset_m, lane_width_m=current.lane_width_m,
                    lateral_factor=factor, weighted_reward=progress,
                )
            if self.speed_reward_mode in ROACH_SPEED_REWARD_MODES:
                if self.roach_speed_profile is None or not math.isfinite(speed_mps):
                    raise HostContractError("Roach speed reward requires a reset route and finite ego speed")
                speed_details.update(self.roach_speed_profile.evaluate(
                    vehicle.position, speed_mps, weight, lambda_over=self.speed_reward_lambda_over,
                ))
            else:
                speed_details["normalized_reward"] = speed_reward(speed, SPEED_REWARD_REFERENCE_KMH, 1.0, road_sign)
                speed_details["weighted_reward"] = capped_speed_reward
            base = info["step_reward"] = progress + speed_details["weighted_reward"] + lane_center_reward
            info["scs_transfer_host"] = {
                "progress": progress,
                "speed": speed_details["weighted_reward"],
                "terminal": 0.0,
            }
        if lane_center_enabled:
            info["scs_transfer_host"]["start_lane_center"] = lane_center_reward
        return base, info


class _StartLaneObservationHost(_MeasuredHost):
    """Add three reset-lane features before the lookahead wrapper appends its inputs."""

    @property
    def observation_space(self):
        space = super().observation_space
        if not isinstance(space, gym.spaces.Box) or space.shape != (259,):
            raise HostContractError("start-lane features require the 259-value MetaDrive observation")
        return gym.spaces.Box(
            low=np.concatenate((space.low, np.array([-1.0, -1.0, 0.0], dtype=space.dtype))),
            high=np.concatenate((space.high, np.ones(3, dtype=space.dtype))),
            dtype=space.dtype,
        )

    def _with_start_lane_observation(self, observation):
        values = start_lane_observation_values(self.agent, self._observation_lane_ordinal)
        return np.concatenate((observation, np.asarray(values, dtype=observation.dtype)))

    def _get_reset_return(self, reset_info):
        self._observation_lane_ordinal = _lane_ordinal(getattr(self.agent, "lane_index", None))
        observation, info = super()._get_reset_return(reset_info)
        return self._with_start_lane_observation(observation), info

    def _get_step_return(self, actions, engine_info):
        observation, reward, terminated, truncated, info = super()._get_step_return(actions, engine_info)
        return self._with_start_lane_observation(observation), reward, terminated, truncated, info


class _ExperimentEnv(gym.Wrapper):
    """Assign maps independently of SB3 RNGs and expose effective reward terms."""

    def __init__(
        self, env, seeds: tuple[int, ...], rank: int, *, target_speed_observation: bool,
        heading_reward_enabled: bool, heading_weight: float, heading_mode: str | None = None,
    ):
        super().__init__(env)
        self.target_speed_observation = target_speed_observation
        self.heading_mode = resolve_heading_mode(heading_mode, heading_reward_enabled, heading_weight)
        self.heading_reward_enabled = self.heading_mode != "off"
        self.heading_weight = heading_weight
        if target_speed_observation:
            space = env.observation_space
            self.observation_space = gym.spaces.Box(
                low=np.append(space.low, 0.0).astype(space.dtype),
                high=np.append(space.high, 1.0).astype(space.dtype),
                dtype=space.dtype,
            )
        self.scenario_seeds = seeds[rank % len(seeds):] + seeds[:rank % len(seeds)]
        self.scenario_reset_counts = dict.fromkeys(seeds, 0)
        self.scenario_episode_counts = dict.fromkeys(seeds, 0)
        self.scenario_step_counts = dict.fromkeys(seeds, 0)
        self.geometry = None
        self._scenario_seed = None
        self._compact_training_info = False
        self.control_dt = self.unwrapped.config["physics_world_step_size"] * self.unwrapped.config["decision_repeat"]
        self._previous_speed_mps = 0.0

    @property
    def avoidance_path(self) -> ContinuousReferencePath | None:
        path = getattr(self.env, "reference_path", None)
        return path if isinstance(path, ContinuousReferencePath) else None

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
        self.geometry = RouteGeometry.from_env(self, reference_path=getattr(self.env, "navigation_path", None))
        if self.unwrapped.progress_reward_mode == "target_route":
            self.unwrapped.progress_geometry = self.geometry
        if self.unwrapped.speed_reward_mode in ROACH_SPEED_REWARD_MODES:
            self.unwrapped.roach_speed_profile = RoachSpeedProfile(
                self.avoidance_path or self.geometry.path,
                SPEED_REWARD_REFERENCE_KMH / 3.6,
                base_selection().profile.lookahead_config["max_lateral_accel"],
            )
        self._add_measurements(info, 0.0, reset=True)
        if self.target_speed_observation:
            observation = self._with_target_speed(observation, info)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        actual = int(info["env_seed"])
        if actual != self._scenario_seed or actual not in self.scenario_step_counts:
            raise RuntimeError(f"unexpected map seed during transition: {actual}")
        self.scenario_step_counts[actual] += 1
        self.scenario_episode_counts[actual] += int(terminated or truncated)
        reward = self._add_measurements(info, reward, terminated=terminated, truncated=truncated)
        if self.target_speed_observation:
            observation = self._with_target_speed(observation, info)
        if self._compact_training_info:
            info.pop("lookahead_learning", None)
        return observation, reward, terminated, truncated, info

    def _with_target_speed(self, observation: np.ndarray, info: dict) -> np.ndarray:
        profile = self.unwrapped.roach_speed_profile
        if profile is None:
            raise HostContractError("target-speed observation requires a reset Roach speed profile")
        measured = info["scs_transfer"]
        details = measured["speed_reward_details"]
        # Dense rewards and the returned observation describe the same current
        # state. At reset and after a terminal override, evaluate that state here.
        if details["skip_reason"] in ("reset", "terminal"):
            state = info["lookahead_learning"]["state_after"]
            details = profile.evaluate(state["position_xy"], state["speed_m_s"], 0.0)
        desired = details.get("desired_speed_mps")
        normalized = 0.0 if desired is None else desired / profile.max_speed_mps
        target = np.asarray([normalized], dtype=observation.dtype)
        measured["target_speed_observation"] = float(target[0])
        if desired is None:
            # The speed reward also has no target for an ambiguous projection.
            measured["target_speed_observation_skip_reason"] = details["skip_reason"]
        return np.concatenate((observation, target))

    def _add_measurements(
        self, info: dict, reward: float, *, reset: bool = False, terminated: bool = False, truncated: bool = False,
    ) -> float:
        lookahead = info.get("lookahead_learning")
        dt = self.control_dt
        vehicle = self.unwrapped.agent
        if lookahead is None:
            position = vehicle.position
            heading = vehicle.heading_theta
            speed = math.hypot(*vehicle.velocity)
            previous_speed = speed if reset else self._previous_speed_mps
            self._previous_speed_mps = speed
            terms = {"metadrive": reward}
            speed_details = {}
        else:
            state = lookahead["state_after"]
            before = lookahead["state_before"]
            position = state["position_xy"]
            heading = state["heading_theta"]
            speed = state["speed_m_s"]
            previous_speed = speed if before is None else before["speed_m_s"]
            terms = {
                **info["scs_transfer_host"],
                "lateral_accel": lookahead["r_lateral_accel"],
                "prediction": lookahead["r_prediction"],
            }
            speed_details = info.pop("scs_transfer_speed_reward")
        measured_lateral = None
        if not reset:
            vx, vy = vehicle.velocity - vehicle.last_velocity
            measured_lateral = float((-math.sin(heading) * vx + math.cos(heading) * vy) / dt)
        progress_details = info.pop("scs_transfer_progress_reward", None)
        projection = None if progress_details is None else self.unwrapped.project_for_progress(position)
        measurement = self.geometry.measure(position, projection=projection)
        avoidance_path = self.avoidance_path
        tracking = project_to_path(avoidance_path, position) if avoidance_path is not None else None
        heading_details = None
        if self.heading_reward_enabled:
            skip_reason = None
            if reset:
                skip_reason = "reset"
            elif terminated or speed_details["skip_reason"] == "terminal":
                skip_reason = "terminal"
            elif truncated:
                skip_reason = "truncated"
            heading_details = _heading_reward_details(
                avoidance_path or self.geometry.path,
                tracking.s_proj if tracking is not None else measurement.route_s_m,
                heading, self.heading_weight, skip_reason,
                prediction_lookahead=lookahead if self.heading_mode == "predicted" else None,
            )
            terms["heading"] = heading_details["weighted_reward"]
            reward += terms["heading"]
        total = math.fsum(terms.values())
        if (not math.isclose(total, reward, rel_tol=1e-8, abs_tol=1e-8)
                or (lookahead is not None and lookahead["r_pp"] != 0.0)):
            raise RuntimeError(f"effective rewards do not reconcile: {terms} vs {reward}")
        info["scs_transfer"] = {
            "speed_kmh": speed * 3.6,
            "previous_speed_kmh": previous_speed * 3.6,
            "acceleration_mps2": (speed - previous_speed) / dt,
            "measured_lateral_accel_mps2": measured_lateral,
            "required_lateral_accel_mps2": None if lookahead is None else lookahead["lateral_accel"]["required_lateral_accel_mps2"],
            "prediction_error_m": None if lookahead is None else lookahead["prediction"]["error_m"],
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
            "speed_reward_details": speed_details,
            **({"tracking_s_m": tracking.s_proj, "tracking_lateral_offset_m": tracking.lateral_m}
               if tracking is not None else {}),
            **({"progress_reward_details": progress_details} if progress_details is not None else {}),
            **({"heading_reward_details": heading_details} if heading_details is not None else {}),
        }
        return reward


def make_env(
    map_name: str,
    seeds: Sequence[int],
    speed_kmh: float,
    rank: int = 0,
    *,
    vehicle_max_speed_kmh: float = MAX_SPEED_KMH,
    speed_reward_mode: str = "legacy",
    speed_reward_lambda_over: float = 0.0,
    road_speed_limit_kmh: float | None = None,
    start_lane_observation: bool = False,
    target_speed_observation: bool = False,
    progress_reward_mode: str = "current_lane",
    use_lateral_reward: bool | None = None,
    arrival_reward_enabled: bool = True,
    arrival_reward_mode: str | None = None,
    heading_reward_enabled: bool = False,
    heading_mode: str | None = None,
    heading_weight: float = 0.0,
    start_lane_center_coef: float = 0.0,
    participant_scene: str | None = None,
    avoidance_reference: str | None = None,
):
    """Return a single Gymnasium environment using only the supplied exact map seeds."""
    if rank < 0:
        raise ValueError("rank must be non-negative")
    if speed_reward_mode not in SPEED_REWARD_MODES:
        raise ValueError(f"unsupported speed reward mode: {speed_reward_mode}")
    if (isinstance(speed_reward_lambda_over, bool) or not isinstance(speed_reward_lambda_over, Real)
            or not math.isfinite(speed_reward_lambda_over) or speed_reward_lambda_over < 0.0):
        raise ValueError(f"speed_reward_lambda_over must be non-negative and finite: {speed_reward_lambda_over!r}")
    if speed_reward_lambda_over != 0.0 and speed_reward_mode != ASYMMETRIC_SPEED_REWARD_MODE:
        raise ValueError(f"Nonzero speed_reward_lambda_over requires {ASYMMETRIC_SPEED_REWARD_MODE}")
    if (type(target_speed_observation) is not bool
            or (target_speed_observation and speed_reward_mode not in ROACH_SPEED_REWARD_MODES)):
        raise ValueError("target_speed_observation must be a boolean and requires the Roach speed reward when enabled")
    if progress_reward_mode not in PROGRESS_REWARD_MODES:
        raise ValueError(f"unsupported progress reward mode: {progress_reward_mode}")
    if use_lateral_reward is not None and type(use_lateral_reward) is not bool:
        raise ValueError("use_lateral_reward must be a boolean")
    if not isinstance(arrival_reward_enabled, bool):
        raise ValueError("arrival_reward_enabled must be a boolean")
    if arrival_reward_mode not in (None, "metadrive"):
        raise ValueError(f"unsupported arrival reward mode: {arrival_reward_mode}")
    if arrival_reward_mode == "metadrive" and not arrival_reward_enabled:
        raise ValueError("MetaDrive arrival rewards require arrival_reward_enabled=True")
    heading_mode = resolve_heading_mode(heading_mode, heading_reward_enabled, heading_weight)
    if (isinstance(start_lane_center_coef, bool) or not isinstance(start_lane_center_coef, Real)
            or not math.isfinite(start_lane_center_coef) or start_lane_center_coef < 0.0):
        raise ValueError(f"start_lane_center_coef must be non-negative and finite: {start_lane_center_coef!r}")
    if road_speed_limit_kmh is not None and (not math.isfinite(road_speed_limit_kmh) or road_speed_limit_kmh <= 0):
        raise ValueError(f"road_speed_limit_kmh must be positive and finite: {road_speed_limit_kmh}")
    seeds = tuple(validate_scenario_seeds(list(seeds)))
    if participant_scene is not None:
        if participant_scene not in ("01", "02", "07"):
            raise ValueError(f"unsupported participant scene: {participant_scene!r}")
        if map_name not in STRAIGHT_MAPS or seeds != (0,):
            raise ValueError(f"participant scene {participant_scene} requires S or SSS at road seed 0")
    if avoidance_reference not in (None, "zhang"):
        raise ValueError(f"unsupported avoidance reference: {avoidance_reference!r}")
    reference_path_builder = None
    if avoidance_reference == "zhang":
        if participant_scene is None:
            raise ValueError("Zhang avoidance requires a stationary participant scene")
        from .zhang_reference import build_zhang_reference

        reference_path_builder = build_zhang_reference
    config = _environment_config(
        map_name, seeds, speed_kmh, vehicle_max_speed_kmh=vehicle_max_speed_kmh,
        start_lane_center_coef=float(start_lane_center_coef),
    )
    if use_lateral_reward is not None:
        config["use_lateral_reward"] = use_lateral_reward
    if map_name == "X" and seeds[0] not in X_TURN_SEEDS:
        raise ValueError(
            f"X seed {seeds[0]} selects a straight route, which is available in the preview. "
            "Use road seed 0, 2, 5, or 7 for a turn experiment."
        )
    lookahead = base_selection().profile.lookahead_config
    if heading_mode == "predicted" and (lookahead is None or lookahead["lookahead_time_s"] is None):
        raise ValueError("Predicted heading requires a time-based lookahead profile with lookahead_time_s")
    if speed_reward_mode == "metadrive":
        if (lookahead is not None or config["start_lane_objective"] != "off" or start_lane_observation
                or heading_mode != "off" or avoidance_reference is not None or "crash_human_penalty" in config):
            raise ValueError("MetaDrive rewards require an unshaped profile with standard observations")
    elif lookahead is None:
        raise ValueError("The shaped environment requires a lookahead profile")
    host_type = _StartLaneObservationHost if start_lane_observation else _MeasuredHost
    host = host_type(config, speed_reward_mode=speed_reward_mode,
                     speed_reward_lambda_over=float(speed_reward_lambda_over), road_speed_limit_kmh=road_speed_limit_kmh,
                     progress_reward_mode=progress_reward_mode, arrival_reward_enabled=arrival_reward_enabled,
                     arrival_reward_mode=arrival_reward_mode, participant_scene=participant_scene)
    try:
        env = host if lookahead is None else wrap_lookahead_env(
            host, reference_path_builder=reference_path_builder, **lookahead,
        )
        return _ExperimentEnv(
            env, seeds, rank, target_speed_observation=target_speed_observation,
            heading_reward_enabled=heading_reward_enabled, heading_mode=heading_mode, heading_weight=float(heading_weight),
        )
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


def env_description(
    map_name: str,
    seeds: Sequence[int],
    speed_kmh: float,
    *,
    vehicle_max_speed_kmh: float = MAX_SPEED_KMH,
    speed_reward_mode: str | None = None,
    speed_reward_lambda_over: float = 0.0,
    road_speed_limit_kmh: float | None = None,
    start_lane_observation: bool = False,
    target_speed_observation: bool = False,
    progress_reward_mode: str = "current_lane",
    use_lateral_reward: bool | None = None,
    arrival_reward_enabled: bool = True,
    arrival_reward_mode: str | None = None,
    heading_reward_enabled: bool = False,
    heading_mode: str | None = None,
    heading_weight: float = 0.0,
    start_lane_center_coef: float = 0.0,
    participant_scene: str | None = None,
    avoidance_reference: str | None = None,
) -> dict:
    """Serialize resolved host and wrapper settings without starting the physics engine."""
    env = make_env(map_name, seeds, speed_kmh, vehicle_max_speed_kmh=vehicle_max_speed_kmh,
                   speed_reward_mode="legacy" if speed_reward_mode is None else speed_reward_mode,
                   speed_reward_lambda_over=speed_reward_lambda_over,
                   road_speed_limit_kmh=road_speed_limit_kmh, start_lane_observation=start_lane_observation,
                   target_speed_observation=target_speed_observation,
                   progress_reward_mode=progress_reward_mode, use_lateral_reward=use_lateral_reward,
                   arrival_reward_enabled=arrival_reward_enabled,
                   arrival_reward_mode=arrival_reward_mode, heading_reward_enabled=heading_reward_enabled,
                   heading_mode=heading_mode, heading_weight=heading_weight, start_lane_center_coef=start_lane_center_coef,
                   participant_scene=participant_scene, avoidance_reference=avoidance_reference)
    try:
        config = env.unwrapped.config
        obs = env.observation_space
        action = env.action_space
        lookahead = base_selection().profile.lookahead_config
        avoidance = {}
        if avoidance_reference == "zhang":
            from .zhang_reference import zhang_planner_description

            avoidance = {"avoidance_reference": avoidance_reference, "avoidance_planner": zhang_planner_description()}
        return {
            "source": base_selection().source_metadata(),
            "map_name": map_name,
            "scenario_seeds": list(seeds),
            **({"participant_scene": participant_scene} if participant_scene is not None else {}),
            **avoidance,
            "spawn_speed_kmh": speed_kmh,
            "speed_reward_reference_kmh": (vehicle_max_speed_kmh if speed_reward_mode == "metadrive"
                                           else SPEED_REWARD_REFERENCE_KMH),
            **({"speed_reward_mode": speed_reward_mode} if speed_reward_mode is not None else {}),
            **({"speed_reward_lambda_over": float(speed_reward_lambda_over)}
               if speed_reward_mode == ASYMMETRIC_SPEED_REWARD_MODE else {}),
            **({"road_speed_limit_kmh": road_speed_limit_kmh} if road_speed_limit_kmh is not None else {}),
            **({"start_lane_observation": True} if start_lane_observation else {}),
            **({"target_speed_observation": True} if target_speed_observation else {}),
            **({"progress_reward_mode": progress_reward_mode}
               if progress_reward_mode != "current_lane" or use_lateral_reward is not None else {}),
            **({"use_lateral_reward": config["use_lateral_reward"]} if use_lateral_reward is not None else {}),
            **({"arrival_reward_enabled": False} if not arrival_reward_enabled else {}),
            **({"arrival_reward_mode": arrival_reward_mode} if arrival_reward_mode is not None else {}),
            **({"heading_reward": heading_reward_config(env.heading_mode, env.heading_weight)}
               if env.heading_reward_enabled else {}),
            "control_dt": config["physics_world_step_size"] * config["decision_repeat"],
            "physical_dt": config["physics_world_step_size"],
            "lookahead": lookahead,
            **({"route_points": route_points_spec(lookahead.get("route_point_distances_m", ROUTE_POINT_DISTANCES_M))}
               if lookahead and lookahead.get("route_points_enabled") else {}),
            "host": _json_config(config.get_serializable_dict()),
            "observation_space": _box_description(obs),
            "action_space": (_box_description(action) if isinstance(action, gym.spaces.Box)
                             else {"type": type(action).__name__, "n": int(action.n)}),
            "vec_observation_normalization": False,
            "vec_reward_normalization": False,
        }
    finally:
        env.close()
