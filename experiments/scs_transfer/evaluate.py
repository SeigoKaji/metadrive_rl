"""Evaluate the fixed final and intermediate driving checkpoints."""

from __future__ import annotations

import argparse
from collections import deque
import csv
import fcntl
import gzip
import json
import math
import time
import traceback
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from .telemetry import (
    OPTIONAL_REWARD_TERMS, STOP_SPEED_KMH, aggregate_episodes, recorded_reward_terms, reward_windows, summarize_episode,
)
from .train import CONDITIONS, DEFAULT_OUTPUT, Condition
from .environment import ASYMMETRIC_SPEED_REWARD_MODE, BASE_PROFILE, SPEED_REWARD_REFERENCE_KMH, base_selection, make_env
from evaluate import _sha256_file
from evaluation_results import _json_value, _termination_reason, _write_json, _write_jsonl_record
from evaluation_visualization import (
    ACTION_HISTORY_SECONDS,
    ActionSwitchTracker,
    compose_telemetry_panel,
    decode_continuous_action,
    decode_discrete_action,
    derive_timing,
    make_step_telemetry,
    overlay_lookahead_bev,
    read_runtime_road_metrics,
)
from input_attribution.visuals import render_rollout_gif
from lookahead_learning.checkpoint import resolve_lookahead_config
from lookahead_learning.geometry import NORMALIZATION_DISTANCE_M

SCS_SEEDS = (1, 5, 10, 2, 9)
A_IDS = tuple(name for name in CONDITIONS if name.startswith("A-"))
EVALUATION_EPISODES = 1
EVALUATION_SEED = 0
SCREEN_SIZE = (520, 570)
METRICS_VERSION = 3


@dataclass(frozen=True)
class Case:
    experiment: str
    map_name: str
    map_seed: int
    speed_kmh: int
    stage: str
    checkpoint: Path
    scs_timesteps: int
    sxs_timesteps: int
    suffix: str = ""
    expected_sha256: str | None = None
    algorithm: str = "ppo"
    condition: Condition | None = None
    target_lane_number: int | None = None
    profile_sha256: str | None = None
    x_timesteps: int | None = None

    @property
    def id(self) -> str:
        return f"{self.experiment}-{self.map_name}-{self.map_seed}{self.suffix}"

    @property
    def classification(self) -> str:
        if self.map_name == "X":
            return "same_x"
        if self.map_name == "SXS":
            return "sxs"
        return "seen" if self.map_seed in CONDITIONS["P"].map_seeds else "unseen"

    @cached_property
    def training_environment(self) -> dict:
        directory = self.checkpoint.parent
        if directory.name == "checkpoints":
            directory = directory.parent
        path = directory / "effective_config.json"
        saved = json.loads(path.read_text(encoding="utf-8"))["environment"]
        vehicle_limit = saved["host"]["vehicle_config"]["max_speed_km_h"]
        if saved.get("speed_reward_reference_kmh", vehicle_limit) != SPEED_REWARD_REFERENCE_KMH:
            raise ValueError(f"{path}: incompatible speed reward reference")
        if (saved.get("speed_reward_mode") == ASYMMETRIC_SPEED_REWARD_MODE
                and "speed_reward_lambda_over" not in saved):
            raise ValueError(f"{path}: asymmetric speed reward requires a saved speed_reward_lambda_over")
        return saved

    def make_env(self):
        saved = self.training_environment
        heading_reward = saved.get("heading_reward", {})
        if (heading_reward.get("mode") == "predicted"
                and resolve_lookahead_config(saved["lookahead"]) != base_selection().profile.lookahead_config):
            raise ValueError(f"{self.id}: predicted heading requires the training lookahead settings")
        return make_env(
            self.map_name, (self.map_seed,), self.speed_kmh,
            vehicle_max_speed_kmh=saved["host"]["vehicle_config"]["max_speed_km_h"],
            speed_reward_mode=saved.get("speed_reward_mode", "legacy"),
            speed_reward_lambda_over=saved.get("speed_reward_lambda_over", 0.0),
            road_speed_limit_kmh=saved.get("road_speed_limit_kmh"),
            start_lane_observation=saved.get("start_lane_observation", False),
            target_speed_observation=saved.get("target_speed_observation", False),
            progress_reward_mode=saved.get("progress_reward_mode", "current_lane"),
            use_lateral_reward=saved.get("use_lateral_reward"),
            arrival_reward_enabled=saved.get("arrival_reward_enabled", True),
            arrival_reward_mode=saved.get("arrival_reward_mode"),
            heading_reward_enabled=heading_reward.get("enabled", False),
            heading_mode=heading_reward.get("mode"),
            heading_weight=heading_reward.get("weight", 0.0),
            start_lane_center_coef=saved["host"].get("start_lane_center_coef", 0.0),
        )

    def metadata(self, root: Path) -> dict[str, Any]:
        condition = self.condition if self.condition is not None else CONDITIONS[self.experiment]
        # Prior PPO evaluations lack an algorithm field. Keep their cache valid.
        algorithm = {"algorithm": "SAC"} if self.algorithm == "sac" else {}
        start_lane_center_coef = self.training_environment["host"].get("start_lane_center_coef", 0.0)
        return {
            **algorithm,
            # Archived evaluations predate the independent speed reward setting.
            **({"vehicle_max_speed_kmh": self.training_environment["host"]["vehicle_config"]["max_speed_km_h"],
                "speed_reward_reference_kmh": self.training_environment["speed_reward_reference_kmh"]}
               if "speed_reward_reference_kmh" in self.training_environment else {}),
            **({"speed_reward_mode": self.training_environment["speed_reward_mode"]}
               if "speed_reward_mode" in self.training_environment else {}),
            **({"speed_reward_lambda_over": self.training_environment["speed_reward_lambda_over"]}
               if "speed_reward_lambda_over" in self.training_environment else {}),
            **({"road_speed_limit_kmh": self.training_environment["road_speed_limit_kmh"]}
               if "road_speed_limit_kmh" in self.training_environment else {}),
            **({"start_lane_observation": True} if self.training_environment.get("start_lane_observation") else {}),
            **({"target_speed_observation": True} if self.training_environment.get("target_speed_observation") else {}),
            **({"progress_reward_mode": self.training_environment["progress_reward_mode"]}
               if "progress_reward_mode" in self.training_environment else {}),
            **({"use_lateral_reward": self.training_environment["use_lateral_reward"]}
               if "use_lateral_reward" in self.training_environment else {}),
            **({"arrival_reward_enabled": False} if not self.training_environment.get("arrival_reward_enabled", True)
               else {}),
            **({"arrival_reward_mode": self.training_environment["arrival_reward_mode"]}
               if "arrival_reward_mode" in self.training_environment else {}),
            **({"heading_reward": self.training_environment["heading_reward"]}
               if "heading_reward" in self.training_environment else {}),
            **({"start_lane_center_coef": start_lane_center_coef} if start_lane_center_coef != 0.0 else {}),
            **({"target_lane_number": self.target_lane_number, "profile_sha256": self.profile_sha256,
                "x_timesteps": self.x_timesteps}
               if self.target_lane_number is not None else {}),
            "case_id": self.id, "stage": self.stage, "experiment_id": self.experiment,
            "map": self.map_name, "map_seed": self.map_seed, "classification": self.classification,
            "checkpoint": self.checkpoint.relative_to(root).as_posix(),
            "training_map": condition.map_name,
            "training_map_seeds": list(condition.map_seeds),
            "pretraining_map_seeds": list(CONDITIONS["P"].map_seeds) if self.scs_timesteps else [],
            "training_initial_speed_kmh": condition.speed_kmh,
            "evaluation_initial_speed_kmh": self.speed_kmh,
            "pretrained": condition.pretrained,
            "scs_timesteps": self.scs_timesteps, "sxs_timesteps": self.sxs_timesteps,
        }


def _training_summary(root: Path, experiment: str) -> dict[str, Any] | None:
    path = root / experiment / "training_summary.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["status"] != "success":
        return None
    effective = json.loads((path.parent / "effective_config.json").read_text(encoding="utf-8"))
    algorithm = effective.get("algorithm", "ppo").lower()
    if algorithm != "ppo" and not (algorithm == "sac" and experiment in A_IDS):
        raise ValueError(f"{experiment}: unsupported evaluation algorithm {algorithm}")
    if (resolve_lookahead_config(effective["environment"]["lookahead"]) != base_selection().profile.lookahead_config
            or (algorithm == "sac" and _sha256_file(BASE_PROFILE) != effective["environment"]["source"]["sha256"])):
        raise ValueError(f"{experiment}: set SCS_TRANSFER_PROFILE to the environment TOML used for training "
                         f"(saved profile: {root / 'input_profile.toml'})")
    if effective[algorithm]["vec_normalize"] is not False:
        raise RuntimeError(f"{experiment}: expected {algorithm.upper()} without VecNormalize")
    return {**data, "algorithm": algorithm}


def _cases(root: Path, models: list[str], diagnostics: bool) -> tuple[list[Case], list[str]]:
    cases, missing = [], []
    pretraining = (
        _training_summary(root, "P") if diagnostics and any(CONDITIONS[name].pretrained for name in models) else None
    )
    for experiment in models:
        summary = _training_summary(root, experiment)
        if summary is None:
            missing.append(experiment)
            continue
        condition = CONDITIONS[experiment]
        directory = root / experiment
        model = directory / "final.zip"
        scs, sxs = int(summary["scs_timesteps"]), int(summary["sxs_timesteps"])
        sha256 = summary["model_sha256"]
        algorithm = summary["algorithm"]
        if experiment != "P":
            sxs_seed = condition.map_seeds[0]
            cases.append(Case(experiment, "SXS", sxs_seed, condition.speed_kmh,
                              "comparison_sxs", model, scs, sxs, expected_sha256=sha256, algorithm=algorithm))
        if experiment == "P" or condition.pretrained:
            stage = "pretraining_scs" if experiment == "P" else "retention_scs"
            cases.extend(Case(experiment, "SCS", seed, 0, stage, model, scs, sxs,
                              expected_sha256=sha256) for seed in SCS_SEEDS)
        if not diagnostics:
            continue
        # Intermediate SCS checkpoint diagnostics are restricted to the seen maps.
        for checkpoint in sorted((directory / "checkpoints").glob("*.zip")):
            if not checkpoint.stem.isdecimal():
                continue
            stage_steps = int(checkpoint.stem)
            if not 0 < stage_steps < int(summary["actual_stage_timesteps"]):
                continue
            ledger_path = checkpoint.with_suffix(".json")
            if not ledger_path.is_file():
                continue
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            if ledger["update"]["stage_timesteps"] != stage_steps:
                raise RuntimeError(f"checkpoint steps do not match its ledger: {checkpoint}")
            for seed in condition.map_seeds:
                cases.append(Case(experiment, condition.map_name, seed, condition.speed_kmh,
                                  "diagnostics", checkpoint,
                                  stage_steps if experiment == "P" else scs,
                                  0 if experiment == "P" else stage_steps, f"-{checkpoint.stem}",
                                  ledger["model_sha256"], algorithm=algorithm))
        if condition.pretrained and pretraining is not None:
            cases.append(Case("P", "SXS", condition.map_seeds[0], condition.speed_kmh,
                              "diagnostics", root / "P" / "final.zip",
                              int(pretraining["scs_timesteps"]), 0, f"-via-{experiment}",
                              pretraining["model_sha256"]))
    return cases, missing


def _record(
    info: dict[str, Any], case: Case, *, step: int, dt: float, reward: float | None,
    terminated: bool, truncated: bool, vehicle, decoded_action=None,
) -> dict[str, Any]:
    measured = info["scs_transfer"]
    lookahead = info["lookahead_learning"]
    state = lookahead["state_after"]
    prediction_diagnostics = lookahead["prediction"]
    prediction = prediction_diagnostics
    time_observation = lookahead.get("time_preview_observation")
    if time_observation is not None:
        horizons = prediction_diagnostics.get("horizons", [prediction_diagnostics])
        prediction = horizons[-1]
    turn = measured["turn_footprint"] if case.map_name == "SCS" else measured["intersection_footprint"]
    phase = measured["turn_region"]
    on_route_road = measured["on_route_road"]
    region = "turn" if turn else phase if phase != "turn" and on_route_road else "outside"
    terms = measured["rewards"]
    if case.training_environment.get("heading_reward", {}).get("enabled", False) != ("heading" in terms):
        raise RuntimeError(f"{case.id}, step {step}: active heading reward differs from training")
    error = math.fsum(terms.values()) - (0.0 if reward is None else reward)
    if abs(error) > 1e-8:
        raise RuntimeError(f"{case.id}, step {step}: environment reward mismatch {error}")
    steering = None if decoded_action is None else float(info.get("steering", decoded_action.steering))
    pedal = None if decoded_action is None else float(info.get("acceleration", decoded_action.throttle_brake))
    navigation = vehicle.navigation
    reference_lanes = navigation.current_ref_lanes
    reward_lane = vehicle.lane if vehicle.lane in reference_lanes else reference_lanes[0]
    record = {
        "episode": 1, "step": step, "time_s": step * dt, "map_seed": int(info["env_seed"]),
        "x_m": state["position_xy"][0], "y_m": state["position_xy"][1],
        "heading_rad": state["heading_theta"],
        "action_id": None if decoded_action is None else decoded_action.action_id,
        "requested_action": None if decoded_action is None else [decoded_action.steering, decoded_action.throttle_brake],
        "steering": steering,
        "accelerator": None if pedal is None else max(0.0, pedal),
        "brake": None if pedal is None else max(0.0, -pedal),
        "speed_kmh": measured["speed_kmh"], "previous_speed_kmh": measured["previous_speed_kmh"],
        "acceleration_mps2": measured["acceleration_mps2"],
        "measured_lateral_accel_mps2": measured["measured_lateral_accel_mps2"],
        "required_lateral_accel_mps2": measured["required_lateral_accel_mps2"],
        "prediction_error_m": prediction["error_m"] if time_observation is not None else measured["prediction_error_m"],
        "prediction_acceleration_mps2": prediction["acceleration_mps2"],
        "predicted_position_xy": prediction["predicted_xy"], "prediction_goal_xy": prediction["goal_xy"],
        "prediction_s_proj_m": prediction["s_proj_m"], "prediction_s_goal_m": prediction["s_goal_m"],
        "prediction_distance_m": prediction["distance_m"],
        "prediction_end_speed_mps": prediction["end_speed_mps"],
        "prediction_skip_reason": prediction["skip_reason"],
        "lateral_accel_skip_reason": lookahead["lateral_accel"]["skip_reason"],
        "route_s_m": measured["reference_s_m"], "lateral_offset_m": measured["lateral_offset_m"],
        "turn_start_s_m": measured["turn_start_s_m"], "turn_end_s_m": measured["turn_end_s_m"],
        "in_target_lane": measured["in_target_lane"], "region": region, "turn_phase": phase,
        "turn_footprint": measured["turn_footprint"], "intersection_footprint": measured["intersection_footprint"],
        "on_route_road": on_route_road,
        "vehicle_lane_index": vehicle.lane_index,
        "navigation_reference_road": reference_lanes[0].index[:2],
        "reward_lane_index": reward_lane.index,
        "terminated": terminated, "truncated": truncated,
        **{flag: bool(info.get(flag, False)) for flag in ("arrive_dest", "crash", "crash_vehicle",
           "crash_object", "out_of_road", "max_step", "start_lane_departure", "wrong_lane_arrival")},
        **{f"reward_{term}": amount if reward is not None else None for term, amount in terms.items()},
        "reward_total": reward, "reward_abs_error": abs(error) if reward is not None else None,
    }
    if time_observation is not None:
        if len(time_observation) != 3 * len(horizons):
            raise RuntimeError(f"{case.id}, step {step}: time preview observation and diagnostics differ in size")
        valid = [point for point in horizons if point["valid"]]
        mean_penalty = math.fsum(point["reward"] for point in valid) / len(valid) if valid else 0.0
        if reward is not None and not math.isclose(terms["prediction"], mean_penalty, rel_tol=1e-12, abs_tol=1e-12):
            raise RuntimeError(f"{case.id}, step {step}: forecast penalties do not match the effective reward")
        record.update(
            time_preview_observation=time_observation,
            prediction_horizons=[
                {key: point[key] for key in ("time_s", "valid", "error_m", "reward", "skip_reason")}
                for point in horizons
            ],
            prediction_reference_time_s=prediction["time_s"],
            prediction_error_mean_m=prediction_diagnostics["error_m"],
            lateral_lookahead_s=lookahead.get("lateral_lookahead_s", lookahead["lookahead_time_s"]),
            observation_normalization_m=lookahead.get("observation_normalization_m", NORMALIZATION_DISTANCE_M),
        )
    if "route_point_observation" in lookahead:
        record["route_point_observation"] = lookahead["route_point_observation"]
        record["route_point_clipped"] = lookahead["route_point_clipped"]
    if "speed_reward_mode" in case.training_environment:
        record["speed_reward_details"] = measured["speed_reward_details"]
    if "target_speed_observation" in measured:
        record["target_speed_observation"] = measured["target_speed_observation"]
        record["target_speed_observation_skip_reason"] = measured.get("target_speed_observation_skip_reason")
    if case.training_environment.get("progress_reward_mode") == "target_route":
        record["progress_reward_details"] = measured["progress_reward_details"]
    if "heading" in terms:
        record["heading_reward_details"] = measured["heading_reward_details"]
    if "road_speed_limit_kmh" in case.training_environment:
        record["road_speed_limit_kmh"] = float(reward_lane.speed_limit)
        record["vehicle_max_speed_kmh"] = float(vehicle.config["max_speed_km_h"])
        expected_road = case.training_environment["road_speed_limit_kmh"]
        expected_vehicle = case.training_environment["host"]["vehicle_config"]["max_speed_km_h"]
        if (record["road_speed_limit_kmh"], record["vehicle_max_speed_kmh"]) != (expected_road, expected_vehicle):
            raise RuntimeError(f"{case.id}, step {step}: active road or vehicle speed setting differs from training")
    return record


class EpisodeFrames:
    """Apply the existing BEV and telemetry overlays before GIF encoding."""

    def __init__(self, host, route, directory: Path):
        self.host = host
        self.route_xy = route.centerline
        self.directory = directory
        self.records: list[dict[str, Any]] = []
        x_min, x_max, y_min, y_max = host.current_map.road_network.get_bounding_box()
        span = max(x_max - x_min, y_max - y_min, 1.0) + 12
        self.view = {
            "mode": "topdown", "window": False, "screen_record": False, "num_stack": 10,
            "screen_size": SCREEN_SIZE, "film_size": (600, 600),
            "camera_position": ((x_min + x_max) / 2, (y_min + y_max) / 2),
            "scaling": min(SCREEN_SIZE) / span, "draw_target_vehicle_trajectory": True,
            "history_smooth": 4,
        }

    def capture(self, telemetry, history, preview=None) -> None:
        from PIL import Image

        frame = self.host.render(**self.view)
        frame = overlay_lookahead_bev(
            frame, self.host.top_down_renderer, route_xy=self.route_xy, preview_goal_xy=preview
        )
        panel = compose_telemetry_panel(
            self.decorate_map(frame), telemetry, history, decision_lookahead_valid=preview is not None,
        )
        image = self.decorate_panel(Image.fromarray(panel), telemetry)
        name = f"frame_{telemetry['step']:04d}.png"
        image.save(self.directory / name, compress_level=1)
        self.records.append({"step": telemetry["step"], "executed": True, "frame": name})

    def decorate_map(self, frame):
        return frame

    def decorate_panel(self, image, telemetry):
        return image

    def save(self, destination: Path, dt: float) -> dict[str, Any]:
        result = render_rollout_gif(self.records, self.directory, destination, dt)
        if result.status != "complete":
            raise RuntimeError(f"GIF {destination.name} failed: {result.errors}")
        return {key: result.metadata[key] for key in (
            "gif_frame_count", "source_frame_count", "duration_ms", "total_duration_seconds",
            "correspondence",
        )}


def _reset_panel(row, timing, horizon):
    return {
        "step": 0, "horizon": horizon, "sim_time_seconds": 0.0, "interval_start_seconds": 0.0,
        "physics_hz": timing.physics_hz, "control_hz": timing.control_hz, "speed_km_h": row["speed_kmh"],
        "speed_m_s": row["speed_kmh"] / 3.6, "action_id": "—", "action_label": "Initial state",
        "applied_steering": 0.0, "applied_throttle_brake": 0.0, "action_switch_count": 0,
        "action_switches_per_second": 0.0, "step_reward": 0.0, "cumulative_reward": 0.0, "status": "RESET",
    }


def _rollout(model, env, case: Case, frame_directory: Path | None):
    host = env.unwrapped
    discrete = bool(host.config["discrete_action"])
    decode_action = decode_discrete_action if discrete else decode_continuous_action
    timing = derive_timing(host.config)
    dt = timing.action_duration_seconds
    horizon = int(host.config["horizon"])
    observation, info = env.reset(seed=EVALUATION_SEED)
    if int(info["env_seed"]) != case.map_seed:
        raise RuntimeError(f"{case.id}: unexpected reset seed {info['env_seed']}")
    if case.target_lane_number is not None and env.geometry.lane_index[-1] != case.target_lane_number:
        raise RuntimeError(f"{case.id}: unexpected reset lane {env.geometry.lane_index}")
    reset_state = np.asarray(observation).tolist()
    rows = [_record(info, case, step=0, dt=dt, reward=None,
                    terminated=False, truncated=False, vehicle=host.agent)]
    if not math.isclose(rows[0]["speed_kmh"], case.speed_kmh, abs_tol=1e-4):
        raise RuntimeError(f"{case.id}: reset did not produce the requested speed: {rows[0]['speed_kmh']}")
    history_length = math.ceil(ACTION_HISTORY_SECONDS / dt)
    tracker = ActionSwitchTracker(history_length=history_length) if discrete else None
    history = deque(maxlen=history_length)
    frames = EpisodeFrames(host, env.geometry, frame_directory) if frame_directory is not None else None
    if frames is not None:
        frames.capture(_reset_panel(rows[0], timing, horizon), [])
    accumulated = 0.0
    while True:
        action, _ = model.predict(observation, deterministic=True)
        decoded = decode_action(action, host.config)
        observation, reward, terminated, truncated, info = env.step(action)
        reward = float(reward)
        accumulated += reward
        step = len(rows)
        rows.append(_record(info, case, step=step, dt=dt, reward=reward, terminated=bool(terminated),
                            truncated=bool(truncated), vehicle=host.agent, decoded_action=decoded))
        if frames is not None:
            switches, rate = tracker.observe(decoded.action_id, sim_time_seconds=step * dt) if tracker else (0, 0.0)
            telemetry = make_step_telemetry(
                episode=1, scenario_seed=case.map_seed, step=step, horizon=horizon, timing=timing,
                decoded_action=decoded, info=info, reward=reward, cumulative_reward=accumulated,
                terminated=terminated, truncated=truncated, road=read_runtime_road_metrics(host.agent),
                action_switch_count=switches, action_switches_per_second=rate,
            )
            preview = info["lookahead_learning"]["pre_step"]["preview"]
            history.append(decoded)
            frames.capture(telemetry, history, preview["q_xy"] if preview["preview_valid"] else None)
        if terminated or truncated:
            break
    reason = _termination_reason(terminated=terminated, truncated=truncated, flags=rows[-1])
    episode = summarize_episode(rows, dt=dt, termination_reason=reason)
    return rows, episode, timing, reset_state, frames


def _plot_timeseries(rows, episode, destination: Path, title: str, horizon: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [row["time_s"] for row in rows]
    fig, axes = plt.subplots(6, 1, figsize=(9.6, 9.5), sharex=True, layout="constrained")
    fig.suptitle(title)
    prediction_time = rows[0].get("prediction_reference_time_s")
    error_name = "Prediction error" if prediction_time is None else f"Prediction error ({prediction_time:g} s)"
    error_series = [("prediction_error_m", error_name), ("lateral_offset_m", "Signed lane offset")]
    reward_labels = {}
    if len(rows[0].get("prediction_horizons", ())) > 1:
        error_series.append(("prediction_error_mean_m", "Prediction error (valid-point mean)"))
        reward_labels["prediction"] = "prediction (valid-point mean)"
    dense_rewards = [
        (f"reward_{term}", reward_labels.get(term, term))
        for term in recorded_reward_terms(rows[0]) if term not in {"terminal", "total"}
    ]
    series = (
        (("speed_kmh", "Speed"),),
        (("steering", "Steering"), ("accelerator", "Accelerator"), ("brake", "Brake")),
        (("required_lateral_accel_mps2", "Reference demand"),
         ("measured_lateral_accel_mps2", "Measured signed lateral")),
        error_series,
        dense_rewards,
        (("reward_terminal", "terminal"), ("reward_total", "total")),
    )
    labels = ("Speed [km/h]", "Control [−1…1]", "Lateral accel. [m/s²]", "Error / offset [m]",
              "Dense reward / step", "Reward / step")
    for ax, entries, label in zip(axes, series, labels):
        for key, name in entries:
            ax.plot(t, [float("nan") if row[key] is None else row[key] for row in rows], label=name, lw=1.1)
        for stop in episode["stops"]:
            start = rows[max(0, stop["first_step"] - 1)]["time_s"]
            end = rows[stop["last_step"]]["time_s"]
            ax.axvspan(start, end, color="#c74032", alpha=.12)
        ax.grid(alpha=.22)
        ax.set_ylabel(label)
        ax.legend(loc="upper right", ncol=3, fontsize=8)
    axes[0].set_ylim(0, max(60, math.ceil(max(row["speed_kmh"] for row in rows) / 5) * 5))
    axes[2].axhline(.8, color="#727272", lw=.8, ls=":")
    axes[2].axhline(-.8, color="#727272", lw=.8, ls=":")
    axes[-1].set_xlim(0, horizon)
    axes[-1].set_xlabel("Elapsed simulation time [s] · red band = sustained stop")
    fig.savefig(destination, dpi=145)
    plt.close(fig)


def _plot_trajectory(host, route, rows, episode, destination: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5.6), layout="constrained")
    graph = host.current_map.road_network.graph
    for successors in graph.values():
        for lanes in successors.values():
            for lane in lanes:
                path = np.asarray([lane.position(s, 0) for s in np.linspace(
                    0.0, lane.length, max(2, math.ceil(lane.length / 2) + 1)
                )])
                ax.plot(*path.T, color="#d3d9e0", lw=.8)
    ax.plot(*route.centerline.T, color="#126d9e", lw=1.5, ls="--", label="Target lane center")
    ax.plot(*route.turn_centerline.T, color="#59a3c2", lw=4, alpha=.6, label="Turn segment")
    ax.plot([r["x_m"] for r in rows], [r["y_m"] for r in rows], color="#233b39", lw=1.25, label="Ego")
    ax.scatter(*route.spawn_position, s=30, marker="o", color="#168655", zorder=5, label="Reset")
    ax.scatter(rows[-1]["x_m"], rows[-1]["y_m"], s=35, marker="x", color="#23283b",
               zorder=5, label="Episode end")
    for index, stop in enumerate(episode["stops"]):
        ax.scatter(*stop["position_xy"], s=44, marker="s", color="#c74032",
                   zorder=5, label="Sustained stop" if index == 0 else None)
    if episode["first_lane_departure_xy"] is not None:
        ax.scatter(*episode["first_lane_departure_xy"], s=45, marker="^", color="#ed8e35",
                   zorder=5, label="First lane departure")
    ax.set(title=title, xlabel="World x [m]", ylabel="World y [m]", aspect="equal")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=.18)
    fig.savefig(destination, dpi=145)
    plt.close(fig)


def _load_policy(checkpoint: Path, algorithm: str = "ppo"):
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.utils import set_random_seed
    from lookahead_learning.checkpoint import validate_lookahead_model_metadata

    set_random_seed(EVALUATION_SEED)
    model = {"ppo": PPO, "sac": SAC}[algorithm].load(str(checkpoint), device="cpu")
    if algorithm == "sac" and not model.policy.squash_output:
        raise RuntimeError(f"{checkpoint}: expected a tanh-squashed SAC policy")
    validate_lookahead_model_metadata(model, base_selection().profile.lookahead_config)
    return model


def _action_space_type() -> str:
    return "Discrete" if base_selection().profile.train_env_config["discrete_action"] else "Box"


def _evaluate(case: Case, root: Path, *, record_media: bool) -> dict[str, Any]:
    from stable_baselines3.common.utils import check_for_correct_spaces

    directory = root / "evaluation" / case.id
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "result.json"
    sha256 = _sha256_file(case.checkpoint)
    if case.expected_sha256 and case.expected_sha256 != sha256:
        raise RuntimeError(f"{case.id}: ZIP does not match training metadata")
    metadata = case.metadata(root)
    action_space_type = _action_space_type()
    progress_reward_mode = metadata.get("progress_reward_mode", "current_lane")
    arrival_reward_enabled = metadata.get("arrival_reward_enabled", True)
    arrival_reward_mode = metadata.get("arrival_reward_mode")
    cached_metrics = None
    if destination.is_file():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if (existing.get("metrics_version") == METRICS_VERSION and existing.get("model_sha256") == sha256
                and existing.get("algorithm", "PPO").lower() == case.algorithm
                and existing.get("action_space_type", "Discrete") == action_space_type
                and existing.get("progress_reward_mode", "current_lane") == progress_reward_mode
                and existing.get("use_lateral_reward") == metadata.get("use_lateral_reward")
                and existing.get("arrival_reward_enabled", True) is arrival_reward_enabled
                and existing.get("arrival_reward_mode") == arrival_reward_mode
                and existing.get("heading_reward") == metadata.get("heading_reward")
                and existing.get("start_lane_center_coef", 0.0) == metadata.get("start_lane_center_coef", 0.0)
                and existing.get("speed_reward_lambda_over") == metadata.get("speed_reward_lambda_over")
                and all(existing.get(k) == v for k, v in metadata.items())
                and (root / existing["step_trace"]).is_file()):
            if not record_media or all(existing[k] and (root / existing[k]).is_file()
                                       for k in ("gif", "trajectory_plot", "timeseries_plot")):
                return existing
            cached_metrics = existing
    start = time.monotonic()
    model = _load_policy(case.checkpoint, case.algorithm)
    env = case.make_env()
    gif = timeseries = trajectory = gif_verification = None
    try:
        check_for_correct_spaces(env, model.observation_space, model.action_space)
        if type(env.action_space).__name__ != action_space_type:
            raise RuntimeError(f"{case.id}: unexpected action space {env.action_space}")
        if model.get_vec_normalize_env() is not None:
            raise RuntimeError(f"{case.id}: unexpected VecNormalize")
        with TemporaryDirectory(prefix="scs-transfer-frames-") as scratch:
            rows, episode, timing, reset_state, frames = _rollout(
                model, env, case, Path(scratch) if record_media else None,
            )
            if cached_metrics is not None:
                reference_rows = _read_step_trace(root, cached_metrics)
                if "action_space_type" not in cached_metrics:
                    # Discrete traces from before this field already record the integer ID.
                    comparison_rows = [{key: value for key, value in row.items() if key != "requested_action"}
                                       for row in rows]
                else:
                    comparison_rows = rows
                if reset_state != cached_metrics["initial_observation"] or _json_value(comparison_rows) != reference_rows:
                    raise RuntimeError(f"{case.id}: representative media rollout differs from saved evaluation")
            if frames is not None:
                gif = directory / "episode_0001.gif"
                timeseries = directory / "timeseries.png"
                trajectory = directory / "trajectory.png"
                gif_verification = frames.save(gif, timing.action_duration_seconds)
                title = f"{case.id} · {episode['termination_reason']} · episode 1"
                _plot_timeseries(rows, episode, timeseries, title,
                                 env.unwrapped.config["horizon"] * timing.action_duration_seconds)
                _plot_trajectory(env.unwrapped, env.geometry, rows, episode, trajectory, title)
    finally:
        env.close()
    if _sha256_file(case.checkpoint) != sha256:
        raise RuntimeError(f"{case.id}: checkpoint changed during evaluation")
    step_trace = directory / "steps.jsonl.gz"
    media = {
        name: path.relative_to(root).as_posix() if path is not None else None
        for name, path in (("gif", gif), ("timeseries_plot", timeseries), ("trajectory_plot", trajectory))
    }
    outcome = episode["termination_reason"]
    representative = {k: episode[k] for k in ("episode", "termination_reason", "turn_stop",
                                               "lane_departure", "total_reward", "success")}
    representatives = [{**representative, **media, "outcome": outcome,
                        "gif_verification": gif_verification}] if record_media else []
    if cached_metrics is not None:
        result = {**cached_metrics, **media, "representatives": representatives}
        _write_json(destination, result)
        return result

    tmp = step_trace.with_name("steps.jsonl.gz.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=4) as file:
        for row in rows:
            _write_jsonl_record(file, row)
    tmp.replace(step_trace)
    result = {
        **metadata, **aggregate_episodes([episode]), **media,
        "metrics_version": METRICS_VERSION, "model_sha256": sha256, "action_space_type": action_space_type,
        "deterministic": True, "evaluation_seed": EVALUATION_SEED, "status": "success",
        "vec_observation_normalization": False, "vec_reward_normalization": False,
        "physics_dt_s": timing.physics_step_seconds, "control_dt_s": timing.action_duration_seconds,
        "episodes": [episode], "phase_rewards": reward_windows(rows, episode, timing.action_duration_seconds),
        "representatives": representatives,
        "step_trace": step_trace.relative_to(root).as_posix(), "initial_observation": reset_state,
        "elapsed_seconds": time.monotonic() - start,
    }
    _write_json(destination, result)
    return result


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict))
                          else value for key, value in row.items()} for row in rows)
    temporary.replace(path)


def _read_step_trace(root: Path, result: dict[str, Any]) -> list[dict[str, Any]]:
    with gzip.open(root / result["step_trace"], "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def _matched_stop_rewards(root: Path, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare observed stop rewards with moving runs at the same route position."""

    groups: dict[tuple, list[dict[str, Any]]] = {}
    for result in results:
        if result["stage"] != "diagnostics":
            key = (result["map"], result["map_seed"], result["evaluation_initial_speed_kmh"])
            groups.setdefault(key, []).append(result)
    comparisons = []
    for (map_name, seed, initial_speed), group in groups.items():
        stopped = [result for result in group if result["episodes"][0]["stops"]]
        if not stopped:
            continue
        traces = {result["case_id"]: _read_step_trace(root, result) for result in group}
        for source in stopped:
            stop_positions = {(max(1, stop["first_step"]), stop["last_step"]): stop["region"]
                              for stop in source["episodes"][0]["stops"]}
            for window in source["phase_rewards"]:
                if window["phase"] != "stopped":
                    continue
                stop_region = stop_positions[(window["start_step"], window["end_step"])]
                stop_end = traces[source["case_id"]][window["end_step"]]
                low = min(window["start_s_m"], window["end_s_m"]) - 2.5
                high = max(window["start_s_m"], window["end_s_m"]) + 2.5
                for target in group:
                    if target["case_id"] == source["case_id"]:
                        continue
                    moving = [
                        row for row in traces[target["case_id"]]
                        if row["step"] > 0 and row["region"] == window["region"] and row["on_route_road"]
                        and low <= row["route_s_m"] <= high and row["speed_kmh"] >= STOP_SPEED_KMH
                    ]
                    comparison = {
                        "map": map_name, "map_seed": seed, "initial_speed_kmh": initial_speed,
                        "stopped_case": source["case_id"], "moving_case": target["case_id"],
                        "comparison_status": "observed" if moving else "no_moving_sample_in_window",
                        "stop_region": stop_region, "matched_physical_region": window["region"],
                        "matched_s_min_m": low, "matched_s_max_m": high,
                        "stopped_start_s_m": window["start_s_m"], "stopped_end_s_m": window["end_s_m"],
                        "stopped_start_x_m": window["start_x_m"], "stopped_start_y_m": window["start_y_m"],
                        "stopped_end_x_m": stop_end["x_m"], "stopped_end_y_m": stop_end["y_m"],
                        "stopped_start_step": window["start_step"], "stopped_end_step": window["end_step"],
                        "stopped_start_time_s": window["start_time_s"], "stopped_end_time_s": window["end_time_s"],
                        "stopped_seconds": window["seconds"],
                        "stopped_steps": window["steps"], "stopped_mean_speed_kmh": window["mean_speed_kmh"],
                        "stopped_start_speed_kmh": window["start_speed_kmh"],
                        "stopped_end_speed_kmh": window["end_speed_kmh"],
                        "moving_start_s_m": moving[0]["route_s_m"] if moving else None,
                        "moving_end_s_m": moving[-1]["route_s_m"] if moving else None,
                        "moving_start_step": moving[0]["step"] if moving else None,
                        "moving_end_step": moving[-1]["step"] if moving else None,
                        "moving_samples": len(moving),
                        "moving_seconds": len(moving) * target["control_dt_s"],
                        "moving_mean_speed_kmh": (
                            math.fsum(row["speed_kmh"] for row in moving) / len(moving) if moving else None
                        ),
                    }
                    for label, row in (("start", moving[0] if moving else None),
                                       ("end", moving[-1] if moving else None)):
                        for key in ("x_m", "y_m", "time_s", "speed_kmh"):
                            comparison[f"moving_{label}_{key}"] = row[key] if row is not None else None
                    reward_sample = {**stop_end, **traces[target["case_id"]][0]}
                    for term in recorded_reward_terms(reward_sample):
                        if term in OPTIONAL_REWARD_TERMS:
                            stopped_sum = window.get(f"reward_{term}_sum", 0.0)
                            stopped_mean = window.get(f"reward_{term}_mean", 0.0)
                            values = [row.get(f"reward_{term}", 0.0) for row in moving]
                        else:
                            stopped_sum = window[f"reward_{term}_sum"]
                            stopped_mean = window[f"reward_{term}_mean"]
                            values = [row[f"reward_{term}"] for row in moving]
                        moving_sum = math.fsum(values) if values else None
                        moving_mean = moving_sum / len(moving) if moving_sum is not None else None
                        comparison[f"stopped_{term}_sum"] = stopped_sum
                        comparison[f"stopped_{term}_mean"] = stopped_mean
                        comparison[f"moving_{term}_sum"] = moving_sum
                        comparison[f"moving_{term}_mean"] = moving_mean
                        comparison[f"stopped_minus_moving_{term}_mean"] = (
                            stopped_mean - moving_mean if moving_mean is not None else None
                        )
                    comparisons.append(comparison)
    return comparisons


def _rebuild_indexes(directory: Path) -> list[dict[str, Any]]:
    results = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted(directory.glob("*/result.json"))]
    results = [result for result in results if result.get("metrics_version") == METRICS_VERSION]
    final_rows, diagnostics, episodes, endings, rewards = [], [], [], [], []
    for result in results:
        metadata = {key: result[key] for key in ("case_id", "stage", "experiment_id",
                                                   "map", "map_seed", "classification", "sxs_timesteps")}
        if "x_timesteps" in result:
            metadata["x_timesteps"] = result["x_timesteps"]
        scalar = {key: value for key, value in result.items()
                  if value is None or isinstance(value, (int, float, bool, str))}
        scalar["training_map_seeds"] = result["training_map_seeds"]
        scalar["pretraining_map_seeds"] = result["pretraining_map_seeds"]
        (diagnostics if result["stage"] == "diagnostics" else final_rows).append(scalar)
        episodes.extend({**metadata, **episode} for episode in result["episodes"])
        for reason, count in result["termination_reason_counts"].items():
            endings.append({**metadata, "termination_reason": reason, "count": count,
                            "rate": count / result["evaluation_episodes"]})
        rewards.extend({**metadata, **window} for window in result["phase_rewards"])
    for filename, rows in (("summary.csv", final_rows), ("diagnostics.csv", diagnostics),
                           ("episodes.csv", episodes), ("termination_reasons.csv", endings),
                           ("phase_rewards.csv", rewards)):
        _csv(directory / filename, rows)
    _csv(directory / "matched_stop_rewards.csv", _matched_stop_rewards(directory.parent, results))
    _csv(directory / "checkpoint_comparisons.csv", _deterioration_pairs(results))
    return results


def _terminal_stop(episode: dict[str, Any]) -> dict[str, Any] | None:
    if not episode["stopped_until_timeout"]:
        return None
    return next((stop for stop in episode["stops"] if stop["last_step"] == episode["episode_length"]
                 and stop["region"] in {"initial", "before", "turn"}), None)


def _deterioration_pairs(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Choose the last observed deterioration of each kind for each condition."""

    histories: dict[tuple, list[dict[str, Any]]] = {}
    for result in results:
        key = (result["experiment_id"], result["map"], result["map_seed"],
               result["evaluation_initial_speed_kmh"])
        histories.setdefault(key, []).append(result)
    comparisons = []
    for (experiment, map_name, seed, speed), history in histories.items():
        latest_pass = None
        latest_entry = None
        latest_diagnostic_entry = None
        pairs = {}
        ranked = sorted(history, key=lambda row: row.get("x_timesteps", row["scs_timesteps"] + row["sxs_timesteps"]))
        for result in ranked:
            episode = result["episodes"][0]
            entered = episode["turn_enter_speed_kmh"] is not None
            if episode["turn_stop"] and latest_pass is not None:
                pairs["turn_pass_to_turn_stop"] = (latest_pass, result)
            if _terminal_stop(episode) is not None and latest_entry is not None:
                pairs["turn_entry_to_stopped_timeout"] = (latest_entry, result)
            if result["stage"] == "diagnostics":
                if entered:
                    latest_diagnostic_entry = result
            elif latest_diagnostic_entry is not None and not entered and episode["termination_reason"] == "out_of_road":
                pairs["turn_entry_to_pre_turn_out_of_road"] = (latest_diagnostic_entry, result)
            if episode["turn_pass"] and not episode["turn_stop"]:
                latest_pass = result
            if entered and not episode["stopped_until_timeout"]:
                latest_entry = result
        for kind, (before, after) in pairs.items():
            before_episode = before["episodes"][0]
            after_episode = after["episodes"][0]
            stop = _terminal_stop(after_episode)
            comparisons.append({
                "comparison_kind": kind, "experiment_id": experiment, "map": map_name, "map_seed": seed,
                "evaluation_initial_speed_kmh": speed,
                "before_case_id": before["case_id"], "after_case_id": after["case_id"],
                "before_scs_timesteps": before["scs_timesteps"], "after_scs_timesteps": after["scs_timesteps"],
                "before_sxs_timesteps": before["sxs_timesteps"], "after_sxs_timesteps": after["sxs_timesteps"],
                **({"before_x_timesteps": before["x_timesteps"], "after_x_timesteps": after["x_timesteps"]}
                   if map_name == "X" else {}),
                "before_entered_turn": before_episode["turn_enter_speed_kmh"] is not None,
                "after_entered_turn": after_episode["turn_enter_speed_kmh"] is not None,
                "before_turn_pass": before_episode["turn_pass"], "after_turn_pass": after_episode["turn_pass"],
                "before_termination_reason": before_episode["termination_reason"],
                "after_termination_reason": after_episode["termination_reason"],
                "after_terminal_stop_region": stop["region"] if stop is not None else None,
                "after_terminal_stop_first_step": stop["first_step"] if stop is not None else None,
                "after_terminal_stop_route_s_m": stop["route_s_m"] if stop is not None else None,
                "before_gif": before["gif"], "after_gif": after["gif"],
            })
    return comparisons


def _deteriorating_checkpoints(cases: list[Case], results: list[dict[str, Any]]) -> list[Case]:
    """Generate media for selected intermediate cases, with each case rendered once."""

    by_id = {case.id: case for case in cases if case.stage == "diagnostics"}
    selected = {}
    for pair in _deterioration_pairs(results):
        for key in ("before_case_id", "after_case_id"):
            case_id = pair[key]
            if case_id in by_id:
                selected[case_id] = by_id[case_id]
    return list(selected.values())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--model", choices=CONDITIONS, nargs="+")
    scope.add_argument("--a-only", action="store_true", help="evaluate only the four A-series intersection models")
    parser.add_argument("--diagnostics", action="store_true",
                        help="also evaluate intermediate checkpoints and any pre-fine-tuning P baselines")
    args = parser.parse_args(argv)
    args.model = args.model or (A_IDS if args.a_only else list(CONDITIONS))
    root = args.output_dir.resolve()
    directory = root / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".evaluation.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _evaluate_selected(args, root, directory)


def _evaluate_selected(args, root: Path, directory: Path) -> int:
    models = list(dict.fromkeys(args.model))
    cases, missing = _cases(root, models, args.diagnostics)
    a_only = args.a_only or (set(models).issubset(A_IDS) and any(case.algorithm == "sac" for case in cases))

    import torch
    torch.set_num_threads(1)
    failures = {}
    for case in sorted(cases, key=lambda condition: condition.stage == "diagnostics"):
        try:
            result = _evaluate(case, root, record_media=case.stage != "diagnostics")
            print(f"{case.id} steps={result['mean_episode_length']:.0f} "
                  f"end={result['episodes'][0]['termination_reason']} "
                  f"reward={result['mean_total_reward']:.3f}", flush=True)
        except Exception as exc:
            failures[case.id] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
    results = _rebuild_indexes(directory)
    for case in _deteriorating_checkpoints(cases, results):
        try:
            _evaluate(case, root, record_media=True)
        except Exception as exc:
            failures[case.id] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
    results = _rebuild_indexes(directory)
    if a_only:
        results = [result for result in results if result["experiment_id"] in A_IDS]
    included = set(models) | {result["experiment_id"] for result in results if result["stage"] != "diagnostics"}
    expected = sum((len(SCS_SEEDS) if name == "P" or CONDITIONS[name].pretrained else 0)
                   + (name != "P") for name in included)
    _write_json(directory / "status.json", {
        "missing_requested_models": missing, "failed_cases": failures,
        "completed_final_cases": sorted(result["case_id"] for result in results if result["stage"] != "diagnostics"),
        "completed_diagnostic_cases": sorted(result["case_id"] for result in results if result["stage"] == "diagnostics"),
        "evaluation_episodes_per_condition": EVALUATION_EPISODES,
        "expected_final_conditions": expected,
        "deterministic": True,
    })
    return int(bool(missing or failures))


if __name__ == "__main__":
    raise SystemExit(main())
