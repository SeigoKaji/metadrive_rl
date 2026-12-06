"""Replay Round 10 checkpoints and compare recovery actions from the same observed states."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
import gzip
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path

from .round8_settings import CHECKPOINTS, MAP_SEEDS
from .run_round9 import TARGET_LANES
from .run_round10 import DEFAULT_OUTPUT
from .telemetry import REWARD_TERMS


THRESHOLDS_M = (0.5, 1.0)
HORIZONS = (("2s", 2.0), ("5s", 5.0), ("end", None))
CONTROLLERS = ("as_trained", "brake_hold", "pursuit_15", "policy_steer_15")
CENTER_BAND_M = 0.25
FORWARD_SPEED_KMH = 1.0
FORWARD_PROGRESS_M = 0.01
STOP_SPEED_KMH = 0.2
MAINTENANCE_S = 1.0
REPLAY_TOLERANCE = 1e-5
NUMERIC_REPLAY_FIELDS = (
    "x_m", "y_m", "heading_rad", "speed_kmh", "previous_speed_kmh",
    "route_s_m", "lateral_offset_m", "reward_total", *(f"reward_{term}" for term in REWARD_TERMS if term != "total"),
)
EXACT_REPLAY_FIELDS = (
    "step", "map_seed", "requested_action", "vehicle_lane_index",
    "in_target_lane", "turn_phase", "on_route_road", "terminated", "truncated",
)
TRACE_FIELDS = (
    "step", "x_m", "y_m", "heading_rad", "speed_kmh", "route_s_m", "lateral_offset_m",
    "in_target_lane", "turn_phase", "requested_action", "terminated", "truncated",
    *(f"reward_{term}" for term in REWARD_TERMS),
)


def _state(direction, checkpoint, threshold, case_id, rows):
    row = next((row for row in rows[1:] if abs(row["lateral_offset_m"]) >= threshold), None)
    if row is None:
        eligibility = "not_reached"
    elif not row["in_target_lane"]:
        eligibility = "outside_target_lane"
    elif row["terminated"] or row["truncated"]:
        eligibility = "episode_end"
    else:
        eligibility = "eligible"
    state = {
        "direction": direction, "checkpoint": checkpoint, "threshold_m": threshold,
        "case_id": case_id, "eligibility": eligibility,
    }
    keys = ("step", "time_s", "lateral_offset_m", "speed_kmh", "route_s_m", "turn_phase", "in_target_lane")
    state.update({f"start_{key}": row[key] if row is not None else None for key in keys})
    return state


def _validate_replay(actual, expected, case_id):
    peak = dict.fromkeys(NUMERIC_REPLAY_FIELDS, 0.0)
    for live, saved in zip(actual, expected, strict=True):
        for key in EXACT_REPLAY_FIELDS:
            actual_value = live[key]
            if isinstance(actual_value, tuple):
                actual_value = list(actual_value)
            if actual_value != saved[key]:
                raise RuntimeError(f"{case_id}, step {saved['step']}: replay mismatch in {key}")
        for key in NUMERIC_REPLAY_FIELDS:
            if live[key] is None or saved[key] is None:
                if live[key] is not saved[key]:
                    raise RuntimeError(f"{case_id}, step {saved['step']}: replay mismatch in {key}")
                continue
            difference = abs(live[key] - saved[key])
            if not difference <= REPLAY_TOLERANCE:
                raise RuntimeError(f"{case_id}, step {saved['step']}: replay mismatch in {key}, delta={difference}")
            peak[key] = max(peak[key], difference)
    return peak


def _replay_branch(model, case, source, start_step, controller, initial_observation):
    import numpy as np

    from stable_baselines3.common.utils import check_for_correct_spaces

    from .evaluate import _rollout
    from .from_rest_control_probe import LOOKAHEAD_M, TARGET_SPEED_KMH, ProbePolicy

    class BranchPolicy:
        def __init__(self, probe):
            self.probe = probe
            self.step = 0
            self.start_observation = None

        def predict(self, observation, deterministic):
            self.step += 1
            if self.step <= start_step:
                return np.asarray(source[self.step]["requested_action"], dtype=np.float32), None
            if self.step == start_step + 1:
                self.start_observation = np.asarray(observation).copy()
            if controller == "brake_hold":
                return np.array([0, -1], dtype=np.float32), None
            return self.probe.predict(observation, deterministic)

    with closing(case.make_env()) as env:
        check_for_correct_spaces(env, model.observation_space, model.action_space)
        steering = "pursuit" if controller == "pursuit_15" else "policy"
        branch = BranchPolicy(ProbePolicy(model, env, steering, "speed", TARGET_SPEED_KMH, LOOKAHEAD_M))
        rows, episode, timing, obs, _ = _rollout(branch, env, case, None)
        if controller == "brake_hold" and env.unwrapped.agent.enable_reverse:
            raise RuntimeError(f"{case.id}: the full-brake controller requires reverse to be disabled")
    if obs != initial_observation or branch.start_observation is None:
        raise RuntimeError(f"{case.id}: replay reset or branch observation is missing or differs")
    peak = _validate_replay(rows[:start_step + 1], source[:start_step + 1], case.id)
    expected, _ = model.predict(branch.start_observation, deterministic=True)
    if not np.allclose(expected, source[start_step + 1]["requested_action"], rtol=0, atol=REPLAY_TOLERANCE):
        raise RuntimeError(f"{case.id}: original policy action differs at the replayed branch point")
    return rows, episode, timing.action_duration_seconds, branch.start_observation, peak


def _maintained(flags, length):
    return any(flag and sum(1 for _ in group) >= length for flag, group in groupby(flags))


def _window_metrics(rows, branch_step, horizon, gamma, dt, episode):
    cap = len(rows) - 1 if horizon is None else branch_step + round(horizon / dt)
    end = min(cap, len(rows) - 1)
    transitions = rows[branch_step + 1:end + 1]
    previous = rows[branch_step:end]
    center = [row["in_target_lane"] and abs(row["lateral_offset_m"]) <= CENTER_BAND_M for row in transitions]
    forward_center = [reached and row["speed_kmh"] >= FORWARD_SPEED_KMH
                      and row["route_s_m"] - before["route_s_m"] >= FORWARD_PROGRESS_M
                      for reached, row, before in zip(center, transitions, previous, strict=True)]
    first_center = next((row for reached, row in zip(center, transitions, strict=True) if reached), None)
    first_forward = next((row for reached, row in zip(forward_center, transitions, strict=True) if reached), None)
    low_speed = [row["speed_kmh"] <= STOP_SPEED_KMH for row in transitions]
    first_stop = next((row for stopped, row in zip(low_speed, transitions, strict=True) if stopped), None)
    maintenance_steps = math.ceil(MAINTENANCE_S / dt - 1e-9)
    stopped_at_endpoint = len(low_speed) >= maintenance_steps and all(low_speed[-maintenance_steps:])
    window_terminal = end == len(rows) - 1

    def elapsed(row):
        return None if row is None else (row["step"] - branch_step) * dt

    reverse_travel = 0.0
    if first_stop is not None:
        for row, before in zip(transitions, previous, strict=True):
            if row["step"] <= first_stop["step"]:
                continue
            displacement = ((row["x_m"] - before["x_m"]) * math.cos(before["heading_rad"])
                            + (row["y_m"] - before["y_m"]) * math.sin(before["heading_rad"]))
            reverse_travel += max(0.0, -displacement)
    return {
        "executed_steps": len(transitions), "elapsed_s": len(transitions) * dt,
        "termination_reason": episode["termination_reason"] if window_terminal else "window_end",
        "episode_termination_reason": episode["termination_reason"],
        "goal": window_terminal and episode["success"], "end_speed_kmh": rows[end]["speed_kmh"],
        "end_lateral_offset_m": rows[end]["lateral_offset_m"], "end_in_target_lane": rows[end]["in_target_lane"],
        "ever_left_target_lane": any(not row["in_target_lane"] for row in transitions),
        "center_reached": any(center), "first_center_time_s": elapsed(first_center),
        "first_center_speed_kmh": None if first_center is None else first_center["speed_kmh"],
        "center_reached_forward": any(forward_center), "first_forward_center_time_s": elapsed(first_forward),
        "center_maintained_1s": _maintained(center, maintenance_steps),
        "center_maintained_forward_1s": _maintained(forward_center, maintenance_steps),
        "first_stop_time_s": elapsed(first_stop),
        "stopped_at_endpoint_1s": stopped_at_endpoint,
        "stopped_in_target_lane_at_endpoint_1s": stopped_at_endpoint and
        all(row["in_target_lane"] for row in transitions[-maintenance_steps:]),
        "post_stop_reverse_travel_m": reverse_travel if first_stop is not None else None,
        **{f"discounted_{term}": math.fsum(gamma**i * row[f"reward_{term}"] for i, row in enumerate(transitions))
           for term in REWARD_TERMS},
    }


def _probe_course(root, out, direction):
    import numpy as np
    import torch

    from .evaluate import Case, _load_policy, _read_step_trace

    torch.set_num_threads(1)
    seed = MAP_SEEDS[direction]
    run = root / "roach" / direction
    config = json.loads((run / "effective_config.json").read_text(encoding="utf-8"))
    environment = config["environment"]
    gamma, dt = float(config["ppo"]["gamma"]), float(environment["control_dt"])
    if (environment["progress_reward_mode"] != "target_route" or environment["speed_reward_mode"] != "roach"
            or environment["host"]["vehicle_config"]["enable_reverse"] or not 0.0 < gamma < 1.0):
        raise ValueError(f"{run}: expected the Round 10 reward settings with reverse disabled")

    states, results = [], []
    trace_path = out / f"branch_steps_{direction}.jsonl.gz"
    temporary_trace = trace_path.with_suffix(".gz.tmp")
    with gzip.open(temporary_trace, "wt", encoding="utf-8") as trace_file:
        for checkpoint in CHECKPOINTS:
            final = checkpoint == CHECKPOINTS[-1]
            suffix = "-roach" if final else f"-roach-{checkpoint:08d}"
            model_path = run / ("final.zip" if final else f"checkpoints/{checkpoint:08d}.zip")
            case = Case(direction, "X", seed, 0, "diagnostics", model_path, 0, 0, suffix=suffix,
                        target_lane_number=TARGET_LANES[direction])
            path = root / "evaluation" / case.id / "result.json"
            result = json.loads(path.read_text(encoding="utf-8"))
            if (result["status"] != "success" or result["progress_reward_mode"] != "target_route"
                    or result["case_id"] != case.id or result["x_timesteps"] != checkpoint
                    or result["evaluation_seed"] != 0 or not result["deterministic"]
                    or result["profile_sha256"] != environment["source"]["sha256"]):
                raise ValueError(f"{path}: expected the recorded deterministic Round 10 evaluation")
            rows = _read_step_trace(root, result)
            entries = [_state(direction, checkpoint, t, case.id, rows) for t in THRESHOLDS_M]
            states.extend(entries)
            selected = [state for state in entries if state["eligibility"] == "eligible"]
            if not selected:
                continue
            with model_path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != result["model_sha256"]:
                    raise RuntimeError(f"{model_path}: model does not match the recorded evaluation")
            model = _load_policy(model_path)
            for start_step, same_state in groupby(selected, key=lambda state: state["start_step"]):
                samples = list(same_state)
                start_observation = None
                replay_peak = dict.fromkeys(NUMERIC_REPLAY_FIELDS, 0.0)
                branches = {"as_trained": (rows, result["episodes"][0])}
                for controller in CONTROLLERS[1:]:
                    live, episode, measured_dt, observation, peak = _replay_branch(
                        model, case, rows, start_step, controller, result["initial_observation"],
                    )
                    if measured_dt != dt or (start_observation is not None and
                                             not np.array_equal(start_observation, observation)):
                        raise RuntimeError(f"{case.id}: branches do not share the same starting observation and dt")
                    start_observation = observation
                    replay_peak = {key: max(replay_peak[key], peak[key]) for key in replay_peak}
                    branches[controller] = live, episode
                for controller, (trace, episode) in branches.items():
                    identity = {
                        "direction": direction, "case_id": case.id, "checkpoint": checkpoint,
                        "start_step": start_step, "controller": controller,
                    }
                    for row in trace[start_step:]:
                        payload = {**identity, **{key: row[key] for key in TRACE_FIELDS}}
                        trace_file.write(json.dumps(payload, allow_nan=False) + "\n")
                    for label, horizon in HORIZONS:
                        metrics = _window_metrics(trace, start_step, horizon, gamma, dt, episode)
                        for sample in samples:
                            results.append({
                                **sample, "controller": controller, "horizon": label, "gamma": gamma,
                                "replay_verified": True, "replay_max_position_component_error_m":
                                max(replay_peak["x_m"], replay_peak["y_m"]),
                                "replay_max_speed_error_kmh": replay_peak["speed_kmh"],
                                "replay_max_reward_error": replay_peak["reward_total"],
                                **metrics,
                            })
            print(f"{direction} {checkpoint:,}: {len(selected)} threshold state(s) evaluated", flush=True)
    temporary_trace.replace(trace_path)
    return states, results


def _write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT, help="Saved Round 10 output directory")
    root = parser.parse_args().root.resolve()
    profile = root / "input_profile.toml"
    if not profile.is_file():
        parser.error(f"Missing profile: {profile}")
    out = root / "diagnostics/recovery"
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update(SCS_TRANSFER_PROFILE=str(profile), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", MPLCONFIGDIR=str(out / ".mplconfig"), MPLBACKEND="Agg",
                      SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1")
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(_probe_course, root, out, direction) for direction in MAP_SEEDS]
        course_results = [job.result() for job in jobs]
    states = [row for course_states, _ in course_results for row in course_states]
    returns = [row for _, course_returns in course_results for row in course_returns]
    _write_csv(out / "states.csv", states)
    _write_csv(out / "branch_returns.csv", returns)
    print(f"Wrote {len(states)} threshold selections and {len(returns)} scoring windows to {out}", flush=True)


if __name__ == "__main__":
    main()
