"""Verify repeatability of saved final evaluations without changing their episode count."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .environment import make_env
from .evaluate import (
    A_IDS,
    CONDITIONS,
    DEFAULT_OUTPUT,
    METRICS_VERSION,
    SCS_SEEDS,
    Case,
    _action_space_type,
    _cases,
    _csv,
    _load_policy,
    _read_step_trace,
    _rollout,
    _sha256_file,
)

REPLAY_CHECK_VERSION = 3
POSITION_TOLERANCE_M = 1e-6
OBSERVATION_TOLERANCE = 1e-7
REWARD_TOLERANCE = 1e-8


def _end_road_checks(env, row: dict[str, Any]) -> dict[str, Any]:
    """Read the final vehicle state before closing the simulator."""

    host = env.unwrapped
    vehicle = host.agent
    config = host.config
    on_lane = bool(vehicle.on_lane)
    out_of_route = bool(vehicle.out_of_route)
    white_line = bool(vehicle.on_white_continuous_line)
    yellow_line = bool(vehicle.on_yellow_continuous_line)
    broken_line = bool(vehicle.on_broken_line)
    sidewalk = bool(vehicle.crash_sidewalk)
    # Mirror the independent/grouped branches of the installed MetaDrive
    # predicate and keep all true branch inputs, including simultaneous ones.
    active = []
    if not on_lane:
        active.append("not_on_lane")
    if config["out_of_route_done"]:
        if out_of_route:
            active.append("out_of_route")
    elif config["on_continuous_line_done"]:
        active.extend(name for name, value in (
            ("on_yellow_continuous_line", yellow_line),
            ("on_white_continuous_line", white_line),
            ("crash_sidewalk", sidewalk),
        ) if value)
    if config["on_broken_line_done"] and broken_line:
        active.append("on_broken_line")
    native = bool(host._is_out_of_road(vehicle))
    if bool(active) != native or native != row["out_of_road"]:
        raise RuntimeError("Final road inputs disagree with MetaDrive predicate or episode info")

    geometry = env.geometry
    measured = geometry.measure(vehicle.position)
    segment = measured.segment_index
    lane = geometry.path.lanes[segment]
    local_s = measured.route_s_m - geometry.path.lane_starts[segment]
    width = float(lane.width_at(local_s))
    return {
        "end_vehicle_on_lane": on_lane,
        "end_vehicle_out_of_route": out_of_route,
        "end_vehicle_on_white_continuous_line": white_line,
        "end_vehicle_on_yellow_continuous_line": yellow_line,
        "end_vehicle_on_broken_line": broken_line,
        "end_vehicle_crash_sidewalk": sidewalk,
        "end_vehicle_contacts": sorted(vehicle.contact_results),
        "out_of_road_done": bool(config["out_of_road_done"]),
        "out_of_route_done": bool(config["out_of_route_done"]),
        "on_continuous_line_done": bool(config["on_continuous_line_done"]),
        "on_broken_line_done": bool(config["on_broken_line_done"]),
        "end_native_out_of_road": native,
        "end_active_out_of_road_inputs": active,
        "end_in_target_lane": row["in_target_lane"],
        "end_target_lane_center_offset_m": row["lateral_offset_m"],
        "end_target_lane_width_m": width,
        "end_target_lane_center_tolerance_m": width / 2 * (1 + geometry.tolerance_ratio),
    }


def _replay(root: Path, case: Case, original: dict[str, Any]) -> dict[str, Any]:
    from stable_baselines3.common.utils import check_for_correct_spaces

    reference = _read_step_trace(root, original)
    model = _load_policy(case.checkpoint, case.algorithm)
    env = make_env(case.map_name, (case.map_seed,), case.speed_kmh)
    try:
        check_for_correct_spaces(env, model.observation_space, model.action_space)
        replay, episode, _timing, observation, _frames = _rollout(model, env, case, None)
        end_checks = _end_road_checks(env, replay[-1])
    finally:
        env.close()
    if _sha256_file(case.checkpoint) != original["model_sha256"]:
        raise RuntimeError("model ZIP changed during replay")

    initial = np.asarray(original["initial_observation"])
    replay_initial = np.asarray(observation)
    same_initial_shape = initial.shape == replay_initial.shape
    initial_error = float(np.max(np.abs(replay_initial - initial))) if same_initial_shape else None
    same_length = len(reference) == len(replay)
    action_field = "requested_action" if original.get("action_space_type") == "Box" else "action_id"
    differing_actions = []
    applied_mismatches = 0
    for expected, observed in zip(reference, replay):
        if expected[action_field] != observed[action_field]:
            differing_actions.append(observed["step"])
        if any(expected[field] != observed[field] for field in ("steering", "accelerator", "brake")):
            applied_mismatches += 1
    first_mismatch = next(iter(differing_actions), None)
    if first_mismatch is None and not same_length:
        first_mismatch = min(len(reference), len(replay))
    action_equal = same_length and not differing_actions
    applied_equal = same_length and not applied_mismatches
    position_error = max(math.hypot(observed["x_m"] - expected["x_m"],
                                    observed["y_m"] - expected["y_m"])
                         for expected, observed in zip(reference, replay))
    original_return = float(original["episodes"][0]["total_reward"])
    replay_return = float(episode["total_reward"])
    reward_difference = abs(original_return - replay_return)
    step_reward_error = max(
        (abs(expected["reward_total"] - observed["reward_total"])
         for expected, observed in zip(reference[1:], replay[1:])),
        default=None,
    )
    original_termination = original["episodes"][0]["termination_reason"]
    replay_termination = episode["termination_reason"]
    termination_equal = original_termination == replay_termination
    original_offset = reference[-1]["lateral_offset_m"]
    offset_difference = abs(original_offset - end_checks["end_target_lane_center_offset_m"])
    out_of_road_equal = reference[-1]["out_of_road"] == end_checks["end_native_out_of_road"]
    matches = (
        action_equal and applied_equal and termination_equal
        and initial_error is not None and initial_error <= OBSERVATION_TOLERANCE
        and position_error <= POSITION_TOLERANCE_M
        and reward_difference <= REWARD_TOLERANCE
        and step_reward_error is not None and step_reward_error <= REWARD_TOLERANCE
        and out_of_road_equal and offset_difference <= POSITION_TOLERANCE_M
    )
    return {
        "verification_status": "complete",
        "replay_matches": matches,
        "reset_observation_exact": bool(same_initial_shape and initial_error == 0.0),
        "reset_observation_max_abs_difference": initial_error,
        "action_sequence_exact": action_equal,
        "action_mismatch_count": len(differing_actions) + abs(len(reference) - len(replay)),
        "first_differing_action_step": first_mismatch,
        "applied_action_sequence_exact": applied_equal,
        "applied_action_mismatch_count": applied_mismatches + abs(len(reference) - len(replay)),
        "reference_steps": len(reference) - 1,
        "replay_steps": len(replay) - 1,
        "trajectory_exact": same_length and position_error == 0.0,
        "trajectory_max_error_m": position_error,
        "reference_total_reward": original_return,
        "replay_total_reward": replay_return,
        "reward_exact": reward_difference == 0.0,
        "reward_abs_difference": reward_difference,
        "step_reward_max_abs_difference": step_reward_error,
        "reference_termination_reason": original_termination,
        "replay_termination_reason": replay_termination,
        "termination_reason_equal": termination_equal,
        "reference_end_out_of_road": reference[-1]["out_of_road"],
        "reference_end_target_lane_center_offset_m": original_offset,
        "end_out_of_road_equal": out_of_road_equal,
        "end_target_lane_center_offset_difference_m": offset_difference,
        **end_checks,
    }


def _read_previous(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as file:
        return {row["case_id"]: row for row in csv.DictReader(file)}


def _verify_case(
    root: Path, case: Case, original: dict[str, Any],
    result_sha256: str, previous: dict[str, Any],
) -> dict[str, Any]:
    checkpoint_sha = _sha256_file(case.checkpoint)
    if not checkpoint_sha == original["model_sha256"] == case.expected_sha256:
        raise RuntimeError("evaluation and training model ZIP hashes differ")
    for key, value in case.metadata(root).items():
        if original[key] != value:
            raise RuntimeError(f"replay case metadata does not match saved evaluation: {key}")
    if original.get("algorithm", "PPO").lower() != case.algorithm:
        raise RuntimeError("reference algorithm does not match the saved model configuration")
    if original["evaluation_episodes"] != 1 or not original["deterministic"]:
        raise RuntimeError("expected one deterministic reference episode")
    if original.get("action_space_type", "Discrete") != _action_space_type():
        raise RuntimeError("reference action space does not match the active profile")
    input_hashes = {
        "model_sha256": checkpoint_sha,
        "reference_trace_sha256": _sha256_file(root / original["step_trace"]),
        "reference_result_sha256": result_sha256,
    }
    if (previous.get("verification_status") == "complete"
            and previous.get("replay_matches") == "True"
            and previous.get("replay_check_version") == str(REPLAY_CHECK_VERSION)
            and all(previous.get(key) == value for key, value in input_hashes.items())):
        return previous
    start = time.monotonic()
    return {
        "case_id": case.id,
        **({"algorithm": "SAC"} if case.algorithm == "sac" else {}),
        "experiment_id": case.experiment,
        "map": case.map_name,
        "map_seed": case.map_seed,
        "evaluation_initial_speed_kmh": case.speed_kmh,
        **input_hashes,
        "replay_check_version": REPLAY_CHECK_VERSION,
        "included_in_evaluation_metrics": False,
        "observation_tolerance": OBSERVATION_TOLERANCE,
        "position_tolerance_m": POSITION_TOLERANCE_M,
        "reward_tolerance": REWARD_TOLERANCE,
        **_replay(root, case, original),
        "elapsed_seconds": time.monotonic() - start,
    }


def _run(root: Path, path: Path, models: list[str], require_complete: bool) -> int:
    cases, _missing_models = _cases(root, models, diagnostics=False)
    rows = _read_previous(path)
    failures = []
    complete = 0
    for case in cases:
        reference_path = root / "evaluation" / case.id / "result.json"
        if not reference_path.is_file():
            continue
        original = json.loads(reference_path.read_text(encoding="utf-8"))
        if original.get("metrics_version") != METRICS_VERSION:
            continue
        try:
            row = _verify_case(root, case, original, _sha256_file(reference_path), rows.get(case.id, {}))
        except Exception as exc:
            row = {"case_id": case.id, "verification_status": "failed",
                   "error": f"{type(exc).__name__}: {exc}"}
        if row.get("replay_matches") in (True, "True"):
            complete += 1
        else:
            failures.append(case.id)
        rows[case.id] = row
        _csv(path, [rows[key] for key in sorted(rows)])
        print(f"{case.id} verification_status={row['verification_status']} "
              f"replay_matches={row.get('replay_matches')}", flush=True)
    intended = sum((len(SCS_SEEDS) if code == "P" or CONDITIONS[code].pretrained else 0)
                   + (code != "P") for code in models)
    print(f"Replay verification complete for {complete}/{intended} requested final cases.")
    return int(bool(failures or (require_complete and complete != intended)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--model", choices=CONDITIONS, nargs="+")
    scope.add_argument("--a-only", action="store_true", help="verify only the four A-series intersection models")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    models = list(dict.fromkeys(args.model or (A_IDS if args.a_only else CONDITIONS)))
    root = args.output_dir.resolve()
    path = root / "report" / "replay_check.csv"
    path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_num_threads(1)
    with path.with_suffix(".lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _run(root, path, models, args.require_complete)


if __name__ == "__main__":
    raise SystemExit(main())
