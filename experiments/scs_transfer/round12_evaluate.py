"""Replay the Round 12 checkpoints with the Round 11 target-speed pedal."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass
import fcntl
import gzip
from hashlib import file_digest
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .round8_settings import CHECKPOINTS, MAP_SEEDS
from .run_round9 import TARGET_LANES
from .run_round10_lookahead import TRIALS
from .run_round12_fixed_points import CONTROL_CONDITION as CONDITION, CONTROL_ROOT, DEFAULT_OUTPUT as TREATMENT_ROOT


POINT_COUNTS = (5, 15)
FINAL = CHECKPOINTS[-1]
REPLAY_VERSION = 1
BRANCH_REPLAY_DIR = "pedal_intervention"
RESET_REPLAY_DIR = "pedal_from_reset"


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class EpisodeSource:
    root: Path
    route_points: int
    trial: str
    direction: str
    timesteps: int

    @property
    def trial_root(self) -> Path:
        return self.root / CONDITION / self.trial

    @property
    def case_id(self) -> str:
        suffix = "" if self.timesteps == FINAL else f"-{self.timesteps:08d}"
        return f"{self.direction}-X-{MAP_SEEDS[self.direction]}-roach{suffix}"

    def destination(self, output: Path) -> Path:
        return output / "cases" / str(self.route_points) / self.trial / self.direction / f"{self.timesteps:08d}"


def sources(control: Path, treatment: Path, *, points=POINT_COUNTS, trials=TRIALS,
            directions=tuple(MAP_SEEDS), checkpoints=CHECKPOINTS):
    for count in points:
        for trial in trials:
            for direction in directions:
                for step in checkpoints:
                    yield EpisodeSource(control if count == 5 else treatment, count, trial, direction, step)


def load_saved_evaluation(source: EpisodeSource):
    """Read one ordinary evaluation and verify its profile and checkpoint provenance."""
    from lookahead_learning.geometry import ROUTE_POINT_DISTANCES_M

    from .compare_weights import _trace
    from .evaluate import EVALUATION_SEED
    from .round6_report import _require_fields
    from .round8_settings import REQUESTED_TIMESTEPS
    from .run_round12_fixed_points import FIXED_POINT_DISTANCES_M

    trial_root = source.trial_root
    run = trial_root / "roach" / source.direction
    profile_path = trial_root / "input_profile.toml"
    result_path = trial_root / "evaluation" / source.case_id / "result.json"
    trace_path = result_path.with_name("steps.jsonl.gz")
    config_path = run / "effective_config.json"
    summary_path = run / "training_summary.json"
    ledger_path = run / "checkpoints" / f"{source.timesteps:08d}.json"
    checkpoint = run / ("final.zip" if source.timesteps == FINAL else f"checkpoints/{source.timesteps:08d}.zip")

    result = _read_json(result_path)
    config = _read_json(config_path)
    environment = config["environment"]
    summary = _read_json(summary_path)
    ledger = _read_json(ledger_path)
    profile_hash = _sha256(profile_path)
    model_hash = _sha256(checkpoint)
    _require_fields(summary, {
        "status": "success", "actual_stage_timesteps": FINAL, "checkpoints": list(CHECKPOINTS),
        "requested_total_timesteps": REQUESTED_TIMESTEPS, "source_model_sha256": None,
        "trial": source.trial, "smoke": False,
    }, summary_path)
    _require_fields(ledger, {"model_sha256": model_hash}, ledger_path)
    _require_fields(ledger["update"], {"stage_timesteps": source.timesteps}, ledger_path)
    if source.timesteps == FINAL:
        _require_fields(summary, {"model_sha256": model_hash}, summary_path)
    _require_fields(environment["source"], {"sha256": profile_hash}, config_path)
    _require_fields(environment["host"], {"success_reward": 10.0, "out_of_road_penalty": 200.0}, config_path)
    _require_fields(environment, {"arrival_reward_mode": "metadrive", "speed_reward_mode": "roach"}, config_path)
    distances = ROUTE_POINT_DISTANCES_M if source.route_points == 5 else FIXED_POINT_DISTANCES_M
    _require_fields(environment["route_points"], {"distances_m": list(distances)}, config_path)
    if environment.get("target_speed_observation", False):
        raise ValueError(f"{config_path}: unexpected target-speed input")
    _require_fields(result, {
        "status": "success", "case_id": source.case_id, "trial": source.trial, "x_timesteps": source.timesteps,
        "map": "X", "map_seed": MAP_SEEDS[source.direction], "target_lane_number": TARGET_LANES[source.direction],
        "requested_total_timesteps": REQUESTED_TIMESTEPS, "deterministic": True, "evaluation_seed": EVALUATION_SEED,
        "evaluation_episodes": 1, "evaluation_initial_speed_kmh": 0, "action_space_type": "Box",
        "training_device": "cpu", "evaluation_device": "cpu", "vec_observation_normalization": False,
        "vec_reward_normalization": False, "arrival_reward_mode": "metadrive", "comparison_condition": CONDITION,
        "prediction_horizons_s": [1.0, 2.0, 3.0, 4.0, 5.0], "prediction_reward_weight": 0.05,
        "model_sha256": model_hash, "profile_sha256": profile_hash,
        "checkpoint": checkpoint.relative_to(trial_root).as_posix(),
        "step_trace": trace_path.relative_to(trial_root).as_posix(),
    }, result_path)
    if source.route_points == 15:
        _require_fields(result, {"experiment_round": 12, "route_point_distances_m": list(distances)}, result_path)
    episode, = result["episodes"]
    rows = _trace(trial_root, result)
    if (not rows or any(row["episode"] != episode["episode"] for row in rows)
            or not rows[0]["in_target_lane"] or rows[0]["speed_kmh"] != 0.0
            or [len(result["initial_observation"])] != environment["observation_space"]["shape"]):
        raise ValueError(f"{result_path}: inconsistent evaluation episode or reset")

    paths = {"checkpoint": checkpoint, "profile": profile_path, "result": result_path, "trace": trace_path}
    provenance = {
        **{key: str(path) for key, path in paths.items()},
        "model_sha256": model_hash, "profile_sha256": profile_hash,
        "result_sha256": _sha256(result_path), "trace_sha256": _sha256(trace_path),
    }
    return result, rows, provenance


class _RecordedPrefixPolicy:
    """Feed the ordinary rollout's original PPO actions up to the intervention."""

    def __init__(self, model, prefix):
        import numpy as np

        self.model = model
        self.action_space = model.action_space
        self.actions = []
        for step, row in enumerate(prefix, start=1):
            value = row["requested_action"]
            action = np.asarray(value, dtype=self.action_space.dtype)
            if (row["step"] != step or not self.action_space.contains(action)
                    or action.tolist() != value):
                raise ValueError(f"Step {step}: invalid or inexact archived PPO action")
            self.actions.append(action)
        self.position = 0
        self.recomputed_difference_count = 0
        self.max_recomputed_error = np.zeros(len(self.action_space.low))

    def predict(self, observation, deterministic):
        import numpy as np

        action, state = self.model.predict(observation, deterministic=deterministic)
        if self.position == len(self.actions):
            return action, state
        recorded = self.actions[self.position]
        if action.shape != recorded.shape or not np.isfinite(action).all():
            raise ValueError("The checkpoint did not produce a finite two-element PPO action")
        difference = np.abs(action.astype("float64") - recorded.astype("float64"))
        self.max_recomputed_error = np.maximum(self.max_recomputed_error, difference)
        self.recomputed_difference_count += int(np.any(difference != 0))
        self.position += 1
        return recorded.copy(), state


def _replay(source, result, reference, provenance, branch_step, *, from_reset=False, gif=None, recorded_prefix=False):
    import numpy as np
    import torch
    from stable_baselines3.common.utils import check_for_correct_spaces

    from evaluation_results import _json_value
    from . import environment
    from .evaluate import Case, _load_policy, _rollout
    from .round11_followup1_replay import _BranchPolicy, _find_branch, _record_controllers, _validate_saved_rows

    torch.set_num_threads(1)
    profile = Path(provenance["profile"])
    checkpoint = Path(provenance["checkpoint"])
    saved_profile = environment.BASE_PROFILE
    environment.BASE_PROFILE = profile
    environment.base_selection.cache_clear()
    try:
        case = Case(
            source.direction, "X", result["map_seed"], 0, result["stage"], checkpoint, 0, 0,
            target_lane_number=result["target_lane_number"], x_timesteps=source.timesteps,
        )
        model = _load_policy(checkpoint)
        if (not np.array_equal(model.action_space.low, [-1, -1])
                or not np.array_equal(model.action_space.high, [1, 1]) or model.get_vec_normalize_env() is not None):
            raise ValueError(f"{checkpoint}: expected a direct two-action continuous PPO policy")
        prefix_model = _RecordedPrefixPolicy(model, reference[1:branch_step + 1]) if recorded_prefix else model
        with closing(case.make_env()) as env, TemporaryDirectory(prefix="round12-replay-frames-") as scratch:
            check_for_correct_spaces(env, model.observation_space, model.action_space)
            policy = _BranchPolicy(prefix_model, env, branch_step, "policy", "speed", None)
            rows, episode, timing, reset, frames = _rollout(
                policy, env, case, Path(scratch) if gif is not None else None,
            )
            rows = _json_value(rows)
            if (timing.action_duration_seconds != result["control_dt_s"] or reset != result["initial_observation"]
                    or policy.state is None or policy.state["episode_step"] != branch_step
                    or (not from_reset and _find_branch(rows) != branch_step)):
                raise RuntimeError(f"{checkpoint}: replay reset, timing or intervention start differs")
            if env.unwrapped.agent.enable_reverse or env.unwrapped.roach_speed_profile is None:
                raise ValueError(f"{checkpoint}: expected the Roach speed profile and reverse disabled")
            prefix = _validate_saved_rows(reference[:branch_step + 1], rows[:branch_step + 1], str(checkpoint))
            for saved, live in zip(reference[:branch_step + 1], rows[:branch_step + 1], strict=True):
                if "reward_heading" in saved and saved["reward_heading"] != live.get("reward_heading"):
                    raise RuntimeError(f"{checkpoint}, step {saved['step']}: heading reward differs in PPO prefix")
            checks = _record_controllers(rows, policy, env.unwrapped.roach_speed_profile)
            checks["prefix_control_source"] = "checkpoint_inference"
            if recorded_prefix:
                if prefix_model.position != branch_step:
                    raise RuntimeError(f"{checkpoint}: recorded PPO prefix ended at the wrong step")
                checks.update(
                    prefix_control_source="archived_ordinary_requested_action",
                    prefix_control_reason="reproduce_the_archived_rollout_across_cpu_rounding",
                    prefix_action_trace_sha256=provenance["trace_sha256"],
                    prefix_actions_applied=prefix_model.position,
                    prefix_recomputed_action_difference_steps=prefix_model.recomputed_difference_count,
                    prefix_max_recomputed_action_differences=prefix_model.max_recomputed_error.tolist(),
                    branch_state=policy.state,
                )
            if (checks["recorded_applied_steps"] != episode["episode_length"] - branch_step
                    or any(row["requested_action"][0] != row["policy_steering"] for row in rows[branch_step + 1:])):
                raise RuntimeError(f"{checkpoint}: replay changed the steering source or missed pedal commands")
            if frames is not None:
                checks["gif_verification"] = frames.save(gif, timing.action_duration_seconds)
    finally:
        environment.BASE_PROFILE = saved_profile
        environment.base_selection.cache_clear()
    if _sha256(checkpoint) != provenance["model_sha256"]:
        raise RuntimeError(f"{checkpoint}: model changed during replay")
    return rows, episode, {**checks, "compared_prefix_steps": branch_step, "max_saved_row_differences": prefix}


def load_replay(folder: Path, provenance: dict, *, from_reset=False) -> dict:
    data = _read_json(folder / "result.json")
    if (data["replay_version"] != REPLAY_VERSION or data["source"] != provenance
            or data.get("pedal_from_reset", False) is not from_reset):
        raise ValueError(f"{folder}: source, replay version or intervention start differs")
    if data["intervention_applied"] and data["trace_sha256"] != _sha256(folder / "steps.jsonl.gz"):
        raise ValueError(f"{folder}: intervention trace differs")
    return data


def _evaluate_source(source: EpisodeSource, output: Path, *, from_reset=False) -> dict:
    from evaluation_results import _write_json, _write_jsonl_record
    from .round11_followup1_replay import BRANCH_DISTANCE_M, _distance_to_entry, _find_branch

    folder = source.destination(output)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with folder.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result, ordinary_rows, provenance = load_saved_evaluation(source)
        if folder.exists():
            return load_replay(folder, provenance, from_reset=from_reset)

        branch = 0 if from_reset else _find_branch(ordinary_rows)
        actionable = branch is not None and branch < len(ordinary_rows) - 1
        status = "applied" if actionable else "30m_not_reached" if branch is None else "terminal_at_30m"
        checks, episode = None, result["episodes"][0]
        if actionable:
            intervention_rows, episode, checks = _replay(
                source, result, ordinary_rows, provenance, branch, from_reset=from_reset,
            )

        with TemporaryDirectory(dir=folder.parent) as temp:
            staging = Path(temp) / "episode"
            staging.mkdir()
            trace_hash = None
            if actionable:
                path = staging / "steps.jsonl.gz"
                with gzip.open(path, "wt", encoding="utf-8", compresslevel=4) as stream:
                    for row in intervention_rows:
                        _write_jsonl_record(stream, row)
                trace_hash = _sha256(path)
            data = {
                "replay_version": REPLAY_VERSION, "source": provenance, "case_id": source.case_id,
                "route_points": source.route_points, "trial": source.trial, "direction": source.direction,
                "x_timesteps": source.timesteps, "branch_distance_threshold_m": None if from_reset else BRANCH_DISTANCE_M,
                "branch_step": branch,
                "branch_distance_m": None if branch is None else _distance_to_entry(ordinary_rows[branch]),
                "branch_in_target_lane": None if branch is None else ordinary_rows[branch]["in_target_lane"],
                "lane_kept_through_branch": None if branch is None else all(
                    row["in_target_lane"] for row in ordinary_rows[:branch + 1]
                ),
                "intervention_applied": actionable, "intervention_status": status,
                "episode": episode, "verification": checks, "trace_sha256": trace_hash,
            }
            if from_reset:
                data["pedal_from_reset"] = True
            _write_json(staging / "result.json", data)
            staging.rename(folder)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-root", type=Path, default=CONTROL_ROOT)
    parser.add_argument("--treatment-root", type=Path, default=TREATMENT_ROOT)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--route-points", choices=POINT_COUNTS, type=int)
    parser.add_argument("--trial", choices=TRIALS)
    parser.add_argument("--model", choices=MAP_SEEDS)
    parser.add_argument("--checkpoint", choices=("all", "final", *(str(step) for step in CHECKPOINTS)))
    parser.add_argument("--pedal-from-reset", action="store_true", help="Apply the target-speed pedal from the first action of each final policy")
    parser.add_argument("--jobs", choices=(1, 2, 4), type=int, default=2)
    args = parser.parse_args()
    treatment, control = args.treatment_root.resolve(), args.control_root.resolve()
    mode_dir = RESET_REPLAY_DIR if args.pedal_from_reset else BRANCH_REPLAY_DIR
    other_dir = BRANCH_REPLAY_DIR if args.pedal_from_reset else RESET_REPLAY_DIR
    output = (args.output_root or treatment / mode_dir).resolve()
    protected = (control, treatment / CONDITION, (treatment / other_dir).resolve())
    if any(output.is_relative_to(root) or root.is_relative_to(output) for root in protected):
        parser.error("Select an output separate from the ordinary evaluations and the other intervention mode.")
    if args.pedal_from_reset:
        if args.checkpoint not in (None, "final", str(FINAL)):
            parser.error("The pedal-from-reset comparison evaluates only final checkpoints.")
        steps = (FINAL,)
    elif args.checkpoint in (None, "all"):
        steps = CHECKPOINTS
    else:
        steps = (FINAL if args.checkpoint == "final" else int(args.checkpoint),)
    selected = list(sources(
        control, treatment, points=(args.route_points,) if args.route_points else POINT_COUNTS,
        trials=(args.trial,) if args.trial else TRIALS,
        directions=(args.model,) if args.model else tuple(MAP_SEEDS), checkpoints=steps,
    ))
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".mplconfig"))
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(_evaluate_source, source, output, from_reset=args.pedal_from_reset) for source in selected]
        for count, future in enumerate(as_completed(pending), start=1):
            data = future.result()
            print(f"{count}/{len(selected)} {data['route_points']} points {data['trial']} {data['case_id']} "
                  f"{data['intervention_status']}", flush=True)


if __name__ == "__main__":
    main()
