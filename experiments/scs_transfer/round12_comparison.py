"""Audit the archived controls and collect paired Round 12 comparison data."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import median

from lookahead_learning.geometry import ROUTE_POINT_DISTANCES_M, angle_difference
from project_paths import OUTPUT_DIR, PROJECT_ROOT

from .compare_weights import _different_fields, _trace
from .evaluate import EVALUATION_SEED
from .from_rest_budget_evaluate import _initial_policy_digest
from .report_assets import read_json, write_csv
from .round6_report import _require_fields
from .round8_settings import CHECKPOINTS, MAP_SEEDS, REQUESTED_TIMESTEPS
from .round11_followup1_metrics import measure_rollout
from .round11_followup1_replay import BRANCH_DISTANCE_M, _distance_to_entry, _find_branch
from .round11_report import CONDITIONS, PPO_TRIALS
from .round12_evaluate import FINAL, _sha256
from .round12_heading_calibration import HEADING_WEIGHT
from .round12_report import EVENTS, ORDINARY, OUTER_SIDE, TARGET_SPEED, VALUES, _episode_metrics, _groups, _summary
from .run_round9 import TARGET_LANES
from .run_round12_fixed_points import FIXED_POINT_DISTANCES_M
from .telemetry import REWARD_TERMS


ARCHIVE = PROJECT_ROOT / "docs/cpu_metadrive_artifacts"
LEGACY_ROUND12 = ARCHIVE / "round12_fixed_points_cpu_metadrive"
DEFAULT_RUNS = OUTPUT_DIR / "round12_extension_cpu_metadrive"
DEFAULT_OUTPUT = OUTPUT_DIR / "round12_extension/comparison_inputs"
MULTI = "multi_1to5s_w005"
SELECTED = {condition.name: condition for condition in CONDITIONS if condition.name in (
    "standard_1s", "single_5s_w002", MULTI,
)}
PHASES = ("fixed15", "heading")
KEYS = ("phase", "condition", "trial", "direction", "x_timesteps", "controller")
OUTER_DISTANCE = "first_outer_departure_distance_m"
OUTER_BY_EXIT = "outer_departure_by_exit"
OUTER_BY_EXIT_DISTANCE = "first_outer_by_exit_distance_m"
OUTER_BY_EXIT_STEP = "first_outer_by_exit_step"
CONTROL_AUDIT_COLUMNS = ("condition", "direction", "period", "retrained_trials", "checkpoint_pairs")
HEADING_SETTING = {"enabled": True, "weight": HEADING_WEIGHT}
HEADING_PROVENANCE_COLUMNS = (
    "control_effective_config", "control_effective_config_sha256", "control_initial_policy_sha256",
    "treatment_effective_config", "treatment_effective_config_sha256", "treatment_initial_policy_sha256",
    "initial_policy_sha256_matches", "control_source_origin", "heading_observation_dim", "treatment_heading_reward_weight",
)
HEADING_DIAGNOSTIC_SKIPS = {"invalid_projection", "nonfinite_ego_heading", "nonfinite_reference_heading"}
REWARD_TOLERANCE = 1e-8


def _path(path: Path | None) -> str | None:
    if path is None:
        return None
    path = path.resolve()
    return str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


def _existing_media(root: Path, value: str | None) -> Path | None:
    if value is None:
        return None
    candidate = (root / value).resolve()
    if candidate.is_relative_to(root.resolve()) and candidate.is_file():
        return candidate
    return None


@dataclass(frozen=True)
class Source:
    trial_root: Path
    replay_root: Path
    condition: str
    trial: str
    direction: str
    step: int
    route_points: int
    origin: str
    speed_reward_mode: str = "roach"
    speed_reward_lambda_over: float | None = None

    @property
    def run(self) -> Path:
        return self.trial_root / "roach" / self.direction

    @property
    def result(self) -> Path:
        seed = MAP_SEEDS[self.direction]
        suffix = "" if self.step == FINAL else f"-{self.step:08d}"
        return self.trial_root / "evaluation" / f"{self.direction}-X-{seed}-roach{suffix}" / "result.json"

    @property
    def checkpoint(self) -> Path:
        name = "final.zip" if self.step == FINAL else f"checkpoints/{self.step:08d}.zip"
        return self.run / name

    @property
    def profile(self) -> Path:
        return self.trial_root / "input_profile.toml"

    @property
    def initialization(self) -> Path:
        return self.run / "initialization.json"

    @property
    def replay(self) -> Path:
        newer = self.replay_root / self.condition / self.trial / self.direction / f"{self.step:08d}" / "result.json"
        if newer.is_file():
            return newer
        if self.origin == "archived" and self.condition == MULTI:
            return (LEGACY_ROUND12 / "pedal_intervention" / "cases" / str(self.route_points)
                    / self.trial / self.direction / f"{self.step:08d}" / "result.json")
        return newer


def _ordinary_gif(source: Source, ordinary: dict, trace: Path) -> tuple[Path | None, str | None]:
    original = _existing_media(source.trial_root, ordinary.get("gif"))
    if original:
        return original, "metadrive_render"
    folder = (source.replay_root / "ordinary_gifs" / source.condition / source.trial
              / source.direction / f"{source.step:08d}")
    metadata_path = folder / "result.json"
    if not metadata_path.is_file():
        return None, None
    gif = folder / "episode_0001.gif"
    _require_fields(read_json(metadata_path), {"trace_sha256": _sha256(trace), "gif_sha256": _sha256(gif)}, metadata_path)
    return gif, "measured_trace"


def _archive_source(runs: Path, condition: str, trial: str, direction: str, step: int, *, points=5) -> Source:
    if points == 15:
        root = LEGACY_ROUND12
    elif condition == "standard_1s":
        root = ARCHIVE / "ppo_round10_cpu_metadrive"
    else:
        root = ARCHIVE / "ppo_round11_cpu_metadrive"
    replay_arm = "fixed15" if points == 15 else "control"
    return Source(root / condition / trial, runs / replay_arm / "pedal_intervention",
                  condition, trial, direction, step, points, "archived")


def _new_source(runs: Path, arm: str, condition: str, trial: str, direction: str, step: int) -> Source:
    root = runs / arm
    points = 15 if arm == "fixed15" else 5
    origin = "retrained" if arm == "control" else "new"
    return Source(root / condition / trial, root / "pedal_intervention",
                  condition, trial, direction, step, points, origin)


@lru_cache(maxsize=None)
def _audit_run(source_root: Path, condition_name: str, trial: str, direction: str, points: int,
               speed_reward_mode: str = "roach", speed_reward_lambda_over: float | None = None) -> str:
    run = source_root / "roach" / direction
    summary_path = run / "training_summary.json"
    _require_fields(read_json(summary_path), {
        "status": "success", "actual_stage_timesteps": FINAL, "checkpoints": list(CHECKPOINTS),
        "requested_total_timesteps": REQUESTED_TIMESTEPS, "source_model_sha256": None,
        "trial": trial, "smoke": False,
    }, summary_path)
    init_path = run / "initialization.json"
    _require_fields(read_json(init_path), {
        "source_model_sha256": None, "rl_seed": 0, "timesteps": 0, "optimizer_state_entries": 0,
    }, init_path)
    path = run / "effective_config.json"
    config = read_json(path)
    env, ppo = config["environment"], config["ppo"]
    _require_fields(env, {"arrival_reward_mode": "metadrive", "speed_reward_mode": speed_reward_mode,
                          "spawn_speed_kmh": 0, "scenario_seeds": [MAP_SEEDS[direction]]}, path)
    if speed_reward_lambda_over is not None:
        _require_fields(env, {"speed_reward_lambda_over": speed_reward_lambda_over}, path)
    if env.get("target_speed_observation", False) or env.get("arrival_reward_enabled", True) is not True:
        raise ValueError(f"{path}: expected actual-speed input and MetaDrive arrival reward")
    _require_fields(env["host"], {"success_reward": 10.0, "out_of_road_penalty": 200.0}, path)
    _require_fields(ppo, {"device": "cpu", "num_envs": 32, "n_steps": 1024, "vec_normalize": False}, path)
    condition = SELECTED[condition_name]
    distances = ROUTE_POINT_DISTANCES_M if points == 5 else FIXED_POINT_DISTANCES_M
    _require_fields(env["route_points"], {"distances_m": list(distances)}, path)
    _require_fields(env["observation_space"], {"shape": [condition.observation_dim + 3 * (points - 5)]}, path)
    lookahead = env["lookahead"]
    _require_fields(lookahead, {"prediction_reward_enabled": True,
                                "prediction_reward_weight": condition.prediction_weight}, path)
    if tuple(lookahead.get("lookahead_times_s", [lookahead["lookahead_time_s"]])) != condition.horizons:
        raise ValueError(f"{path}: prediction horizons differ from the requested condition")
    profile_hash = _sha256(source_root / "input_profile.toml")
    _require_fields(env["source"], {"sha256": profile_hash}, path)
    return profile_hash


def _load_ordinary(source: Source) -> tuple[dict, list[dict]]:
    profile_hash = _audit_run(source.trial_root, source.condition, source.trial, source.direction, source.route_points,
                              source.speed_reward_mode, source.speed_reward_lambda_over)
    result = read_json(source.result)
    condition = SELECTED[source.condition]
    ledger_path = source.run / "checkpoints" / f"{source.step:08d}.json"
    ledger = read_json(ledger_path)
    model_hash = ledger["model_sha256"]
    _require_fields(ledger["update"], {"stage_timesteps": source.step}, ledger_path)
    if source.step == FINAL:
        summary_path = source.run / "training_summary.json"
        _require_fields(read_json(summary_path), {"model_sha256": model_hash}, summary_path)
    _require_fields(result, {
        "status": "success", "evaluation_episodes": 1, "evaluation_seed": EVALUATION_SEED,
        "deterministic": True, "trial": source.trial, "x_timesteps": source.step, "map": "X",
        "map_seed": MAP_SEEDS[source.direction], "target_lane_number": TARGET_LANES[source.direction],
        "comparison_condition": source.condition, "prediction_horizons_s": list(condition.horizons),
        "prediction_reward_weight": condition.prediction_weight, "profile_sha256": profile_hash,
        "model_sha256": model_hash, "training_device": "cpu", "evaluation_device": "cpu",
        "vec_observation_normalization": False, "vec_reward_normalization": False,
        "arrival_reward_mode": "metadrive", "evaluation_initial_speed_kmh": 0,
        "checkpoint": source.checkpoint.relative_to(source.trial_root).as_posix(),
    }, source.result)
    if source.speed_reward_lambda_over is not None:
        _require_fields(result, {"speed_reward_mode": source.speed_reward_mode,
                                 "speed_reward_lambda_over": source.speed_reward_lambda_over}, source.result)
    if source.checkpoint.is_file() and model_hash != _sha256(source.checkpoint):
        raise ValueError(f"{source.checkpoint}: model does not match the evaluation ledger")
    rows = _trace(source.trial_root, result)
    if not rows or rows[0]["speed_kmh"] != 0.0 or not rows[0]["in_target_lane"]:
        raise ValueError(f"{source.result}: missing trace or invalid reset")
    if len(result["initial_observation"]) != condition.observation_dim + 3 * (source.route_points - 5):
        raise ValueError(f"{source.result}: observed dimension differs from the condition")
    return result, rows


def _actionable(rows: list[dict], branch: int | None) -> bool:
    return branch is not None and branch < len(rows) - 1


def _inventory(runs: Path) -> list[dict]:
    rows = []
    for condition in SELECTED:
        for trial in PPO_TRIALS:
            for direction in MAP_SEEDS:
                for step in CHECKPOINTS:
                    source = _archive_source(runs, condition, trial, direction, step)
                    ordinary, trace = _load_ordinary(source)
                    branch = _find_branch(trace)
                    needs_model = _actionable(trace, branch) and not source.replay.is_file()
                    rows.append({
                        "condition": condition, "trial": trial, "direction": direction, "x_timesteps": step,
                        "is_final": step == FINAL, "branch_step": branch, "requires_replay": needs_model,
                        "archived_checkpoint_exists": source.checkpoint.is_file(),
                        "needs_intermediate_model": needs_model and not source.checkpoint.is_file(),
                        "ordinary_result": _path(source.result), "ordinary_trace": _path(source.trial_root / ordinary["step_trace"]),
                        "expected_replay_result": _path(source.replay),
                    })
    return rows


def _control(runs: Path, condition: str, trial: str, direction: str, step: int) -> Source:
    # Keep both pedal modes on the identical policy at every checkpoint.
    # The archived final policy and its ordinary evaluation remain available.
    regenerated = _new_source(runs, "control", condition, trial, direction, step)
    if step != FINAL and (regenerated.run / "training_summary.json").is_file():
        return regenerated
    return _archive_source(runs, condition, trial, direction, step)


def _treatment(runs: Path, phase: str, condition: str, trial: str, direction: str, step: int) -> Source:
    if phase == "fixed15" and condition == MULTI:
        return _archive_source(runs, condition, trial, direction, step, points=15)
    return _new_source(runs, phase, condition, trial, direction, step)


@lru_cache(maxsize=None)
def _audit_heading_configs(control_run: Path, treatment_run: Path, control_origin: str) -> dict:
    control_path, treatment_path = (run / "effective_config.json" for run in (control_run, treatment_run))
    control, treatment = read_json(control_path), read_json(treatment_path)
    if "heading_reward" in control["environment"]:
        raise ValueError(f"{control_path}: expected the original heading-free environment")
    heading = treatment["environment"].pop("heading_reward", None)
    if heading != HEADING_SETTING:
        raise ValueError(f"{treatment_path}: heading reward must be {HEADING_SETTING}")
    # Compare every saved setting, removing only the paths where the identical profiles were written.
    for config in (control, treatment):
        config.pop("profile")
        config["environment"]["source"].pop("path")
    if control != treatment:
        differences = _different_fields(control, treatment) or ["configuration keys"]
        raise ValueError(f"{treatment_path}: unexpected settings relative to {control_path}: {', '.join(differences)}")
    old_initial, new_initial = (_initial_policy_digest(run / "initialization.json")
                                for run in (control_run, treatment_run))
    return {
        "control_effective_config": _path(control_path), "control_effective_config_sha256": _sha256(control_path),
        "control_initial_policy_sha256": old_initial, "control_source_origin": control_origin,
        "treatment_effective_config": _path(treatment_path), "treatment_effective_config_sha256": _sha256(treatment_path),
        "treatment_initial_policy_sha256": new_initial, "initial_policy_sha256_matches": old_initial == new_initial,
        "heading_observation_dim": treatment["environment"]["observation_space"]["shape"][0],
        "treatment_heading_reward_weight": HEADING_WEIGHT,
    }


def _ordinary_control_comparison(archived: Source, retrained: Source) -> tuple[str, str, dict]:
    before, old_trace = _load_ordinary(archived)
    after, new_trace = _load_ordinary(retrained)
    old_end = before["episodes"][0]["termination_reason"]
    new_end = after["episodes"][0]["termination_reason"]
    old_pass = measure_rollout(old_trace, branch_step=0, termination_reason=old_end)["turn_passed_in_target_lane"]
    new_pass = measure_rollout(new_trace, branch_step=0, termination_reason=new_end)["turn_passed_in_target_lane"]
    old_reached = _find_branch(old_trace) is not None
    new_reached = _find_branch(new_trace) is not None
    return old_end, new_end, {
        "archived_lane_kept_exit": old_pass, "retrained_lane_kept_exit": new_pass,
        "archived_reached_30m": old_reached, "retrained_reached_30m": new_reached,
        "termination_matches": old_end == new_end, "lane_kept_exit_matches": old_pass == new_pass,
        "reached_30m_matches": old_reached == new_reached,
        "outcome_matches": (old_end, old_pass, old_reached) == (new_end, new_pass, new_reached),
        "exact_trace_matches": old_trace == new_trace,
        "checkpoint_zip_sha256_matches": before["model_sha256"] == after["model_sha256"],
    }


def _compare_retrained_controls(runs: Path, conditions: list[str]) -> list[dict]:
    """Compare both periods of ordinary PPO between archived and local CPU controls."""
    comparisons = []
    for condition in conditions:
        for direction in MAP_SEEDS:
            regenerated = [
                trial for trial in PPO_TRIALS
                if _control(runs, condition, trial, direction, CHECKPOINTS[0]).origin == "retrained"
            ]
            if not regenerated:
                continue
            archived_by_trial = {}
            retrained_by_trial = {}
            for trial in regenerated:
                archived = _archive_source(runs, condition, trial, direction, FINAL)
                retrained = _new_source(runs, "control", condition, trial, direction, FINAL)
                archived_by_trial[trial] = _initial_policy_digest(archived.initialization)
                retrained_by_trial[trial] = _initial_policy_digest(retrained.initialization)
            for period, steps in (("intermediate", CHECKPOINTS[:-1]), ("final", (FINAL,))):
                counts = defaultdict(int)
                archived_termination = {}
                retrained_termination = {}
                for trial in regenerated:
                    for step in steps:
                        archived = _archive_source(runs, condition, trial, direction, step)
                        retrained = _new_source(runs, "control", condition, trial, direction, step)
                        old_end, new_end, outcomes = _ordinary_control_comparison(archived, retrained)
                        if period == "final":
                            archived_termination[trial] = old_end
                            retrained_termination[trial] = new_end
                        for field, flag in outcomes.items():
                            counts[field] += flag
                pairs = len(steps) * len(regenerated)
                comparisons.append({
                    "condition": condition, "direction": direction, "period": period,
                    "retrained_trials": "/".join(regenerated), "checkpoint_pairs": pairs,
                    "archived_initial_policy_sha256_by_trial": json.dumps(archived_by_trial),
                    "retrained_initial_policy_sha256_by_trial": json.dumps(retrained_by_trial),
                    "initial_policy_sha256_matches": sum(archived_by_trial[t] == retrained_by_trial[t]
                                                         for t in regenerated),
                    **counts, "outcome_differences": pairs - counts["outcome_matches"],
                    "archived_final_termination_by_trial": json.dumps(archived_termination) if archived_termination else None,
                    "retrained_final_termination_by_trial": json.dumps(retrained_termination) if retrained_termination else None,
                })
    return comparisons


def _first_outer_departure(rows: list[dict], direction: str, exit_step: int | None) -> dict | None:
    through_exit = rows if exit_step is None else rows[:exit_step + 1]
    sign = 1 if OUTER_SIDE[direction] == "right" else -1
    return next((row for row in through_exit
                 if not row["in_target_lane"] and sign * row["lateral_offset_m"] > 0), None)


def _metrics_with_outer_departure(rows: list[dict], result: dict, source: Source) -> dict:
    metrics = _episode_metrics(rows, result, source.profile, source.direction)
    outer = _first_outer_departure(rows, source.direction, metrics["exit_step"])
    return {
        **metrics,
        OUTER_DISTANCE: metrics["first_departure_distance_m"] if metrics["first_departure_outer"] else None,
        OUTER_BY_EXIT: outer is not None,
        OUTER_BY_EXIT_DISTANCE: None if outer is None else _distance_to_entry(outer),
        OUTER_BY_EXIT_STEP: None if outer is None else outer["step"],
        "first_outer_by_exit_x_m": None if outer is None else outer["x_m"],
        "first_outer_by_exit_y_m": None if outer is None else outer["y_m"],
    }


def _audit_heading_sample(row: dict, location: str) -> bool:
    details = row["heading_reward_details"]
    if row["step"] == 0:
        reason = "reset"
    elif row["terminated"] or row["speed_reward_details"]["skip_reason"] == "terminal":
        reason = "terminal"
    elif row["truncated"]:
        reason = "truncated"
    else:
        reason = None
    if details["applied"] is False:
        valid_reason = details["skip_reason"] == reason if reason else details["skip_reason"] in HEADING_DIAGNOSTIC_SKIPS
        expected = None if row["step"] == 0 else 0.0
        if not valid_reason or details["weighted_reward"] != 0.0 or row["reward_heading"] != expected:
            raise ValueError(f"{location}: invalid skipped heading reward")
        return False
    if details["applied"] is not True or reason is not None or details["skip_reason"] is not None:
        raise ValueError(f"{location}: heading reward applied on a skipped step")
    if (details["reference_s_m"] != row["route_s_m"] or details["ego_heading_rad"] != row["heading_rad"]
            or not math.isfinite(details["reference_s_m"])):
        raise ValueError(f"{location}: heading sample does not match the route projection or measured yaw")
    error = angle_difference(details["ego_heading_rad"], details["heading_ref_rad"])
    penalty = -HEADING_WEIGHT * abs(error)
    if (not math.isclose(details["heading_error_rad"], error, rel_tol=0, abs_tol=1e-12)
            or not math.isclose(details["weighted_reward"], penalty, rel_tol=0, abs_tol=1e-12)
            or not math.isclose(row["reward_heading"], penalty, rel_tol=0, abs_tol=1e-12)):
        raise ValueError(f"{location}: heading penalty does not match the weighted absolute wrapped angle")
    return True


def _audit_heading_trace(rows: list[dict], result: dict, path: Path, *, enabled: bool) -> dict:
    episode, = result["episodes"]
    if enabled:
        _require_fields(result, {"heading_reward": HEADING_SETTING}, path)
    elif "heading_reward" in result or "reward_heading" in episode:
        raise ValueError(f"{path}: unexpected heading reward in the control")
    terms = tuple(f"reward_{term}" for term in REWARD_TERMS if term != "total")
    if enabled:
        terms += ("reward_heading",)
    applied = 0
    max_difference = 0.0
    for row in rows:
        location = f"{path}, step {row['step']}"
        if any((field in row) != enabled for field in ("reward_heading", "heading_reward_details")):
            raise ValueError(f"{location}: heading reward trace fields do not match the experiment arm")
        if enabled:
            applied += _audit_heading_sample(row, location)
        if row["step"] == 0:
            if any(row[field] is not None for field in (*terms, "reward_total", "reward_abs_error")):
                raise ValueError(f"{location}: reset must have no recorded reward")
            continue
        difference = abs(math.fsum(row[field] for field in terms) - row["reward_total"])
        if not difference <= REWARD_TOLERANCE or not math.isclose(
            difference, row["reward_abs_error"], rel_tol=0, abs_tol=REWARD_TOLERANCE,
        ):
            raise ValueError(f"{location}: recorded reward terms do not reconcile with the total")
        max_difference = max(max_difference, difference)
    total_heading = math.fsum(row["reward_heading"] for row in rows[1:]) if enabled else 0.0
    for field, amount in {"total_reward": math.fsum(row["reward_total"] for row in rows[1:]),
                          "reward_reconciliation_max_abs_error": max_difference,
                          **({"reward_heading": total_heading} if enabled else {})}.items():
        if not math.isclose(episode[field], amount, rel_tol=0, abs_tol=REWARD_TOLERANCE):
            raise ValueError(f"{path}: episode {field} differs from the step trace")
    return {
        "heading_term_in_trace": enabled, "heading_reward_applied_steps": applied,
        "heading_reward_total_points": total_heading, "reward_reconciliation_max_abs_error_points": max_difference,
    }


def _rollout_pair(source: Source, phase: str, arm: str) -> tuple[dict, dict]:
    ordinary, rows = _load_ordinary(source)
    branch = _find_branch(rows)
    applied = _actionable(rows, branch)
    branch_status = "applied" if applied else "30m_not_reached" if branch is None else "terminal_at_30m"
    trace = source.trial_root / ordinary["step_trace"]
    ordinary_gif, ordinary_kind = _ordinary_gif(source, ordinary, trace)
    common = {
        "phase": phase, "condition": source.condition, "arm": arm, "trial": source.trial,
        "direction": source.direction, "x_timesteps": source.step, "is_final": source.step == FINAL,
        "route_points": source.route_points, "case_id": ordinary["case_id"], "source_origin": source.origin,
        "model_sha256": ordinary["model_sha256"], "profile_sha256": ordinary["profile_sha256"],
        "ordinary_result": _path(source.result), "branch_step": branch, "branch_reached": branch is not None,
        "branch_distance_m": None if branch is None else _distance_to_entry(rows[branch]),
        "branch_in_target_lane": None if branch is None else rows[branch]["in_target_lane"],
        "lane_kept_through_branch": None if branch is None else all(row["in_target_lane"] for row in rows[:branch + 1]),
    }
    ordinary_metrics = _metrics_with_outer_departure(rows, ordinary, source)
    if phase == "heading":
        ordinary_metrics.update(_audit_heading_trace(rows, ordinary, trace, enabled=arm == "treatment"))
    intervention_metrics, intervention_trace, intervention_gif = ordinary_metrics, trace, ordinary_gif
    intervention_kind = ordinary_kind
    replay_result = None
    if applied or source.replay.is_file():
        if not source.replay.is_file():
            raise FileNotFoundError(f"{source.replay}: this saved rollout reaches the 30 m intervention point")
        replay_result = source.replay
        replay = read_json(replay_result)
        _require_fields(replay, {
            "case_id": ordinary["case_id"], "x_timesteps": source.step, "trial": source.trial,
            "direction": source.direction, "branch_step": branch, "intervention_applied": applied,
            "intervention_status": branch_status, "branch_distance_threshold_m": BRANCH_DISTANCE_M,
        }, replay_result)
        _require_fields(replay["source"], {
            "model_sha256": ordinary["model_sha256"], "profile_sha256": ordinary["profile_sha256"],
            "result_sha256": _sha256(source.result), "trace_sha256": _sha256(trace),
        }, replay_result)
        if applied:
            intervention_trace = replay_result.with_name("steps.jsonl.gz")
            _require_fields(replay, {"trace_sha256": _sha256(intervention_trace)}, replay_result)
            adjusted = {**ordinary, "step_trace": intervention_trace.name, "episodes": [replay["episode"]]}
            replay_rows = _trace(replay_result.parent, adjusted)
            intervention_metrics = _metrics_with_outer_departure(replay_rows, adjusted, source)
            if phase == "heading":
                intervention_metrics.update(_audit_heading_trace(replay_rows, adjusted, intervention_trace,
                                                                  enabled=arm == "treatment"))
            intervention_gif = _existing_media(replay_result.parent, replay.get("gif"))
            intervention_kind = replay.get("gif_kind") if intervention_gif else None
            if intervention_gif:
                _require_fields(replay, {"gif_sha256": _sha256(intervention_gif)}, replay_result)

    return (
        {**common, **ordinary_metrics, "controller": ORDINARY, "intervention_applied": False,
         "intervention_not_applied": False, "intervention_status": "ordinary", "replay_result": None,
         "step_trace": _path(trace), "gif": _path(ordinary_gif), "gif_kind": ordinary_kind},
        {**common, **intervention_metrics, "controller": TARGET_SPEED, "intervention_applied": applied,
         "intervention_not_applied": not applied, "intervention_status": branch_status,
         "replay_result": _path(replay_result), "step_trace": _path(intervention_trace),
         "gif": _path(intervention_gif), "gif_kind": intervention_kind},
    )


def _collect(runs: Path, phase: str, conditions: list[str]) -> list[dict]:
    episodes = []
    for condition in conditions:
        for trial in PPO_TRIALS:
            for direction in MAP_SEEDS:
                for step in CHECKPOINTS:
                    control = _control(runs, condition, trial, direction, step)
                    treatment = _treatment(runs, phase, condition, trial, direction, step)
                    pair = (*_rollout_pair(control, phase, "control"), *_rollout_pair(treatment, phase, "treatment"))
                    if phase == "heading":
                        audit = _audit_heading_configs(control.run, treatment.run, control.origin)
                        for row in pair:
                            row.update(audit)
                    episodes.extend(pair)
    return episodes


def _summarize(episodes: list[dict]) -> list[dict]:
    cohorts = defaultdict(list)
    for row in episodes:
        cohorts[row["phase"], row["condition"], row["arm"], row["controller"]].append(row)
    summary = []
    for (phase, condition, arm, controller), cohort in cohorts.items():
        outer_groups = {}
        for group, group_rows in _groups(cohort):
            outer = {OUTER_BY_EXIT: sum(row[OUTER_BY_EXIT] for row in group_rows)}
            for field in (OUTER_DISTANCE, OUTER_BY_EXIT_DISTANCE, OUTER_BY_EXIT_STEP):
                samples = [row[field] for row in group_rows if row[field] is not None]
                outer.update({f"{field}_n": len(samples), f"{field}_median": median(samples) if samples else None})
            outer_groups[group["period"], group["trial"], group["direction"]] = outer
        for row in _summary(cohort):
            outer = outer_groups[row["period"], row["trial"], row["direction"]]
            summary.append({"phase": phase, "condition": condition, "arm": arm, "controller": controller, **row, **outer})
    return summary


def _pair(episodes: list[dict]) -> list[dict]:
    groups = defaultdict(dict)
    for row in episodes:
        key = tuple(row[k] for k in KEYS)
        if row["arm"] in groups[key]:
            raise ValueError(f"duplicate evaluation at {key} {row['arm']}")
        groups[key][row["arm"]] = row
    pairs = []
    measurements = (*VALUES, "first_deceleration_distance_m", OUTER_DISTANCE, OUTER_BY_EXIT_DISTANCE, OUTER_BY_EXIT_STEP)
    for key, pair in sorted(groups.items()):
        control, treatment = pair["control"], pair["treatment"]
        row = dict(zip(KEYS, key, strict=True))
        row["is_final"] = control["is_final"]
        row["both_lane_kept_through_branch"] = bool(
            control["lane_kept_through_branch"] and treatment["lane_kept_through_branch"]
        )
        for field in (*EVENTS, OUTER_BY_EXIT, *measurements):
            before, after = control[field], treatment[field]
            row[f"{field}_control"] = before
            row[f"{field}_treatment"] = after
            if field in measurements:
                row[f"{field}_delta"] = after - before if before is not None and after is not None else None
        pairs.append(row)
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "audit-controls", "collect"))
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--condition", choices=SELECTED)
    args = parser.parse_args()
    runs, output = args.runs.resolve(), args.output.resolve()
    if output.is_relative_to(ARCHIVE) or output.is_relative_to(runs):
        parser.error("Select a comparison directory separate from the run data and archive")
    if args.action == "inventory":
        if args.phase or args.condition:
            parser.error("inventory audits all requested control conditions")
        write_csv(output / "control_inventory.csv", _inventory(runs), KEYS[1:5])
        return
    conditions = [args.condition] if args.condition else list(SELECTED)
    if args.action == "audit-controls":
        if args.phase:
            parser.error("audit-controls runs independently of the treatment phase")
        destination = output / "fixed15" / (args.condition or "")
        write_csv(destination / "control_retraining_audit.csv", _compare_retrained_controls(runs, conditions),
                  CONTROL_AUDIT_COLUMNS)
        return
    if args.phase is None:
        parser.error("collect requires --phase")
    episodes = _collect(runs, args.phase, conditions)
    destination = output / args.phase
    if args.condition:
        destination /= args.condition
    write_csv(destination / "episodes.csv", episodes, (*KEYS, "arm", "source_origin"))
    write_csv(destination / "summary.csv", _summarize(episodes), (
        "phase", "condition", "arm", "controller", "period", "trial", "direction", "episodes",
        "turn_passed_in_target_lane",
    ))
    write_csv(destination / "paired.csv", _pair(episodes), KEYS)
    if args.phase == "fixed15":
        write_csv(destination / "control_retraining_audit.csv", _compare_retrained_controls(runs, conditions),
                  CONTROL_AUDIT_COLUMNS)
    else:
        from .round12_heading_errors import write_heading_errors

        keys = ("condition", "trial", "direction", "period", *HEADING_PROVENANCE_COLUMNS)
        audits = [
            {key: row[key] for key in keys if key != "period"} | {"period": "final" if row["is_final"] else "intermediate"}
            for row in episodes if row["arm"] == "treatment" and row["controller"] == ORDINARY
            and row["x_timesteps"] in (CHECKPOINTS[0], FINAL)
        ]
        write_csv(destination / "heading_configuration_audit.csv", audits, keys)
        write_heading_errors(destination / "episodes.csv", destination / "heading_errors.csv")


if __name__ == "__main__":
    main()
