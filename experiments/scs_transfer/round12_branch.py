"""Evaluate the Round 12 target-speed pedal from 30 m before the physical curve."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import fcntl
from functools import cached_property
import gzip
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from project_paths import PROJECT_ROOT

from .round8_settings import CHECKPOINTS, MAP_SEEDS
from .round11_followup1_replay import BRANCH_DISTANCE_M, _distance_to_entry, _find_branch
from .round12_evaluate import REPLAY_VERSION, _read_json, _replay, _sha256
from .run_round9 import TARGET_LANES
from .run_round10_lookahead import TRIALS
from .run_round11 import CONDITIONS


SOURCE_DIGEST_KEYS = ("model_sha256", "profile_sha256", "result_sha256", "trace_sha256")
CPU_ARCHIVE = PROJECT_ROOT / "docs/cpu_metadrive_artifacts"


@dataclass(frozen=True)
class EpisodeSource:
    trial_root: Path
    trial: str
    direction: str
    timesteps: int

    @property
    def condition(self) -> str:
        return self.trial_root.parent.name

    @property
    def run(self) -> Path:
        return self.trial_root / "roach" / self.direction

    @cached_property
    def summary(self) -> dict:
        return _read_json(self.run / "training_summary.json")

    @property
    def final(self) -> bool:
        return self.timesteps == self.summary["actual_stage_timesteps"]

    @property
    def case_id(self) -> str:
        suffix = "" if self.final else f"-{self.timesteps:08d}"
        return f"{self.direction}-X-{MAP_SEEDS[self.direction]}-roach{suffix}"

    def destination(self, output_root: Path) -> Path:
        return output_root / self.condition / self.trial / self.direction / f"{self.timesteps:08d}"


def _local_path(root: Path, value: str) -> Path:
    path = root / value
    if Path(value).is_absolute() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"{value}: expected a relative path within {root}")
    return path


def load_saved_evaluation(source: EpisodeSource) -> tuple[dict, list[dict], dict]:
    from .compare_weights import _trace
    from .round10_matrix_evaluate import PREDICTION_HORIZONS
    from .round6_report import _require_fields

    trial_root = source.trial_root.resolve()
    result_path = trial_root / "evaluation" / source.case_id / "result.json"
    result = _read_json(result_path)
    profile_path = trial_root / "input_profile.toml"
    profile_hash = _sha256(profile_path)
    config_path = source.run / "effective_config.json"
    config = _read_json(config_path)
    environment = config["environment"]
    ledger_path = source.run / "checkpoints" / f"{source.timesteps:08d}.json"
    ledger = _read_json(ledger_path)
    model_hash = ledger["model_sha256"]
    condition = CONDITIONS[source.condition]
    _require_fields(ledger["update"], {"stage_timesteps": source.timesteps}, ledger_path)
    _require_fields(source.summary, {"status": "success", "trial": source.trial, "source_model_sha256": None},
                    source.run / "training_summary.json")
    expected_steps = (256, 512) if source.summary["smoke"] else CHECKPOINTS
    if tuple(source.summary["checkpoints"]) != expected_steps or source.timesteps not in expected_steps:
        raise ValueError(f"{source.run}: unexpected checkpoint times")
    if source.final and source.summary["model_sha256"] != model_hash:
        raise ValueError(f"{source.run}: final checkpoint and summary hashes differ")
    _require_fields(environment["source"], {"sha256": profile_hash}, config_path)
    _require_fields(environment, {"arrival_reward_mode": "metadrive", "speed_reward_mode": "roach"}, config_path)
    _require_fields(environment["host"], {"success_reward": 10.0, "out_of_road_penalty": 200.0}, config_path)
    if environment.get("target_speed_observation", False) or config["ppo"]["device"] != "cpu":
        raise ValueError(f"{config_path}: expected CPU training with no target-speed input")
    checkpoint_name = "final.zip" if source.final else f"checkpoints/{source.timesteps:08d}.zip"
    checkpoint_relative = f"roach/{source.direction}/{checkpoint_name}"
    _require_fields(result, {
        "status": "success", "case_id": source.case_id, "comparison_condition": source.condition,
        "trial": source.trial, "x_timesteps": source.timesteps, "map": "X", "map_seed": MAP_SEEDS[source.direction],
        "target_lane_number": TARGET_LANES[source.direction], "action_space_type": "Box",
        "deterministic": True, "evaluation_seed": 0, "evaluation_episodes": 1,
        "evaluation_initial_speed_kmh": 0, "training_device": "cpu", "evaluation_device": "cpu",
        "vec_observation_normalization": False, "vec_reward_normalization": False,
        "arrival_reward_mode": "metadrive", "prediction_reward_weight": condition.prediction_weight,
        "prediction_horizons_s": list(PREDICTION_HORIZONS[condition.variant]),
        "checkpoint": checkpoint_relative, "profile_sha256": profile_hash, "model_sha256": model_hash,
        "step_trace": f"evaluation/{source.case_id}/steps.jsonl.gz",
    }, result_path)
    checkpoint = _local_path(trial_root, checkpoint_relative)
    trace_path = _local_path(trial_root, result["step_trace"])
    original_gif = _local_path(trial_root, result["gif"]) if result.get("gif") else None
    if original_gif is not None and not original_gif.is_file():
        original_gif = None
    rows = _trace(trial_root, result)
    if (not rows or not rows[0]["in_target_lane"] or rows[0]["speed_kmh"] != 0.0
            or [len(result["initial_observation"])] != environment["observation_space"]["shape"]):
        raise ValueError(f"{result_path}: inconsistent initial observation or rollout")
    provenance = {
        "checkpoint": str(checkpoint),
        "profile": str(profile_path), "result": str(result_path), "trace": str(trace_path),
        "gif": str(original_gif) if original_gif is not None else None,
        "model_sha256": model_hash, "profile_sha256": profile_hash,
        "result_sha256": _sha256(result_path), "trace_sha256": _sha256(trace_path),
    }
    return result, rows, provenance


def _render_trace(path, source, result, rows, provenance, *, mode, branch_step=None):
    from .round12_branch_frames import course_geometry, render_trace

    geometry = course_geometry(
        Path(provenance["profile"]), Path(provenance["checkpoint"]),
        source.direction, result["map_seed"], result["target_lane_number"],
    )
    label = f"{source.condition}  {source.trial}  {source.direction}  {source.timesteps:,} steps  |  {mode}"
    return render_trace(path, rows, geometry, dt=result["control_dt_s"], label=label, branch_step=branch_step)


def _ordinary_gif(source, result, rows, provenance, output_root):
    from evaluation_results import _write_json

    if provenance["gif"] is not None:
        return Path(provenance["gif"]), "metadrive_render"
    folder = source.destination(output_root / "ordinary_gifs")
    folder.parent.mkdir(parents=True, exist_ok=True)
    path = folder / "episode_0001.gif"
    with folder.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if folder.exists():
            metadata = _read_json(folder / "result.json")
            if metadata["trace_sha256"] != provenance["trace_sha256"] or metadata["gif_sha256"] != _sha256(path):
                raise ValueError(f"{folder}: cached normal GIF differs from the current trace")
        else:
            with TemporaryDirectory(dir=folder.parent) as scratch:
                staging = Path(scratch) / "episode"
                staging.mkdir()
                gif = staging / path.name
                _write_json(staging / "result.json", {
                    "trace_sha256": provenance["trace_sha256"],
                    **_render_trace(gif, source, result, rows, provenance, mode="PPO"),
                    "gif_sha256": _sha256(gif),
                })
                staging.rename(folder)
    return path, "measured_trace"


def _archived_replay(root, source, provenance, route_points):
    folder = root / "cases" / str(route_points) / source.trial / source.direction / f"{source.timesteps:08d}"
    payload = _read_json(folder / "result.json")
    if payload["replay_version"] != REPLAY_VERSION or payload.get("pedal_from_reset", False):
        raise ValueError(f"{folder}: unexpected archived intervention mode")
    for key in SOURCE_DIGEST_KEYS:
        if payload["source"][key] != provenance[key]:
            raise ValueError(f"{folder}: archived replay source differs on {key}")
    path = folder / "steps.jsonl.gz"
    if payload["intervention_applied"] and payload["trace_sha256"] != _sha256(path):
        raise ValueError(f"{folder}: archived intervention trace differs")
    return payload, path


def evaluate_source(
    source: EpisodeSource, output_root: Path, *, saved_replay_root: Path | None = None,
    ordinary_only: bool = False,
) -> dict:
    from evaluation_results import _write_json, _write_jsonl_record

    output_root = output_root.resolve()
    protected = [source.trial_root.resolve(), CPU_ARCHIVE.resolve()]
    if saved_replay_root is not None:
        protected.append(saved_replay_root.resolve())
    if any(output_root.is_relative_to(root) or root.is_relative_to(output_root) for root in protected):
        raise ValueError("Choose a replay directory separate from the original runs and archived replays")
    result, ordinary_rows, provenance = load_saved_evaluation(source)
    ordinary_gif_path, ordinary_kind = _ordinary_gif(source, result, ordinary_rows, provenance, output_root)
    if ordinary_only:
        return {"case_id": source.case_id, "intervention_status": "ordinary_gif", "ordinary_gif": str(ordinary_gif_path)}

    folder = source.destination(output_root)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with folder.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if folder.exists():
            data = _read_json(folder / "result.json")
            if data["replay_version"] != REPLAY_VERSION or any(
                data["source"][key] != provenance[key] for key in SOURCE_DIGEST_KEYS
            ):
                raise ValueError(f"{folder}: cached replay belongs to another source")
            if data["intervention_applied"] and (
                data["trace_sha256"] != _sha256(folder / "steps.jsonl.gz")
                or data["gif_sha256"] != _sha256(folder / data["gif"])
            ):
                raise ValueError(f"{folder}: cached replay trace or GIF differs")
            return data

        branch = _find_branch(ordinary_rows)
        actionable = branch is not None and branch < len(ordinary_rows) - 1
        status = "applied" if actionable else "30m_not_reached" if branch is None else "terminal_at_30m"
        episode, checks = result["episodes"][0], None
        route_points = len(_read_json(source.run / "effective_config.json")["environment"]["route_points"]["distances_m"])
        with TemporaryDirectory(dir=folder.parent) as scratch:
            staging = Path(scratch) / "episode"
            staging.mkdir()
            gif_path, trace_path = staging / "episode_0001.gif", staging / "steps.jsonl.gz"
            gif_kind, gif_verification = None, None
            if saved_replay_root is not None:
                archive, archive_trace = _archived_replay(saved_replay_root, source, provenance, route_points)
                if archive["branch_step"] != branch or archive["intervention_applied"] != actionable:
                    raise ValueError(f"{archive_trace}: archived intervention point differs from normal evaluation")
                episode, checks = archive["episode"], archive["verification"]
                if actionable:
                    trace_path.write_bytes(archive_trace.read_bytes())
                    with gzip.open(trace_path, "rt", encoding="utf-8") as stream:
                        intervention_rows = [json.loads(line) for line in stream]
                    gif_kind = "measured_trace"
            elif actionable:
                checkpoint = Path(provenance["checkpoint"])
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"{checkpoint}: this rollout reached 30 m and requires the original policy")
                if _sha256(checkpoint) != provenance["model_sha256"]:
                    raise ValueError(f"{checkpoint}: policy does not match the normal evaluation")
                gif_kind = "metadrive_render" if source.final else "measured_trace"
                intervention_rows, episode, checks = _replay(
                    source, result, ordinary_rows, provenance, branch,
                    gif=gif_path if gif_kind == "metadrive_render" else None,
                    recorded_prefix=source.trial_root.resolve().is_relative_to(CPU_ARCHIVE.resolve()),
                )
                gif_verification = checks.get("gif_verification")
                with gzip.open(trace_path, "wt", encoding="utf-8", compresslevel=4) as stream:
                    for row in intervention_rows:
                        _write_jsonl_record(stream, row)
            if gif_kind == "measured_trace":
                gif_verification = _render_trace(
                    gif_path, source, result, intervention_rows, provenance, mode="30 m pedal", branch_step=branch,
                )
            data = {
                "replay_version": REPLAY_VERSION, "source": provenance, "case_id": source.case_id,
                "route_points": route_points, "trial": source.trial, "direction": source.direction,
                "x_timesteps": source.timesteps, "branch_distance_threshold_m": BRANCH_DISTANCE_M,
                "branch_step": branch,
                "branch_distance_m": _distance_to_entry(ordinary_rows[branch]) if branch is not None else None,
                "branch_in_target_lane": ordinary_rows[branch]["in_target_lane"] if branch is not None else None,
                "lane_kept_through_branch": all(row["in_target_lane"] for row in ordinary_rows[:branch + 1])
                if branch is not None else None,
                "intervention_applied": actionable, "intervention_status": status,
                "episode": episode, "verification": checks,
                "trace_sha256": _sha256(trace_path) if actionable else None,
                "gif": gif_path.name if actionable else None,
                "gif_sha256": _sha256(gif_path) if actionable else None,
                "gif_kind": gif_kind, "gif_verification": gif_verification,
                "ordinary_gif": str(ordinary_gif_path), "ordinary_gif_kind": ordinary_kind,
            }
            _write_json(staging / "result.json", data)
            staging.rename(folder)
    return data


def _campaign_sources(runs: Path, phase: str, condition: str | None):
    from .round12_comparison import (
        LEGACY_ROUND12, MULTI, SELECTED, _control, _treatment,
    )

    for name in ((condition,) if condition else SELECTED):
        if name not in SELECTED:
            raise ValueError(f"{name}: this condition is not part of the Round 12 continuation")
        for trial in TRIALS:
            for direction in MAP_SEEDS:
                for step in CHECKPOINTS:
                    control = _control(runs, name, trial, direction, step)
                    treatment = _treatment(runs, phase, name, trial, direction, step)
                    for picked in (control, treatment):
                        source = EpisodeSource(picked.trial_root, picked.trial, picked.direction, picked.step)
                        archive = (LEGACY_ROUND12 / "pedal_intervention"
                                   if picked.origin == "archived" and picked.condition == MULTI else None)
                        yield source, picked.replay_root, {"saved_replay_root": archive}


def _run(tasks, jobs):
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {
            pool.submit(evaluate_source, source, root, **options): source for source, root, options in tasks
        }
        try:
            for count, future in enumerate(as_completed(futures), start=1):
                source = futures[future]
                data = future.result()
                print(f"{count}/{len(tasks)} {source.trial_root.parent.parent.name} {source.condition} {source.trial} "
                      f"{source.case_id} {data['intervention_status']}", flush=True)
        finally:
            for future in futures:
                future.cancel()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    roots = parser.add_mutually_exclusive_group(required=True)
    roots.add_argument("--trial-root", type=Path, help="One condition and trial directory")
    roots.add_argument("--arm-root", type=Path, help="Root of a complete set of condition/trial directories")
    roots.add_argument("--campaign-root", type=Path, help="Round 12 output root containing control and treatment arms")
    parser.add_argument("--phase", choices=("fixed15", "heading"), help="Campaign treatment arm to compare")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--saved-replay-root", type=Path, help="Reuse Round 12 archived pedal traces")
    parser.add_argument("--condition", choices=tuple(CONDITIONS))
    parser.add_argument("--trial", choices=tuple(TRIALS))
    parser.add_argument("--model", choices=tuple(MAP_SEEDS))
    parser.add_argument("--checkpoint", default="all", help="'all', 'intermediate', 'final', or a checkpoint step count")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--ordinary-only", action="store_true", help="Generate missing ordinary GIFs only")
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".runtime/mplconfig"))
    if args.campaign_root:
        if (not args.phase or args.output_root or args.saved_replay_root or args.model or args.trial or args.ordinary_only
                or args.checkpoint != "all"):
            parser.error("Use --phase with --campaign-root, and optionally --condition or --jobs")
        _run(list(_campaign_sources(args.campaign_root.resolve(), args.phase, args.condition)), args.jobs)
        return
    if args.phase:
        parser.error("--phase requires --campaign-root")

    sample_root = args.trial_root.resolve() if args.trial_root else None
    arm_root = args.arm_root.resolve() if args.arm_root else sample_root.parents[1]
    output_root = (args.output_root or arm_root / "pedal_intervention").resolve()
    trial_roots = (
        [sample_root] if sample_root else
        sorted(root for root in arm_root.glob("*/*") if (root / "input_profile.toml").is_file())
    )
    sources = []
    for root in trial_roots:
        if (args.condition and args.condition != root.parent.name) or (args.trial and args.trial != root.name):
            continue
        for direction in ((args.model,) if args.model else MAP_SEEDS):
            summary = root / "roach" / direction / "training_summary.json"
            if not summary.is_file():
                parser.error(f"Training summary is missing: {summary}")
            steps = _read_json(summary)["checkpoints"]
            if args.checkpoint == "final":
                steps = steps[-1:]
            elif args.checkpoint == "intermediate":
                steps = steps[:-1]
            elif args.checkpoint != "all":
                if not args.checkpoint.isdecimal() or int(args.checkpoint) not in steps:
                    parser.error(f"{root}/{direction}: invalid checkpoint {args.checkpoint}")
                steps = [int(args.checkpoint)]
            sources.extend(EpisodeSource(root, root.name, direction, step) for step in steps)
    if not sources:
        parser.error("No matching evaluation sources")
    options = {
        "saved_replay_root": args.saved_replay_root.resolve() if args.saved_replay_root else None,
        "ordinary_only": args.ordinary_only,
    }
    _run([(source, output_root, options) for source in sources], args.jobs)


if __name__ == "__main__":
    main()
