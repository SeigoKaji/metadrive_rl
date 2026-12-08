"""Train and evaluate the remaining Round 12 PPO conditions."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
import os
from pathlib import Path
import tomllib

from lookahead_learning.adapter import PREVIEW_FEATURE_DIM
from lookahead_learning.geometry import ROUTE_POINT_DISTANCES_M
from project_paths import OUTPUT_DIR, PROJECT_ROOT

from .round8_settings import MAP_SEEDS, REQUESTED_TIMESTEPS
from .round12_heading_calibration import HEADING_WEIGHT
from .run_round9 import SPAWN_SPEED_KMH, _command, _freeze_profile
from .run_round10 import _overlaps_archive
from .run_round10_lookahead import TRIALS, _train_configured_case
from .run_round11 import CONDITIONS, _overlaps, _profile as cpu_profile
from .run_round12_fixed_points import DEFAULT_OUTPUT as ORIGINAL_ROUND12, FIXED_POINT_DISTANCES_M, PROTECTED


DEFAULT_OUTPUT = OUTPUT_DIR / "round12_extension_cpu_metadrive"
SMOKE_OUTPUT = OUTPUT_DIR / "round12_extension_cpu_metadrive_smoke"
COMBINED_OUTPUT = OUTPUT_DIR / "round12_combined_cpu_metadrive"
COMBINED_SMOKE_OUTPUT = OUTPUT_DIR / "round12_combined_cpu_metadrive_smoke"
CPU_ARCHIVE = PROJECT_ROOT / "docs/cpu_metadrive_artifacts"
FIXED15_CONDITIONS = ("standard_1s", "single_5s_w002")
HEADING_CONDITIONS = (*FIXED15_CONDITIONS, "multi_1to5s_w005")
FIXED15 = "fixed15"
CONTROL = "control"
HEADING = "heading"
COMBINED = "fixed15_heading"
ARMS = (FIXED15, CONTROL, HEADING, COMBINED)
FIXED15_ARMS = (FIXED15, COMBINED)
HEADING_ARMS = (HEADING, COMBINED)
HEADING_OPTIONS = {"heading_reward_enabled": True, "heading_weight": HEADING_WEIGHT}
HEADING_REWARD = {"enabled": True, "weight": HEADING_WEIGHT}
# Other controls either have their checkpoint or do not reach the intervention threshold.
CONTROL_REPLICA_CASES = {
    (name, trial, direction)
    for name in FIXED15_CONDITIONS for trial in TRIALS for direction in MAP_SEEDS
} - {("single_5s_w002", "D", "X-L")}


def control_trial_root(condition: str, trial: str) -> Path:
    round_number = CONDITIONS[condition].experiment_round
    return CPU_ARCHIVE / f"ppo_round{round_number}_cpu_metadrive" / condition / trial


def _profile(arm: str, condition: str, trial: str) -> bytes:
    source = control_trial_root(condition, trial) / "input_profile.toml"
    content = source.read_bytes()
    if content != cpu_profile(CONDITIONS[condition], "cpu"):
        raise ValueError(f"{source}: archived control profile differs from the CPU experiment profile")
    if arm not in FIXED15_ARMS:
        return content

    expected = tomllib.loads(content.decode("utf-8"))
    expected["lookahead"]["route_point_distances_m"] = list(FIXED_POINT_DISTANCES_M)
    marker = b"route_points_enabled = true\n"
    distances = f"route_point_distances_m = {list(FIXED_POINT_DISTANCES_M)}\n".encode()
    candidate = content.replace(marker, marker + distances, 1)
    if tomllib.loads(candidate.decode("utf-8")) != expected:
        raise ValueError(f"{source}: candidate must differ only in fixed-distance route points")
    return candidate


def _distances(arm: str) -> tuple[float, ...]:
    return FIXED_POINT_DISTANCES_M if arm in FIXED15_ARMS else ROUTE_POINT_DISTANCES_M


def _observation_dim(arm: str, condition: str) -> int:
    added_points = len(_distances(arm)) - len(ROUTE_POINT_DISTANCES_M)
    return CONDITIONS[condition].observation_dim + PREVIEW_FEATURE_DIM * added_points


def _compare_initialization(root: Path, condition: str, trial: str, model: str, *, arm: str = HEADING) -> dict:
    from .round11_followup2_audit import equal, read

    relative = Path("roach") / model / "initialization.json"
    actual = read(root / relative)
    digest = actual.pop("policy_sha256")
    if arm == COMBINED:
        if condition in FIXED15_CONDITIONS:
            sources = {"same_computer_fixed15": DEFAULT_OUTPUT / FIXED15 / condition / trial / relative}
        else:
            sources = {"archived_fixed15": CPU_ARCHIVE / ORIGINAL_ROUND12.name / condition / trial / relative}
        sources = {key: path for key, path in sources.items() if path.is_file()}
    else:
        sources = {"archived": control_trial_root(condition, trial) / relative}
    if arm == HEADING and (condition, trial, model) in CONTROL_REPLICA_CASES:
        control_path = Path(CONTROL) / condition / trial / relative
        companion = root.parents[2] / control_path
        sources["same_computer_replica"] = companion if companion.is_file() else DEFAULT_OUTPUT / control_path
    controls = {}
    for role, path in sources.items():
        saved = read(path)
        reference_digest = saved.pop("policy_sha256")
        equal(actual, saved, (root / relative, role, "fresh initialization"))
        controls[role] = {"path": str(path), "policy_sha256": reference_digest, "matches": digest == reference_digest}
    if "same_computer_replica" in controls:
        equal(controls["same_computer_replica"]["matches"], True, (root / relative, "same-computer policy at step 0"))
    return {"policy_sha256": digest, **actual, "controls": controls}


def _audit_training(root: Path, arm: str, condition: str, trial: str, model: str) -> None:
    from .round11_followup2_audit import box_repr, digest, equal, read

    relative = Path("roach") / model / "effective_config.json"
    control = control_trial_root(condition, trial)
    expected = read(control / relative)
    profile = root / "input_profile.toml"
    expected["profile"] = str(profile)
    environment = expected["environment"]
    environment["source"].update(path=str(profile), sha256=digest(profile))
    if arm in HEADING_ARMS:
        environment["heading_reward"] = HEADING_REWARD
    if arm in FIXED15_ARMS:
        distances = list(FIXED_POINT_DISTANCES_M)
        environment["lookahead"]["route_point_distances_m"] = distances
        environment["route_points"]["distances_m"] = distances
        old_dim = CONDITIONS[condition].observation_dim
        new_dim = _observation_dim(arm, condition)
        space = environment["observation_space"]
        space["shape"] = [new_dim]
        space["low"].extend([0.0] * (new_dim - old_dim))
        space["high"].extend([1.0] * (new_dim - old_dim))
        ppo = expected["ppo"]
        ppo["observation_space"] = box_repr(space)
        ppo["policy_architecture"] = ppo["policy_architecture"].replace(
            f"in_features={old_dim},", f"in_features={new_dim},",
        )
    actual = read(root / relative)
    equal(actual.keys(), expected.keys(), (root / relative, "config sections"))
    for section in expected:
        equal(actual[section], expected[section], (root / relative, section))
    audit = {
        "arm": arm,
        "condition": condition,
        "trial": trial,
        "direction": model,
        "control_effective_config": str(control / relative),
        "control_effective_config_sha256": digest(control / relative),
        "effective_config_sha256": digest(root / relative),
        "expected_observation_dim": _observation_dim(arm, condition),
        "route_point_distances_m": list(_distances(arm)),
    }
    if arm in HEADING_ARMS:
        audit["heading_reward"] = HEADING_REWARD
        audit["initialization"] = _compare_initialization(root, condition, trial, model, arm=arm)
    destination = root / relative.parent / "control_config_audit.json"
    pending = destination.with_suffix(".json.tmp")
    pending.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    pending.replace(destination)


def _evaluate_finished(root: Path, arm: str, condition: str, trial: str, model: str, *, smoke: bool) -> None:
    import fcntl

    import torch

    from .evaluate import EVALUATION_SEED, _evaluate
    from .round6_report import _require_fields
    from .round10_matrix_evaluate import _cases

    torch.set_num_threads(1)
    directory = root / "roach" / model
    distances = _distances(arm)
    with (directory / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not smoke:
            _audit_training(root, arm, condition, trial, model)
        for case in _cases(
            root, model, trial, REQUESTED_TIMESTEPS, comparison_condition=condition,
            training_device="cpu", route_point_distances_m=distances, smoke=smoke,
        ):
            case = replace(case, experiment_round=12)
            record_media = case.stage == "comparison_x"
            result = _evaluate(case, root, record_media=record_media)
            if result.get("heading_reward") != (HEADING_REWARD if arm in HEADING_ARMS else None):
                raise ValueError(f"{case.id}: unexpected heading reward settings in evaluation")
            _require_fields(result, {
                "status": "success", "deterministic": True, "evaluation_seed": EVALUATION_SEED,
                "evaluation_episodes": 1, "vec_observation_normalization": False, "vec_reward_normalization": False,
                "experiment_round": 12, "route_point_distances_m": list(distances),
                "comparison_condition": condition, "prediction_reward_weight": CONDITIONS[condition].prediction_weight,
            }, root / "evaluation" / case.id / "result.json")
            episode, = result["episodes"]
            if (episode["initial_speed_kmh"] != SPAWN_SPEED_KMH
                    or len(result["initial_observation"]) != _observation_dim(arm, condition)
                    or record_media and not (root / result["gif"]).is_file()):
                raise ValueError(f"{case.id}: unexpected initial observation, speed, or missing GIF")
            print(f"{case.id} transitions={case.x_timesteps} end={episode['termination_reason']} "
                  f"reward={result['mean_total_reward']:.3f}", flush=True)


def _run_case(trial_root: Path, condition: str, trial: str, model: str, args: argparse.Namespace) -> None:
    phases = ("train", "evaluate") if args.phase == "all" else (args.phase,)
    options = ("--arm", args.arm, "--condition", condition, "--trial", trial, "--model", model)
    if args.smoke:
        options += ("--smoke",)
    if args.resume:
        options += ("--resume",)
    for phase in phases:
        _command(
            trial_root, trial_root / "input_profile.toml", f"{model}-{phase}", "round12_extension",
            "--worker", "--phase", phase, *options,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--arm", choices=ARMS, default=FIXED15)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--phase", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--condition", choices=HEADING_CONDITIONS)
    parser.add_argument("--trial", choices=TRIALS)
    parser.add_argument("--model", choices=MAP_SEEDS)
    parser.add_argument("--smoke", action="store_true", help="Two short rollouts in one preflight case")
    parser.add_argument("--resume", action="store_true", help="Resume training and reuse verified evaluations")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    arm_conditions = HEADING_CONDITIONS if args.arm in HEADING_ARMS else FIXED15_CONDITIONS
    if args.condition and args.condition not in arm_conditions:
        parser.error("This arm uses the existing 1–5 s, weight 0.05 results.")
    main_root, smoke_root = (COMBINED_OUTPUT, COMBINED_SMOKE_OUTPUT) if args.arm == COMBINED else (
        DEFAULT_OUTPUT, SMOKE_OUTPUT,
    )
    other_roots = (DEFAULT_OUTPUT, SMOKE_OUTPUT) if args.arm == COMBINED else (COMBINED_OUTPUT, COMBINED_SMOKE_OUTPUT)
    root = (args.output_root or (smoke_root if args.smoke else main_root)).resolve()
    if _overlaps(root, (*PROTECTED, CPU_ARCHIVE, ORIGINAL_ROUND12, *other_roots)) or _overlaps_archive(root):
        parser.error("Select an output root separate from the existing comparisons.")
    incompatible_root = main_root if args.smoke else smoke_root
    if _overlaps(root, (incompatible_root,)):
        parser.error("Select separate smoke and production output roots.")

    if args.worker:
        if not (args.output_root and args.condition and args.trial and args.model and args.phase != "all"
                and root.parts[-3:] == (args.arm, args.condition, args.trial)):
            parser.error("The worker requires its exact arm/condition/trial directory, direction and phase.")
        profile = root / "input_profile.toml"
        if profile.read_bytes() != _profile(args.arm, args.condition, args.trial):
            raise ValueError(f"{profile}: CPU input profile differs from the selected arm")
        os.environ["SCS_TRANSFER_PROFILE"] = str(profile)
        if args.phase == "train":
            _train_configured_case(
                root, args.model, args.trial, _observation_dim(args.arm, args.condition),
                smoke=args.smoke, resume=args.resume, prediction_weight=CONDITIONS[args.condition].prediction_weight,
                device="cpu", arrival_reward_mode="metadrive",
                **(HEADING_OPTIONS if args.arm in HEADING_ARMS else {}),
            )
        else:
            _evaluate_finished(root, args.arm, args.condition, args.trial, args.model, smoke=args.smoke)
        return

    if args.smoke and not (args.condition and args.trial and args.model and args.jobs == 1):
        parser.error("The smoke run requires one condition, trial and model, with --jobs 1.")
    conditions = (args.condition,) if args.condition else arm_conditions
    trials = (args.trial,) if args.trial else TRIALS
    models = (args.model,) if args.model else MAP_SEEDS
    cases = [(name, trial, model) for name in conditions for trial in trials for model in models
             if args.arm != CONTROL or (name, trial, model) in CONTROL_REPLICA_CASES]
    if not cases:
        parser.error("The selected control already has the required evaluation results.")
    trial_roots = {(name, trial): root / args.arm / name / trial for name, trial, _ in cases}
    if any(path.resolve() != path for path in trial_roots.values()):
        parser.error("Select arm, condition and trial directories within the output root.")
    for (name, trial), trial_root in trial_roots.items():
        content = _profile(args.arm, name, trial)
        if args.phase == "evaluate":
            if (trial_root / "input_profile.toml").read_bytes() != content:
                raise ValueError(f"{trial_root}: CPU input profile differs from the selected arm")
        else:
            _freeze_profile(trial_root, content)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(_run_case, trial_roots[name, trial], name, trial, model, args): (name, trial, model)
            for name, trial, model in cases
        }
        try:
            for count, future in enumerate(as_completed(futures), start=1):
                future.result()
                name, trial, model = futures[future]
                print(f"{count}/{len(futures)} {args.phase} complete: {name} {trial} {model}", flush=True)
        finally:
            for future in futures:
                future.cancel()


if __name__ == "__main__":
    main()
