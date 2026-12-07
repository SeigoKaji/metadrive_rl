"""Train and evaluate Round 11 CPU PPO with the reward's current target speed as one input."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path

from project_paths import OUTPUT_DIR

from .round8_settings import MAP_SEEDS, REQUESTED_TIMESTEPS
from .run_round9 import SPAWN_SPEED_KMH, TARGET_LANES, _command, _freeze_profile
from .run_round10 import _overlaps_archive
from .run_round10_lookahead import TRIALS, _train_configured_case
from .run_round11 import (
    CONDITIONS, CPU_LOOKAHEAD_OUTPUT, CPU_STANDARD_OUTPUT, LOOKAHEAD_OUTPUT, ROUND11_ARCHIVE,
    STANDARD_OUTPUT, _overlaps, _profile,
)


DEFAULT_OUTPUT = OUTPUT_DIR / "round11_followup2_cpu_metadrive"
CONTROL_ROOTS = {
    "standard_1s": CPU_STANDARD_OUTPUT,
    "single_5s_w002": CPU_LOOKAHEAD_OUTPUT,
    "multi_1to5s_w005": CPU_LOOKAHEAD_OUTPUT,
}
PROTECTED = (
    *CONTROL_ROOTS.values(), STANDARD_OUTPUT, LOOKAHEAD_OUTPUT, ROUND11_ARCHIVE,
    OUTPUT_DIR / "round11_followup1_cpu_metadrive",
)


def _manifest(root: Path, smoke: bool, *, create: bool) -> None:
    marker = root / "experiment.json"
    expected = {"experiment": "round11_followup2", "device": "cpu", "target_speed_observation": True, "smoke": smoke}
    if create:
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".experiment.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not marker.exists():
                if any((root / name).exists() for name in CONTROL_ROOTS):
                    raise ValueError(f"{root}: existing condition files require a fresh output root")
                with marker.open("x", encoding="utf-8") as stream:
                    json.dump(expected, stream, indent=2)
                    stream.write("\n")
    if json.loads(marker.read_text(encoding="utf-8")) != expected:
        raise ValueError(f"{root}: output root belongs to a different experiment or smoke mode")


def _smoke_cases(root: Path, model: str, trial: str, name: str):
    from .round6_settings import NUM_ENVS
    from .round10_matrix_evaluate import MatrixCase
    from .train import ROUND6_SMOKE_ROLLOUT_STEPS, ROUND8_CONDITIONS, _read_json

    directory = root / "roach" / model
    summary = _read_json(directory / "training_summary.json")
    config = _read_json(directory / "effective_config.json")
    environment = config["environment"]
    rollout = NUM_ENVS * ROUND6_SMOKE_ROLLOUT_STEPS
    budget = 2 * rollout
    if (summary["status"] != "success" or not summary["smoke"] or not config["smoke"]
            or summary["checkpoints"] != [rollout, budget] or summary["trial"] != trial
            or config["requested_total_timesteps"] != budget
            or config["trial"] != trial or environment.get("target_speed_observation") is not True
            or environment["observation_space"]["shape"] != [CONDITIONS[name].observation_dim + 1]
            or config["ppo"]["device"] != "cpu" or environment.get("arrival_reward_mode") != "metadrive"
            or environment["lookahead"]["prediction_reward_weight"] != CONDITIONS[name].prediction_weight):
        raise ValueError(f"{directory}: expected a completed smoke run with the target speed observation")
    condition = replace(ROUND8_CONDITIONS[model], speed_kmh=SPAWN_SPEED_KMH, requested_total_timesteps=budget)
    for step in summary["checkpoints"]:
        checkpoint = directory / "checkpoints" / f"{step:08d}.zip"
        ledger = _read_json(checkpoint.with_suffix(".json"))
        final = step == budget
        if (ledger["update"]["stage_timesteps"] != step
                or final and ledger["model_sha256"] != summary["model_sha256"]):
            raise ValueError(f"{checkpoint}: unexpected smoke ledger")
        yield MatrixCase(
            model, "X", MAP_SEEDS[model], SPAWN_SPEED_KMH, "comparison_x" if final else "diagnostics",
            directory / "final.zip" if final else checkpoint, 0, 0,
            suffix="-roach" if final else f"-roach-{step:08d}", expected_sha256=ledger["model_sha256"],
            condition=condition, target_lane_number=TARGET_LANES[model], profile_sha256=environment["source"]["sha256"],
            x_timesteps=step, trial=trial, budget=budget, lookahead_variant=CONDITIONS[name].variant,
            comparison_condition=name, training_device="cpu",
        )


def _evaluate_finished(root: Path, model: str, trial: str, name: str, *, smoke: bool) -> None:
    import torch

    from .evaluate import EVALUATION_SEED, _evaluate
    from .round6_report import _require_fields
    from .round10_matrix_evaluate import _cases

    torch.set_num_threads(1)
    directory = root / "roach" / model
    with (directory / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cases = _smoke_cases(root, model, trial, name) if smoke else _cases(
            root, model, trial, REQUESTED_TIMESTEPS, comparison_condition=name, training_device="cpu",
            target_speed_observation=True,
        )
        for case in cases:
            result = _evaluate(case, root, record_media=False)
            _require_fields(result, {
                "status": "success", "deterministic": True, "evaluation_seed": EVALUATION_SEED,
                "evaluation_episodes": 1, "vec_observation_normalization": False, "vec_reward_normalization": False,
                "target_speed_observation": True,
            }, root / "evaluation" / case.id / "result.json")
            episode = result["episodes"][0]
            if (episode["initial_speed_kmh"] != SPAWN_SPEED_KMH
                    or len(result["initial_observation"]) != CONDITIONS[name].observation_dim + 1):
                raise ValueError(f"{case.id}: unexpected reset observation or measured speed")
            print(f"{case.id} transitions={case.x_timesteps} end={episode['termination_reason']} "
                  f"reward={result['mean_total_reward']:.3f}", flush=True)


def _run_case(trial_root: Path, name: str, trial: str, model: str, args: argparse.Namespace) -> None:
    phases = ("train", "evaluate") if args.phase == "all" else (args.phase,)
    options = ("--comparison-condition", name, "--trial", trial, "--model", model)
    if args.smoke:
        options += ("--smoke",)
    if args.resume:
        options += ("--resume",)
    for phase in phases:
        _command(
            trial_root, trial_root / "input_profile.toml", f"{model}-{phase}", "run_round11_followup2",
            "--worker", "--phase", phase, *options,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--phase", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--comparison-condition", choices=CONTROL_ROOTS)
    parser.add_argument("--trial", choices=TRIALS)
    parser.add_argument("--model", choices=MAP_SEEDS)
    parser.add_argument("--smoke", action="store_true", help="Train two 8-step rollouts and evaluate both checkpoints")
    parser.add_argument("--resume", action="store_true", help="Resume or verify a previously started run")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    default = DEFAULT_OUTPUT / "preflight" / "smoke" if args.smoke else DEFAULT_OUTPUT
    root = (args.output_root or default).resolve()
    if _overlaps(root, PROTECTED) or _overlaps_archive(root):
        parser.error("Select a separate output root for follow-up 2.")

    if args.worker:
        name, trial, model = args.comparison_condition, args.trial, args.model
        if not (args.output_root and name and trial and model and args.phase != "all"
                and root.parts[-2:] == (name, trial)):
            parser.error("The worker requires its exact condition/trial directory, model and phase.")
        _manifest(root.parents[1], args.smoke, create=False)
        profile = root / "input_profile.toml"
        condition = CONDITIONS[name]
        if profile.read_bytes() != _profile(condition, "cpu"):
            raise ValueError(f"{profile}: CPU profile differs from the control")
        os.environ["SCS_TRANSFER_PROFILE"] = str(profile)
        if args.phase == "train":
            _train_configured_case(
                root, model, trial, condition.observation_dim + 1, smoke=args.smoke, resume=args.resume,
                prediction_weight=condition.prediction_weight, device="cpu", arrival_reward_mode="metadrive",
                target_speed_observation=True,
            )
        else:
            _evaluate_finished(root, model, trial, name, smoke=args.smoke)
        return

    if args.smoke and root == DEFAULT_OUTPUT.resolve():
        parser.error("Use a separate smoke output root.")
    names = (args.comparison_condition,) if args.comparison_condition else CONTROL_ROOTS
    trials = (args.trial,) if args.trial else TRIALS
    models = (args.model,) if args.model else MAP_SEEDS
    jobs = []
    for name in names:
        content = _profile(CONDITIONS[name], "cpu")
        for trial in trials:
            source = CONTROL_ROOTS[name] / name / trial / "input_profile.toml"
            if source.read_bytes() != content:
                raise ValueError(f"{source}: saved CPU profile differs from run_round11")
            jobs.extend((root / name / trial, name, trial, model, content) for model in models)

    _manifest(root, args.smoke, create=args.phase != "evaluate")
    for trial_root, _, _, _, content in jobs:
        _freeze_profile(trial_root, content)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(_run_case, trial_root, name, trial, model, args): (name, trial, model)
            for trial_root, name, trial, model, _ in jobs
        }
        try:
            for count, future in enumerate(as_completed(futures), start=1):
                future.result()
                print(f"{count}/{len(jobs)} {args.phase} complete: {' '.join(futures[future])}", flush=True)
        finally:
            for future in futures:
                future.cancel()


if __name__ == "__main__":
    main()
