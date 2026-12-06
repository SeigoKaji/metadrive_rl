"""Train or evaluate one standing-start scratch control at the extension budget."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import fcntl
from pathlib import Path

from .from_rest_extension import (
    BASELINE_STEPS, DEFAULT_OUTPUT as WARM_OUTPUT, DIAGNOSTIC_DIR, EXTENSION_STEPS,
    SPAWN_SPEED_KMH, TRIALS, _copy, _json, _sha256,
)
from .round6_settings import TRIALS as PPO_TRIALS
from .round8_settings import MAP_SEEDS, POINTS_VARIANT, ROLLOUT_SIZE
from .run_round8 import DEFAULT_OUTPUT as ROUND8_OUTPUT, Workflow


DEFAULT_OUTPUT = DIAGNOSTIC_DIR / "scratch"
REPLICATION_OUTPUT = DIAGNOSTIC_DIR / "scratch_replications"
SCRATCH_STEPS = tuple(step - BASELINE_STEPS for step in EXTENSION_STEPS)
BUDGET = SCRATCH_STEPS[-1]
REPLICATION_SEEDS = (1, 2)
LANE_MILESTONES = ("turn_entry_without_departure", "turn_pass_without_departure", "goal_without_departure")


def _check_reference(run: Path, model: str, profile: Path) -> dict:
    path = run / "warm_effective_config.json"
    ref = _json(path)
    ppo = ref["ppo"]
    continuation = ref["continuation"]
    if (
        ref["condition"]["id"] != model
        or ref["trial"] != TRIALS[model]
        or ref["smoke"]
        or ref["environment"]["spawn_speed_kmh"] != SPAWN_SPEED_KMH
        or ref["environment"]["source"]["sha256"] != _sha256(profile)
        or ppo["rl_seed"] != 0
        or ppo["learning_rate"] != PPO_TRIALS[TRIALS[model]].final_learning_rate
        or ppo["learning_rate_schedule"] != "constant"
        or ppo["checkpoint_interval_transitions"] != ROLLOUT_SIZE
        or ppo["net_arch"] != {"pi": [POINTS_VARIANT.hidden_width] * 2, "vf": [POINTS_VARIANT.hidden_width] * 2}
        or continuation["baseline_timesteps"] != BASELINE_STEPS
        or continuation["additional_actual_timesteps"] != BUDGET
    ):
        raise ValueError(f"Unexpected standing-start extension settings for {model}: {path}")
    return ref


def _check_config(config: dict, reference: dict, path: Path, *, seed: int, budget: int) -> None:
    environment = deepcopy(reference["environment"])
    if "speed_reward_reference_kmh" in config["environment"]:
        environment.setdefault("speed_reward_reference_kmh", environment["host"]["vehicle_config"]["max_speed_km_h"])
    environment["source"]["path"] = config["environment"]["source"]["path"]
    ppo = {**reference["ppo"], "planned_rollouts": budget // ROLLOUT_SIZE, "rl_seed": seed}
    if config["smoke"]:
        from .train import ROUND6_SMOKE_ROLLOUT_STEPS

        size = ppo["num_envs"] * ROUND6_SMOKE_ROLLOUT_STEPS
        ppo.update(n_steps=ROUND6_SMOKE_ROLLOUT_STEPS, checkpoint_interval_transitions=size,
                   planned_gradient_updates_per_rollout=size // ppo["batch_size"] * ppo["n_epochs"],
                   planned_rollouts=2)
    if (
        config["environment"] != environment
        or config["ppo"] != ppo
        or any(config[key] != reference[key] for key in ("evaluation", "trial", "versions"))
    ):
        raise ValueError(f"Scratch settings differ from the standing-start extension: {path}")


def _check_selection(summary: dict, path: Path, *, seed: int, budget: int, smoke: bool) -> None:
    if (
        summary["smoke"] != smoke
        or summary.get("replication_training_seed", 0) != seed
        or summary.get("replication_target_timesteps", BUDGET) != budget
        or (not smoke and summary["requested_total_timesteps"] != budget)
    ):
        raise ValueError(f"Use a separate output directory for this seed and checkpoint budget: {path}")


def _train(root: Path, model_id: str, *, smoke: bool, training_seed: int, budget: int) -> None:
    from torch import set_num_threads
    from stable_baselines3.common.utils import set_random_seed

    from lookahead_learning.checkpoint import set_lookahead_model_metadata

    from .train import ROUND8_CONDITIONS, Round6PPO, TrainingRun

    run = root / model_id
    reference = _check_reference(run, model_id, run / "input_profile.toml")
    condition = replace(ROUND8_CONDITIONS[model_id], speed_kmh=SPAWN_SPEED_KMH,
                        requested_total_timesteps=budget)
    summary_path = run / "training_summary.json"
    if summary_path.is_file():
        _check_selection(_json(summary_path), summary_path, seed=training_seed, budget=budget, smoke=smoke)

    class ScratchPPO(Round6PPO):
        def learn(self, *args, **kwargs):
            # Use the same collection seed offset as the seed-0 comparison.
            set_random_seed((training_seed + BASELINE_STEPS + self.num_timesteps) % 2**32)
            return super().learn(*args, **kwargs)

    class ScratchRun(TrainingRun):
        def __init__(self):
            vehicle_limit = reference["environment"]["host"]["vehicle_config"]["max_speed_km_h"]
            super().__init__(condition, root, True, smoke, TRIALS[model_id], POINTS_VARIANT.hidden_width,
                             vehicle_max_speed_kmh=vehicle_limit)
            self.seed = training_seed
            self.learning_rate_schedule = "constant"
            self.ppo_kwargs["learning_rate"] = self.final_learning_rate

        def _create_model(self, env, source):
            device = str(self.training["device"])
            if self.history:
                step = self.history[-1]["update"]["stage_timesteps"]
                return ScratchPPO.load(self.checkpoints / f"{step:08d}.zip", env=env, device=device)
            model = ScratchPPO(self.training["policy"], env, device=device,
                               policy_kwargs=self.policy_kwargs, **self.ppo_kwargs)
            set_lookahead_model_metadata(model, self.lookahead_config)
            if model.num_timesteps != 0 or model.policy.optimizer.state:
                raise RuntimeError(f"{model_id}: scratch PPO must start with a fresh Adam optimizer")
            return model

        def _effective(self, model, environment, source):
            config = super()._effective(model, environment, source)
            _check_config(config, reference, self.config_path, seed=self.seed, budget=budget)
            config["matched_budget_control"] = {
                "warm_prior_transitions": BASELINE_STEPS,
                "scratch_prior_transitions": 0,
                "matched_additional_transitions": self.expected_steps,
                "initialization_seed": self.seed,
                "initial_collection_seed": (self.seed + BASELINE_STEPS) % 2**32,
            }
            return config

        def _write_summary(self, status: str, **extra) -> None:
            if training_seed:
                extra.update(replication_training_seed=training_seed, replication_target_timesteps=budget)
            super()._write_summary(status, warm_reference_prior_transitions=BASELINE_STEPS, **extra)

    set_num_threads(1)
    ScratchRun().run()


def _lane_preserving_milestones(trace: list[dict], goal: bool) -> dict[str, bool]:
    from .telemetry import _turn_crossing

    first_departure = next(
        (index for index, row in enumerate(trace[1:], 1) if row["in_target_lane"] is False), len(trace),
    )
    entry, exit_speed = _turn_crossing(trace[:first_departure])
    return {
        "turn_entry_without_departure": entry is not None,
        "turn_pass_without_departure": exit_speed is not None,
        "goal_without_departure": goal and first_departure == len(trace),
    }


def _evaluate(
    run: Path, model: str, *, partial: bool, smoke: bool, final_media: bool, training_seed: int, budget: int,
) -> None:
    from torch import set_num_threads

    from .environment import X_RIGHT_TURN_SEEDS, base_selection
    from .evaluate import Case, _evaluate as evaluate_case, _read_step_trace
    from .from_rest_evaluate import ROW_FIELDS, _metric_row
    from .report_assets import write_csv
    from .train import ROUND8_CONDITIONS

    summary_path = run / "training_summary.json"
    config_path = run / "effective_config.json"
    if partial and (not summary_path.is_file() or not config_path.is_file()):
        print(f"{model}: no scratch checkpoints available yet", flush=True)
        return
    summary = _json(summary_path)
    config = _json(config_path)
    ref = _check_reference(run, model, run / "input_profile.toml")
    _check_selection(summary, summary_path, seed=training_seed, budget=budget, smoke=smoke)
    _check_config(config, ref, config_path, seed=training_seed, budget=budget)
    complete = summary["status"] == "success"
    if not partial and not complete:
        raise ValueError(f"Scratch training must be complete: {summary_path}")
    if (
        summary["id"] != model
        or config["smoke"] != smoke
        or summary["source_model_sha256"] is not None
        or summary["speed_kmh"] != SPAWN_SPEED_KMH
        or base_selection().source_sha256 != config["environment"]["source"]["sha256"]
    ):
        raise ValueError(f"Unexpected scratch training metadata: {summary_path}")
    size = config["ppo"]["checkpoint_interval_transitions"]
    steps = (size, 2 * size) if smoke else tuple(step for step in SCRATCH_STEPS if step <= budget)
    if complete and (summary["actual_stage_timesteps"] != steps[-1] or summary["checkpoints"] != list(steps)):
        raise ValueError(f"Expected {len(steps)} optimized scratch checkpoints: {summary_path}")

    set_num_threads(1)
    seed = MAP_SEEDS[model]
    condition = replace(ROUND8_CONDITIONS[model], speed_kmh=SPAWN_SPEED_KMH,
                        requested_total_timesteps=summary["requested_total_timesteps"])
    report = run / "report"
    report.mkdir(exist_ok=True)
    rows = []
    reference_result = None
    label = f"scratch-replication-seed-{training_seed}" if training_seed else "scratch-from-rest"
    for step in steps:
        checkpoint = run / "checkpoints" / f"{step:08d}.zip"
        ledger = checkpoint.with_suffix(".json")
        final = step == steps[-1]
        if not complete and (final or not ledger.is_file()):
            continue
        entry = _json(ledger)
        digest = entry["model_sha256"]
        if entry["update"]["stage_timesteps"] != step or entry["update"]["experiment_id"] != model:
            raise ValueError(f"Unexpected scratch checkpoint metadata: {ledger}")
        if final:
            if digest != summary["model_sha256"] or _sha256(checkpoint) != digest:
                raise ValueError(f"Final scratch checkpoint differs from training summary: {checkpoint}")
            checkpoint = run / "final.zip"
        case = Case(
            model, condition.map_name, seed, condition.speed_kmh,
            "comparison_x" if final else "diagnostics", checkpoint, 0, 0,
            suffix=f"-{label}-{step:08d}", expected_sha256=digest, condition=condition,
            target_lane_number=2 if seed in X_RIGHT_TURN_SEEDS else 0,
            profile_sha256=base_selection().source_sha256, x_timesteps=step,
        )
        result = evaluate_case(case, run, record_media=final_media and final)
        reference_result = reference_result or result
        row = _metric_row(run, report, case, result, TRIALS[model], reference_result)
        source = "scratch_replication" if training_seed else "scratch"
        row.update(source=f"{source}_final" if final else f"{source}_checkpoint",
                   matched_additional_transitions=step, warm_cumulative_transitions=BASELINE_STEPS + step)
        if training_seed:
            row.update(training_seed=training_seed)
            row.update(_lane_preserving_milestones(_read_step_trace(run, result), row["success"]))
        rows.append(row)
        print(f"{case.id}: scratch={step}, warm={BASELINE_STEPS + step}, "
              f"progress={row['in_lane_progress_m']:.3f} m", flush=True)
    fields = (*ROW_FIELDS, "matched_additional_transitions", "warm_cumulative_transitions")
    if training_seed:
        fields = (*fields, "training_seed", *LANE_MILESTONES)
    write_csv(report / "scratch_checkpoints.csv", rows, fields)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("train", "evaluate"))
    parser.add_argument("--model", required=True, choices=TRIALS)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--warm-root", type=Path, default=WARM_OUTPUT)
    parser.add_argument("--partial", action="store_true", help="Evaluate published checkpoints while training")
    parser.add_argument("--final-media", action="store_true", help="Render media for the final evaluation")
    parser.add_argument("--smoke", action="store_true", help="Use two 8-step rollouts and a separate output root")
    parser.add_argument("--replicate-seed", type=int, choices=REPLICATION_SEEDS,
                        help="Run an independent replication with training seed 1 or 2")
    parser.add_argument("--through-step", type=int, metavar="CHECKPOINT",
                        help="Replication stopping point in full rollout increments (default: 32768)")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    training_seed = args.replicate_seed or 0
    if args.through_step is not None and (not training_seed or args.through_step not in SCRATCH_STEPS):
        parser.error("--through-step requires --replicate-seed and a full rollout checkpoint")
    budget = BUDGET
    default = DEFAULT_OUTPUT
    if training_seed:
        budget = args.through_step or SCRATCH_STEPS[0]
        default = REPLICATION_OUTPUT / f"seed_{training_seed}"
        if budget != SCRATCH_STEPS[0]:
            default /= f"through_{budget:08d}"
    root, warm = (args.output_root or default).resolve(), args.warm_root.resolve()
    other_scratch = DEFAULT_OUTPUT if training_seed else REPLICATION_OUTPUT
    protected = (warm, WARM_OUTPUT.resolve(), ROUND8_OUTPUT.resolve(), other_scratch.resolve())
    if any(root == path or root in path.parents or path in root.parents for path in protected):
        parser.error("Use a separate scratch output directory")
    if args.smoke:
        for regular in (DEFAULT_OUTPUT.resolve(), REPLICATION_OUTPUT.resolve()):
            if root == regular or regular in root.parents or root in regular.parents:
                parser.error("--smoke requires a separate output directory")
    if args.phase == "train" and (args.partial or args.final_media):
        parser.error("--partial and --final-media are evaluation options")
    run = root / args.model
    if run.is_symlink():
        parser.error(f"Use a regular directory for the scratch model: {run}")
    if args.worker:
        if args.phase == "train":
            _train(root, args.model, smoke=args.smoke, training_seed=training_seed, budget=budget)
        else:
            _evaluate(run, args.model, partial=args.partial, smoke=args.smoke, final_media=args.final_media,
                      training_seed=training_seed, budget=budget)
        return

    run.mkdir(parents=True, exist_ok=True)
    lock_name = ".scratch-workflow.lock" if args.phase == "train" else ".scratch-evaluation.lock"
    with (run / lock_name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        profile = run / "input_profile.toml"
        if args.phase == "train":
            if not profile.exists():
                _copy(warm / profile.name, profile)
            reference = run / "warm_effective_config.json"
            if not reference.exists():
                _copy(warm / args.model / "effective_config.json", reference)
            _check_reference(run, args.model, profile)
        elif not profile.is_file() and args.partial:
            print(f"{args.model}: no scratch checkpoints available yet", flush=True)
            return
        options = tuple(flag for flag, chosen in (
            ("--smoke", args.smoke), ("--partial", args.partial), ("--final-media", args.final_media),
        ) if chosen)
        if training_seed:
            options += ("--replicate-seed", str(training_seed), "--through-step", str(budget))
        commands = Workflow(run, warm, smoke=False, partial=False)
        commands._command(args.phase, "from_rest_scratch", "--phase", args.phase, "--model", args.model,
                          "--output-root", root, "--warm-root", warm, "--worker", *options, profile=profile)


if __name__ == "__main__":
    main()
