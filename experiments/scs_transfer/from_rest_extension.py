"""Continue the two round 8 five-point PPO models from rest to 1.2 million transitions."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory

from project_paths import OUTPUT_DIR

from .round8_settings import CHECKPOINTS, MAP_SEEDS, POINTS_VARIANT, ROLLOUT_SIZE
from .run_round8 import DEFAULT_OUTPUT as DEFAULT_ROUND8
from .run_round8 import Workflow


DIAGNOSTIC_DIR = OUTPUT_DIR / "r8_from_rest_diagnostics"
DEFAULT_OUTPUT = DIAGNOSTIC_DIR / "extension"
WARM_REPLICATIONS = DIAGNOSTIC_DIR / "warm_replications"
REPLICATION_SEEDS = (1, 2)
REPLICATION_MODEL = "X-L"
TRIALS = {"X-R": "D", "X-L": "A"}
BASELINE_SPAWN_SPEED_KMH = 30
SPAWN_SPEED_KMH = 0
BASELINE_RL_SEED = 0
BASELINE_STEPS = CHECKPOINTS[-1]
BASELINE_STEM = f"{BASELINE_STEPS:08d}"
REQUESTED_TIMESTEPS = 1_200_000
EXTENSION_STEPS = tuple(range(
    BASELINE_STEPS + ROLLOUT_SIZE, REQUESTED_TIMESTEPS + ROLLOUT_SIZE, ROLLOUT_SIZE,
))
REPLICATION_STEPS = EXTENSION_STEPS[:15]


def replication_root(seed: int) -> Path:
    if seed not in REPLICATION_SEEDS:
        raise ValueError(f"Unsupported continuation seed: {seed}")
    return WARM_REPLICATIONS / f"seed_{seed}"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment_from_rest(environment: dict) -> dict:
    """Return the baseline environment settings with only the spawn speed changed."""
    expected = deepcopy(environment)
    expected["spawn_speed_kmh"] = SPAWN_SPEED_KMH
    expected["host"]["vehicle_config"]["spawn_velocity"] = [0.0, 0.0]
    expected["host"]["agent_configs"]["default_agent"]["spawn_velocity"] = [0.0, 0.0]
    return expected


def _copy(source: Path, target: Path) -> None:
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            with source.open("rb") as original:
                shutil.copyfileobj(original, stream)
            stream.close()
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)


def _validate_baseline(baseline: Path, model: str, profile: Path) -> str:
    summary = _json(baseline / "training_summary.json")
    config = _json(baseline / "effective_config.json")
    points = config["environment"]["route_points"]
    if (
        summary["id"] != model
        or summary["status"] != "success"
        or summary["smoke"]
        or summary["trial"] != TRIALS[model]
        or summary["map_seeds"] != [MAP_SEEDS[model]]
        or summary["speed_kmh"] != BASELINE_SPAWN_SPEED_KMH
        or config["environment"]["spawn_speed_kmh"] != BASELINE_SPAWN_SPEED_KMH
        or summary["actual_stage_timesteps"] != BASELINE_STEPS
        or summary["checkpoints"] != list(CHECKPOINTS)
        or config["trial"] != TRIALS[model]
        or not points
        or len(points["distances_m"]) != 5
        or config["ppo"]["net_arch"] != {"pi": [256, 256], "vf": [256, 256]}
        or config["ppo"]["rl_seed"] != BASELINE_RL_SEED
        or config["environment"]["source"]["sha256"] != _sha256(profile)
    ):
        raise ValueError(f"Expected the completed round 8 five-point model for {model}: {baseline}")
    last = _json(baseline / "checkpoints" / f"{BASELINE_STEM}.json")
    model_sha = summary["model_sha256"]
    if last["model_sha256"] != model_sha or _sha256(baseline / "final.zip") != model_sha:
        raise ValueError(f"Round 8 final model and checkpoint hashes differ: {baseline}")
    return model_sha


def _require_extension_settings(run_dir: Path, continuation_seed: int | None) -> None:
    config_path = run_dir / "effective_config.json"
    summary_path = run_dir / "training_summary.json"
    config = _json(config_path) if config_path.is_file() else None
    summary = _json(summary_path) if summary_path.is_file() else None
    if (
        (config is not None and config["environment"]["spawn_speed_kmh"] != SPAWN_SPEED_KMH)
        or (summary is not None and summary["speed_kmh"] != SPAWN_SPEED_KMH)
    ):
        raise ValueError(f"Use a separate output directory for the restart from rest: {run_dir}")
    for record in (config, summary):
        if record is None:
            continue
        persisted_seed = record.get("continuation", record).get("continuation_seed")
        if persisted_seed != continuation_seed or (
            continuation_seed is not None and record["requested_total_timesteps"] != REPLICATION_STEPS[-1]
        ):
            raise ValueError(f"Existing continuation seed or rollout limit differs: {run_dir}")


def _prepare(source: Path, root: Path, model: str, profile: Path) -> None:
    run_dir = root / model
    frozen = run_dir / "baseline"
    checkpoints = run_dir / "checkpoints"
    if any(path.is_symlink() for path in (run_dir, frozen, checkpoints)):
        raise ValueError(f"Use regular directories for the extension: {run_dir}")
    run_dir.mkdir(exist_ok=True)
    if not frozen.exists():
        original = source / model
        digest = _validate_baseline(original, model, profile)
        if _sha256(original / "checkpoints" / f"{BASELINE_STEM}.zip") != digest:
            raise ValueError(f"Round 8 final checkpoint ZIP is invalid: {original}")
        with TemporaryDirectory(dir=run_dir) as temp:
            staging = Path(temp) / "baseline"
            (staging / "checkpoints").mkdir(parents=True)
            for name in ("effective_config.json", "training_summary.json", "final.zip"):
                shutil.copyfile(original / name, staging / name)
            for step in CHECKPOINTS:
                name = f"{step:08d}.json"
                shutil.copyfile(original / "checkpoints" / name, staging / "checkpoints" / name)
            _validate_baseline(staging, model, profile)
            staging.rename(frozen)
    digest = _validate_baseline(frozen, model, profile)
    checkpoints.mkdir(exist_ok=True)
    archive = checkpoints / f"{BASELINE_STEM}.zip"
    if not archive.exists():
        _copy(frozen / "final.zip", archive)
    ledger = checkpoints / f"{BASELINE_STEM}.json"
    source_ledger = frozen / "checkpoints" / ledger.name
    if not ledger.exists():
        _copy(source_ledger, ledger)
    if _sha256(archive) != digest or ledger.read_bytes() != source_ledger.read_bytes():
        raise ValueError(f"Extension baseline differs from the frozen round 8 checkpoint: {checkpoints}")


def _train(root: Path, model_id: str, *, smoke: bool, continuation_seed: int | None = None) -> None:
    import torch

    from .train import ROUND8_CONDITIONS, Round6PPO, TrainingRun

    class ExtensionRun(TrainingRun):
        _inherited_rollouts = len(CHECKPOINTS)

        def __init__(self):
            requested = EXTENSION_STEPS[0] if smoke else REQUESTED_TIMESTEPS
            if continuation_seed is not None:
                requested = REPLICATION_STEPS[-1]
            condition = replace(ROUND8_CONDITIONS[model_id], speed_kmh=SPAWN_SPEED_KMH,
                                requested_total_timesteps=requested)
            self.baseline = root / model_id / "baseline"
            saved = _json(self.baseline / "effective_config.json")["environment"]
            super().__init__(condition, root, True, False, TRIALS[model_id], POINTS_VARIANT.hidden_width,
                             vehicle_max_speed_kmh=saved["host"]["vehicle_config"]["max_speed_km_h"])
            self.replication = {}
            if continuation_seed is not None:
                self.seed = continuation_seed
                self.replication = {
                    "baseline_rl_seed": BASELINE_RL_SEED, "continuation_seed": continuation_seed,
                    "initial_collection_seed": (continuation_seed + BASELINE_STEPS) % 2**32,
                }
            self.smoke = smoke
            self.source_model_sha256 = _validate_baseline(self.baseline, model_id, root / "input_profile.toml")
            # The right-turn schedule reached its floor during round 8. Keep that
            # rate when SB3 changes its progress denominator for the longer run.
            self.learning_rate_schedule = "constant"
            self.ppo_kwargs["learning_rate"] = self.final_learning_rate

        def _read_history(self) -> None:
            for step in CHECKPOINTS[:-1]:
                path = self.baseline / "checkpoints" / f"{step:08d}.json"
                entry = _json(path)
                if entry["update"]["stage_timesteps"] != step:
                    raise ValueError(f"Unexpected round 8 transition interval: {path}")
                self.history.append(entry)
            super()._read_history()
            if len(self.history) < len(CHECKPOINTS) or len(self.history) > self.expected_rollouts:
                raise ValueError(f"Unexpected checkpoint range: {self.checkpoints}")

        def _create_model(self, env, source):
            step = self.history[-1]["update"]["stage_timesteps"]
            checkpoint = self.checkpoints / f"{step:08d}.zip"
            model = Round6PPO.load(
                checkpoint, env=env, device=str(self.training["device"]),
                custom_objects={"learning_rate": self.final_learning_rate},
            )
            optimizer = model.policy.optimizer
            if (
                model.num_timesteps != step
                or not optimizer.state
                or any(group["lr"] != self.final_learning_rate for group in optimizer.param_groups)
                or model._n_updates != self.history[-1]["update"]["optimizer_epochs"]
            ):
                raise ValueError(f"Checkpoint transition count or Adam state differs from the history: {checkpoint}")
            return model

        def _effective(self, model, environment, source):
            config = super()._effective(model, environment, source)
            original = _json(self.baseline / "effective_config.json")
            expected = environment_from_rest(original["environment"])
            expected.setdefault("speed_reward_reference_kmh", self.vehicle_max_speed_kmh)
            expected["source"]["path"] = environment["source"]["path"]
            changed_ppo = ("learning_rate", "learning_rate_schedule", "planned_rollouts")
            if continuation_seed is not None:
                changed_ppo += ("rl_seed",)
            matching_ppo = {**original["ppo"], **{key: config["ppo"][key] for key in changed_ppo}}
            if (
                config["environment"] != expected
                or config["evaluation"] != original["evaluation"]
                or config["ppo"] != matching_ppo
            ):
                raise ValueError(f"Unexpected runtime environment or PPO changes from round 8: {self.baseline}")
            config["transfer"].update(
                source=f"{model_id}/checkpoints/{BASELINE_STEM}.zip",
                actor_and_critic="restored from round 8 checkpoint",
                optimizer="Adam parameters and moments restored from round 8 checkpoint",
                x_counter=f"stage continues from {BASELINE_STEPS}",
            )
            config["continuation"] = {
                "round8_variant": POINTS_VARIANT.name,
                "baseline_timesteps": BASELINE_STEPS,
                "baseline_spawn_speed_kmh": BASELINE_SPAWN_SPEED_KMH,
                "baseline_model_sha256": self.source_model_sha256,
                "baseline_learning_rate_schedule": original["ppo"]["learning_rate_schedule"],
                "baseline_final_learning_rate": original["ppo"]["learning_rate_final"],
                "additional_rollouts": self.expected_rollouts - len(CHECKPOINTS),
                "additional_actual_timesteps": self.expected_steps - BASELINE_STEPS,
                "extension_spawn_speed_kmh": SPAWN_SPEED_KMH,
                "rollout_state": "fresh episode reset per environment",
                "rng": "standard checkpoint resume reseeding with rl_seed plus prior transitions",
                **self.replication,
            }
            return config

        def _write_summary(self, status: str, **extra) -> None:
            super()._write_summary(status, baseline_timesteps=BASELINE_STEPS,
                                   baseline_spawn_speed_kmh=BASELINE_SPAWN_SPEED_KMH, **self.replication, **extra)

    torch.set_num_threads(1)
    ExtensionRun().run()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--round8-root", type=Path, default=DEFAULT_ROUND8)
    parser.add_argument("--model", action="append", choices=TRIALS, help="Train the selected directions (default: both)")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    parser.add_argument("--prepare-only", action="store_true", help="Freeze and verify the original checkpoints")
    parser.add_argument("--smoke", action="store_true", help="Train one extra rollout in a separate output directory")
    parser.add_argument("--continuation-seed", type=int, choices=REPLICATION_SEEDS,
                        help="Repeat the left-turn continuation with 15 added rollouts and a new RNG seed")
    parser.add_argument("--worker", choices=TRIALS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    seed = args.continuation_seed
    expected_root = (replication_root(seed) / "extension").resolve() if seed is not None else DEFAULT_OUTPUT.resolve()
    root = args.output_root.resolve() if args.output_root is not None else expected_root
    if seed is not None:
        if args.smoke or root != expected_root or any(model != REPLICATION_MODEL for model in args.model or ()):
            parser.error(f"--continuation-seed requires {REPLICATION_MODEL}, 15 full rollouts and output {expected_root}")
        if args.worker is not None and args.worker != REPLICATION_MODEL:
            parser.error(f"--continuation-seed requires the {REPLICATION_MODEL} worker")
    elif root.is_relative_to(WARM_REPLICATIONS.resolve()) or WARM_REPLICATIONS.resolve().is_relative_to(root):
        parser.error("Use --continuation-seed for the warm replication output directories")
    round8 = args.round8_root.resolve()
    if root == round8 or root in round8.parents or round8 in root.parents:
        parser.error("Use separate round 8 and extension output directories")
    if args.smoke and (root == DEFAULT_OUTPUT or DEFAULT_OUTPUT in root.parents or root in DEFAULT_OUTPUT.parents):
        parser.error("--smoke requires an output directory separate from the regular results")
    if args.worker:
        _require_extension_settings(root / args.worker, seed)
        _train(root, args.worker, smoke=args.smoke, continuation_seed=seed)
        return
    models = (REPLICATION_MODEL,) if seed is not None else tuple(dict.fromkeys(args.model or TRIALS))
    source = round8 / POINTS_VARIANT.name
    for model in models:
        _require_extension_settings(root / model, seed)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        profile = root / "input_profile.toml"
        if not profile.exists():
            _copy(source / profile.name, profile)
        for model in models:
            _prepare(source, root, model, profile)
        if args.prepare_only:
            return
        commands = Workflow(root, DEFAULT_ROUND8, smoke=False, partial=False)
        options = ("--smoke",) if args.smoke else ()
        if seed is not None:
            options += ("--continuation-seed", str(seed))

        def train(model: str) -> None:
            commands._command(f"{model}-train", "from_rest_extension",
                              "--output-root", root, "--worker", model, *options, profile=profile)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(train, models))


if __name__ == "__main__":
    main()
