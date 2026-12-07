"""Compare prediction horizons and penalty weights on CPU or CUDA."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import tomllib

from project_paths import OUTPUT_DIR, PROJECT_ROOT

from .round8_settings import MAP_SEEDS, REQUESTED_TIMESTEPS
from .run_round9 import OBSERVATION_DIM, _command, _freeze_profile
from .run_round10 import ROUND10_ARCHIVE, ROUND10_PROFILE_ARCHIVE, _overlaps_archive
from .run_round10_lookahead import TRIALS, VARIANT_DIMENSIONS, _check_cuda, _train_configured_case


STANDARD_OUTPUT = OUTPUT_DIR / "ppo_round10_gpu_no_arrival"
LOOKAHEAD_OUTPUT = OUTPUT_DIR / "ppo_round11"
CPU_STANDARD_OUTPUT = OUTPUT_DIR / "ppo_round10_cpu_metadrive"
CPU_LOOKAHEAD_OUTPUT = OUTPUT_DIR / "ppo_round11_cpu_metadrive"
ROUND11_ARCHIVE = PROJECT_ROOT / "docs/round11_artifacts"


@dataclass(frozen=True)
class ComparisonCondition:
    variant: str
    prediction_weight: float
    experiment_round: int

    @property
    def observation_dim(self) -> int:
        if self.variant == "standard_1s":
            return OBSERVATION_DIM
        return VARIANT_DIMENSIONS[self.variant]


CONDITIONS = {
    "standard_1s": ComparisonCondition("standard_1s", 0.6, 10),
    "single_5s_w060": ComparisonCondition("single_5s", 0.6, 11),
    "multi_1to5s_w060": ComparisonCondition("multi_1to5s", 0.6, 11),
    "single_5s_w002": ComparisonCondition("single_5s", 0.02, 11),
    "multi_1to5s_w005": ComparisonCondition("multi_1to5s", 0.05, 11),
}


def _profile(condition: ComparisonCondition, device: str = "cuda") -> bytes:
    if condition.variant == "standard_1s":
        source_path = ROUND10_PROFILE_ARCHIVE
        original_device = "cpu"
    else:
        source_path = ROUND10_ARCHIVE / "ppo_round10_time_lookahead" / condition.variant / "input_profile.toml"
        original_device = "cuda"
    source = source_path.read_bytes()
    expected = tomllib.loads(source.decode("utf-8"))
    lookahead = expected["lookahead"]
    if (
        expected["training"]["device"] != original_device or expected["evaluation"]["device"] != "cpu"
        or lookahead["prediction_reward_enabled"] is not True or lookahead["prediction_reward_weight"] != 0.6
    ):
        raise ValueError(f"{source_path}: archived input profile has unexpected devices or prediction weight")

    # The first device entry is in [training]; the equality check guards against touching [evaluation].
    content = source.replace(f'\ndevice = "{original_device}"\n'.encode(), f'\ndevice = "{device}"\n'.encode(), 1)
    expected["training"]["device"] = device
    weight = condition.prediction_weight
    content = content.replace(b"\nprediction_reward_weight = 0.6\n", f"\nprediction_reward_weight = {weight}\n".encode())
    lookahead["prediction_reward_weight"] = weight
    if tomllib.loads(content.decode("utf-8")) != expected:
        raise ValueError(f"{source_path}: comparison profile contains unintended changes")
    return content


def _run_case(
    trial_root: Path, phase: str, comparison_condition: str, trial: str, direction: str, *,
    smoke: bool, resume: bool, device: str,
) -> None:
    options = ("--model", direction, "--trial", trial, "--comparison-condition", comparison_condition)
    if phase == "train":
        module = "run_round11"
        options += ("--train-case",)
        if smoke:
            options += ("--smoke",)
        if resume:
            options += ("--resume",)
    else:
        module = "round10_matrix_evaluate"
        options += ("--budget", str(REQUESTED_TIMESTEPS))
    if device == "cpu":
        options += ("--device" if phase == "train" else "--training-device", device)
    _command(trial_root, trial_root / "input_profile.toml", f"{direction}-{phase}", module, *options)


def _overlaps(root: Path, protected: tuple[Path, ...]) -> bool:
    return any(root.is_relative_to(path.resolve()) or path.resolve().is_relative_to(root) for path in protected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard-root", type=Path)
    parser.add_argument("--lookahead-root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda",
                        help="CPU uses MetaDrive arrival rewards. CUDA reproduces the zero-arrival comparison.")
    parser.add_argument("--group", choices=("all", "standard", "lookahead"), default="all")
    parser.add_argument("--phase", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=2,
                        help="Number of models to run concurrently (each trains in 32 environments)")
    parser.add_argument("--comparison-condition", choices=CONDITIONS)
    parser.add_argument("--trial", choices=TRIALS)
    parser.add_argument("--model", choices=MAP_SEEDS)
    parser.add_argument("--resume", action="store_true", help="Resume or verify a completed run in this collection")
    parser.add_argument("--smoke", action="store_true", help="Two short rollouts at separate output directories")
    parser.add_argument("--train-case", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output-root", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.device == "cpu":
        default_roots = (CPU_STANDARD_OUTPUT, CPU_LOOKAHEAD_OUTPUT)
        protected_roots = (ROUND11_ARCHIVE, STANDARD_OUTPUT, LOOKAHEAD_OUTPUT)
    else:
        default_roots = (STANDARD_OUTPUT, LOOKAHEAD_OUTPUT)
        protected_roots = (ROUND11_ARCHIVE, CPU_STANDARD_OUTPUT, CPU_LOOKAHEAD_OUTPUT)
    if args.train_case:
        if not (args.output_root and args.comparison_condition and args.trial and args.model):
            parser.error("The training worker requires its condition, trial, direction and output directory.")
        trial_root = args.output_root.resolve()
        if (trial_root.parts[-2:] != (args.comparison_condition, args.trial)
                or _overlaps_archive(trial_root) or _overlaps(trial_root, protected_roots)):
            parser.error("Select the exact trial directory outside the archive.")
        condition = CONDITIONS[args.comparison_condition]
        if (trial_root / "input_profile.toml").read_bytes() != _profile(condition, args.device):
            raise ValueError(f"{trial_root}: unexpected input profile")
        _train_configured_case(trial_root, args.model, args.trial, condition.observation_dim,
                              smoke=args.smoke, resume=args.resume, prediction_weight=condition.prediction_weight,
                              device=args.device, arrival_reward_mode="metadrive" if args.device == "cpu" else None)
        return
    if args.output_root:
        parser.error("Use --standard-root or --lookahead-root to select a different collection directory.")
    if args.smoke and args.phase == "evaluate":
        parser.error("Short smoke runs only train. Full evaluations use all 19 checkpoints.")

    selected = [name for name in CONDITIONS if args.comparison_condition is None or args.comparison_condition == name]
    if args.group == "standard":
        selected = [name for name in selected if CONDITIONS[name].experiment_round == 10]
    elif args.group == "lookahead":
        selected = [name for name in selected if CONDITIONS[name].experiment_round == 11]
    if not selected:
        parser.error("The selected comparison condition is not part of this group.")

    trials = (args.trial,) if args.trial else TRIALS
    directions = (args.model,) if args.model else MAP_SEEDS
    roots = {10: (args.standard_root or default_roots[0]).resolve(),
             11: (args.lookahead_root or default_roots[1]).resolve()}
    selected_roots = {roots[CONDITIONS[name].experiment_round] for name in selected}
    if any(_overlaps_archive(root) or _overlaps(root, protected_roots) for root in selected_roots):
        parser.error("Use collection directories separate from archived and other-device results.")
    if args.smoke and any(_overlaps(root, default_roots) for root in selected_roots):
        parser.error("Use separate --standard-root or --lookahead-root directories for a smoke run.")

    phases = ("train",) if args.smoke else (("train", "evaluate") if args.phase == "all" else (args.phase,))
    if args.device == "cuda" and "train" in phases:
        _check_cuda()
    cases = []
    for name in selected:
        condition = CONDITIONS[name]
        profile = _profile(condition, args.device)
        for trial in trials:
            trial_root = roots[condition.experiment_round] / name / trial
            _freeze_profile(trial_root, profile)
            cases.extend((trial_root, name, trial, direction) for direction in directions)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for phase in phases:
            futures = [pool.submit(_run_case, root, phase, name, trial, direction, smoke=args.smoke, resume=args.resume,
                                   device=args.device)
                       for root, name, trial, direction in cases]
            try:
                for future in as_completed(futures):
                    future.result()
            finally:
                # A failed worker should leave pending models for a lower-concurrency retry.
                for future in futures:
                    future.cancel()


if __name__ == "__main__":
    main()
