"""Train and evaluate the round 8 right- and left-turn PPO comparisons."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import NamedTemporaryFile

from .round8_settings import BASELINES, MAP_SEEDS, POINTS_VARIANT, VARIANTS, WIDTH_VARIANTS, Variant
from .run import PROJECT


DEFAULT_OUTPUT = PROJECT / "outputs/ppo_round8"
DEFAULT_ROUND7 = PROJECT / "outputs/ppo_round7"


class Workflow:
    def __init__(self, root: Path, round7: Path, *, smoke: bool, partial: bool):
        self.root = root
        self.round7 = round7
        self.smoke = smoke
        self.partial = partial

    def _profile(self, variant: Variant) -> Path:
        plain_d, plain_a = [
            (self.round7 / source.name / "input_profile.toml").read_bytes() for source in WIDTH_VARIANTS
        ]
        if plain_d != plain_a:
            raise ValueError(f"The round 7 width trials used different input profiles: {self.round7}")
        content = plain_d
        if variant == POINTS_VARIANT:
            content = (self.round7 / POINTS_VARIANT.name / "input_profile.toml").read_bytes()
            header = b"[lookahead]\n"
            with_points = plain_d.replace(header, header + b"route_points_enabled = true\n")
            if plain_d.count(header) != 1 or content != with_points:
                raise ValueError(f"Unexpected round 7 five-point input profile: {self.round7}")

        profile = self.root / variant.name / "input_profile.toml"
        profile.parent.mkdir(parents=True, exist_ok=True)
        if profile.is_file():
            if profile.read_bytes() != content:
                raise ValueError(f"Existing input profile differs: {profile}")
        else:
            with NamedTemporaryFile(dir=profile.parent, delete=False) as stream:
                pending = Path(stream.name)
                try:
                    stream.write(content)
                    stream.close()
                    pending.replace(profile)
                finally:
                    pending.unlink(missing_ok=True)
        return profile

    def _command(self, label: str, module: str, *arguments: object, profile: Path | None = None) -> None:
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(self.root / ".mplconfig"),
               "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy",
               "PYGAME_HIDE_SUPPORT_PROMPT": "1", "PYTHONUNBUFFERED": "1"}
        if profile is not None:
            env["SCS_TRANSFER_PROFILE"] = str(profile)
        args = [sys.executable, "-B", "-m", f"experiments.scs_transfer.{module}", *map(str, arguments)]
        path = self.root / "commands" / f"{label}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).isoformat()
        print(f"{stamp} {label} {path}", flush=True)
        with path.open("a", encoding="utf-8") as stream:
            print(f"\n{stamp} {shlex.join(args)}", file=stream, flush=True)
            completed = subprocess.run(args, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError(f"{label} exited with status {completed.returncode}. See {path}")

    def train(self, variant: Variant, model: str) -> None:
        trial = variant.trial
        if trial is None:
            selection_path = self.root / "selection.json"
            if not selection_path.is_file():
                raise ValueError(f"Run --phase select before training {variant.name}: {selection_path}")
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            trial = selection.get("directions", {}).get(model, {}).get("selected_trial")
            if trial not in {"A", "D"}:
                raise ValueError(f"No completed trial selection for {model}: {selection_path}")
        profile = self._profile(variant)
        options = ("--smoke",) if self.smoke else ()
        self._command(f"{variant.name}-{model}-train", "train", "--trial", trial, "--id", model,
                      "--hidden-width", variant.hidden_width, "--output-root", profile.parent,
                      "--resume", *options, profile=profile)

    def evaluate(self, variant: Variant, model: str) -> None:
        profile = self._profile(variant)
        options = ("--partial",) if self.partial else ()
        self._command(f"{variant.name}-{model}-evaluate", "round8_evaluate",
                      "--output-dir", profile.parent, "--model", model, *options, profile=profile)

    def select(self, model: str) -> None:
        self._command(f"{model}-selection", "round8_report", "--output-root", self.root,
                      "--select", "--direction", model)

    def report(self) -> None:
        options = ("--partial",) if self.partial else ()
        self._command("report", "round8_report", "--output-root", self.root, *options)

    def run_all(self, models: list[str]) -> None:
        for variant in WIDTH_VARIANTS:
            for model in models:
                self.train(variant, model)
                self.evaluate(variant, model)
        for model in models:
            self.select(model)
            self.train(POINTS_VARIANT, model)
            self.evaluate(POINTS_VARIANT, model)
        for variant in BASELINES:
            for model in models:
                self.train(variant, model)
                self.evaluate(variant, model)
        self.report()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--round7-root", type=Path, default=DEFAULT_ROUND7,
                        help="Round 7 result directory containing the saved input profiles")
    parser.add_argument("--phase", choices=("all", "train", "evaluate", "select", "report"), default="all")
    parser.add_argument("--variant", choices=[variant.name for variant in VARIANTS], action="append",
                        help="Variants to train or evaluate (default: train four plain variants, evaluate all five)")
    parser.add_argument("--model", choices=MAP_SEEDS, action="append", help="X-R and/or X-L (default: both)")
    parser.add_argument("--partial", action="store_true", help="Evaluate or report available checkpoints")
    parser.add_argument("--smoke", action="store_true", help="Train two 8-step rollouts at a separate output root")
    args = parser.parse_args()
    root, round7 = args.output_root.resolve(), args.round7_root.resolve()
    if root == round7 or root in round7.parents or round7 in root.parents:
        parser.error("Use separate round 7 and round 8 output directories")
    if args.variant and args.phase not in {"train", "evaluate"}:
        parser.error("--variant requires --phase train or evaluate")
    if args.model and args.phase in {"all", "report"}:
        parser.error("--model requires --phase train, evaluate or select")
    if args.partial and args.phase not in {"evaluate", "report"}:
        parser.error("--partial requires --phase evaluate or report")
    if args.smoke and (args.phase != "train" or root == DEFAULT_OUTPUT.resolve() or not args.variant):
        parser.error("--smoke requires --phase train, a --variant, and a separate --output-root")

    root.mkdir(parents=True, exist_ok=True)
    workflow = Workflow(root, round7, smoke=args.smoke, partial=args.partial)
    models = list(dict.fromkeys(args.model or MAP_SEEDS))
    if args.variant:
        variants = [variant for variant in VARIANTS if variant.name in args.variant]
    else:
        variants = (*WIDTH_VARIANTS, *BASELINES) if args.phase == "train" else VARIANTS
    # Live checkpoint evaluation and reporting can proceed while a training process is active.
    lock_name = ".workflow.lock" if args.phase in {"all", "train"} else ".analysis-workflow.lock"
    with (root / lock_name).open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "all":
            workflow.run_all(models)
        elif args.phase == "report":
            workflow.report()
        elif args.phase == "select":
            for model in models:
                workflow.select(model)
        else:
            operation = workflow.train if args.phase == "train" else workflow.evaluate
            for variant in variants:
                for model in models:
                    operation(variant, model)


if __name__ == "__main__":
    main()
