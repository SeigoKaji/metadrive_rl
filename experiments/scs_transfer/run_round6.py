"""Run the four matched hyperparameter trials on the continuous SXS PPO A series."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .run import PROJECT
from .run_sac import DEFAULT_BASELINE, MODELS, environment_profile


DEFAULT_ROOT = PROJECT / "outputs/ppo_round6"


def run(root: Path, baseline: Path) -> None:
    root, baseline = root.resolve(), baseline.resolve()
    if root == baseline or root in baseline.parents or baseline in root.parents:
        raise ValueError("Use separate output and baseline directories")
    profile_bytes = environment_profile(baseline)
    logs = root / "commands"
    logs.mkdir(parents=True, exist_ok=True)

    def command(label: str, module: str, profile: Path, *options: str) -> None:
        args = [sys.executable, "-B", "-m", f"experiments.scs_transfer.{module}", *options]
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "MPLBACKEND": "Agg", "SDL_VIDEODRIVER": "dummy",
               "SDL_AUDIODRIVER": "dummy", "PYGAME_HIDE_SUPPORT_PROMPT": "1",
               "PYTHONUNBUFFERED": "1", "SCS_TRANSFER_PROFILE": str(profile)}
        stamp = datetime.now(timezone.utc).isoformat()
        path = logs / f"{label}.log"
        print(f"{stamp}  {label}  {path}", flush=True)
        with path.open("a", encoding="utf-8") as stream:
            print(stamp, shlex.join(args), file=stream, flush=True)
            subprocess.run(args, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    def evaluate(trial: str, model: str, directory: Path, profile: Path) -> None:
        last = model == MODELS[-1]
        scope = ["--a-only"] if last else ["--model", model]
        command(f"{trial}-evaluate-{model}", "evaluate", profile, "--output-dir", str(directory),
                *scope, "--diagnostics")
        if last:
            command(f"{trial}-replay", "replay_check", profile, "--output-dir", str(directory),
                    "--a-only", "--require-complete")

    with (root / ".workflow.lock").open("a") as lock, ThreadPoolExecutor(max_workers=1) as evaluator:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for trial in "ABCD":
            directory = root / f"trial_{trial}"
            directory.mkdir(exist_ok=True)
            profile = directory / "input_profile.toml"
            if profile.exists() and profile.read_bytes() != profile_bytes:
                raise ValueError(f"Saved input profile differs from the baseline: {profile}")
            if not profile.exists():
                temp = profile.with_suffix(".toml.tmp")
                temp.write_bytes(profile_bytes)
                temp.replace(profile)
            command(f"{trial}-geometry", "geometry", profile, "--output-root", str(directory), "--map", "SXS")
            for model in MODELS:
                for completed in [future for future in pending if future.done()]:
                    completed.result()
                    pending.remove(completed)
                command(f"{trial}-train-{model}", "train", profile, "--trial", trial, "--id", model,
                        "--output-root", str(directory), "--resume")
                pending.append(evaluator.submit(evaluate, trial, model, directory, profile))
        for future in pending:
            future.result()
        command("report", "round6_report", profile, "--output-root", str(root),
                "--baseline", str(baseline), "--require-complete")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    args = parser.parse_args()
    run(args.output_root, args.baseline)


if __name__ == "__main__":
    main()
