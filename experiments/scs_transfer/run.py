"""Execute the SCS transfer experiment and recover completed work after interruption."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tomllib


PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT / "outputs/scs_transfer"


def freeze_profile(root: Path) -> Path:
    """Resume only with the original TOML and give all subprocesses the same bytes."""
    from .environment import BASE_PROFILE
    from .train import _read_speed_compatible_config

    contents = BASE_PROFILE.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    frozen = root / "input_profile.toml"
    if frozen.exists() and frozen.read_bytes() != contents:
        raise ValueError(f"Source TOML differs from {frozen}. Select the saved TOML or a new --output-root.")
    for path in root.glob("*/effective_config.json"):
        saved = _read_speed_compatible_config(path)["environment"]["source"]["sha256"]
        if saved != digest:
            raise ValueError(f"Source TOML differs from {path}. Use a new --output-root for this experiment.")
    if not frozen.exists():
        pending = frozen.with_suffix(".toml.tmp")
        pending.write_bytes(contents)
        pending.replace(frozen)
    return frozen


def run_experiment(root: Path, jobs: int, baseline: Path | None = None, *, compare_actions: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    logs = root / "commands"
    logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               MPLBACKEND="Agg", SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
               PYGAME_HIDE_SUPPORT_PROMPT="1", PYTHONUNBUFFERED="1")

    def command(label: str, module: str, *options: str) -> None:
        args = [sys.executable, "-B", "-m", "experiments.scs_transfer." + module, *options]
        started = datetime.now(timezone.utc).isoformat()
        print(f"{started}  {label}  {shlex.join(args)}", flush=True)
        with (logs / (label + ".log")).open("a", encoding="utf-8") as stream:
            stream.write(f"\n{started}  {shlex.join(args)}\n")
            stream.flush()
            process = subprocess.run(args, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if process.returncode:
            raise RuntimeError(f"{label} exited with {process.returncode}. See {logs / (label + '.log')}")

    output = str(root)

    def train(condition: str) -> None:
        command("train-" + condition, "train", "--output-root", output, "--id", condition, "--resume")

    def evaluate(condition: str) -> None:
        command("evaluate-" + condition, "evaluate", "--output-dir", output, "--model", condition,
                "--diagnostics")

    def report(final: bool = False) -> None:
        options = ["--require-complete"] if final else []
        if baseline is not None:
            module = "compare_actions" if compare_actions else "compare_weights"
            label = "action-comparison" if compare_actions else "weight-comparison"
            command(label, module, "--baseline", str(baseline),
                    "--output-root", output, *options)
        command("report", "report", "--output-root", output, *options)

    with (root / ".workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env["SCS_TRANSFER_PROFILE"] = str(freeze_profile(root))
        command("preflight", "preflight", "--output-root", output)
        if json.loads((root / "preflight/preflight.json").read_text())["status"] != "passed":
            raise RuntimeError("Preflight did not pass")
        command("geometry", "geometry", "--output-root", output)
        train("P")
        evaluate("P")
        report()
        conditions = [f"{group}-{index:02d}" for index in range(1, 5) for group in ("A", "C")]
        # Each model has its own training process and four independent simulator workers.
        # Evaluation and aggregate report writes run serially, including on restart.
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            pending = {pool.submit(train, condition): condition for condition in conditions}
            for future in as_completed(pending):
                future.result()
                evaluate(pending[future])
                report()
        command("replay", "replay_check", "--output-dir", output, "--require-complete")
        command("walkthrough", "walkthrough", "--output-root", output, "--require-complete")
        report(final=True)
        command("verify", "verify_results", "--output-root", output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-to", type=Path, help="Completed baseline run for the paired weight comparison")
    comparison.add_argument("--compare-actions-to", type=Path, help="Completed discrete run at the same reward weights")
    parser.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3),
                        help="Independent SXS conditions trained concurrently after P evaluation")
    args = parser.parse_args()
    root = args.output_root.resolve()
    selected_baseline = args.compare_to or args.compare_actions_to
    baseline = selected_baseline.resolve() if selected_baseline else None
    if baseline is not None:
        if baseline == root or baseline in root.parents or root in baseline.parents:
            parser.error("The comparison baseline and --output-root must be separate experiment directories")
        try:
            verification = json.loads((baseline / "report/verification.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error(f"The comparison requires a verified baseline: {error}")
        if not isinstance(verification, dict) or verification.get("status") != "passed":
            parser.error("The comparison baseline did not pass verification")
        if args.compare_actions_to:
            from .environment import BASE_PROFILE

            with (baseline / "input_profile.toml").open("rb") as saved, BASE_PROFILE.open("rb") as current:
                discrete, continuous = tomllib.load(saved), tomllib.load(current)
            if (discrete["environment"]["common"].pop("discrete_action") is not True
                    or continuous["environment"]["common"].pop("discrete_action") is not False
                    or discrete != continuous):
                parser.error("The discrete and continuous input profiles must differ only in discrete_action")
    run_experiment(root, args.jobs, baseline, compare_actions=bool(args.compare_actions_to))


if __name__ == "__main__":
    main()
