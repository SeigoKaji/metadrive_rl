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


PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT / "outputs/scs_transfer"


def freeze_profile(root: Path) -> Path:
    """Resume only with the original TOML and give all subprocesses the same bytes."""
    from .environment import BASE_PROFILE

    contents = BASE_PROFILE.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    frozen = root / "input_profile.toml"
    if frozen.exists() and frozen.read_bytes() != contents:
        raise ValueError(f"Source TOML differs from {frozen}. Select the saved TOML or a new --output-root.")
    for path in root.glob("*/effective_config.json"):
        saved = json.loads(path.read_text(encoding="utf-8"))["environment"]["source"]["sha256"]
        if saved != digest:
            raise ValueError(f"Source TOML differs from {path}. Use a new --output-root for this experiment.")
    if not frozen.exists():
        pending = frozen.with_suffix(".toml.tmp")
        pending.write_bytes(contents)
        pending.replace(frozen)
    return frozen


def run_experiment(root: Path, jobs: int) -> None:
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
    parser.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3),
                        help="Independent SXS conditions trained concurrently after P evaluation")
    args = parser.parse_args()
    run_experiment(args.output_root.resolve(), args.jobs)


if __name__ == "__main__":
    main()
