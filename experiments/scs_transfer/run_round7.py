"""Train and evaluate the three sequential round 7 comparisons on SXS A-04."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .run import PROJECT


def run(root: Path, baseline: Path) -> None:
    root, baseline = root.resolve(), baseline.resolve()
    if root == baseline or root in baseline.parents or baseline in root.parents:
        raise ValueError("Use separate round 6 and round 7 output directories")
    plain = (baseline / "trial_D/input_profile.toml").read_bytes()
    digest = hashlib.sha256(plain).hexdigest()
    for trial in ("D", "A"):
        directory = baseline / f"trial_{trial}"
        config = json.loads((directory / "A-04/effective_config.json").read_text())
        if ((directory / "input_profile.toml").read_bytes() != plain
                or config["environment"]["source"]["sha256"] != digest or config["trial"] != trial):
            raise ValueError(f"A-04 has a different reference profile or trial in {directory}")
    if plain.count(b"[lookahead]\n") != 1:
        raise ValueError("Expected the round 6 lookahead profile")
    points = plain.replace(b"[lookahead]\n", b"[lookahead]\nroute_points_enabled = true\n")
    logs = root / "commands"
    logs.mkdir(parents=True, exist_ok=True)

    def command(label, module, *arguments, profile=None):
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(root / ".mplconfig"),
               "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy",
               "PYGAME_HIDE_SUPPORT_PROMPT": "1", "PYTHONUNBUFFERED": "1"}
        if profile is not None:
            env["SCS_TRANSFER_PROFILE"] = str(profile)
        args = [sys.executable, "-B", "-m", f"experiments.scs_transfer.{module}", *map(str, arguments)]
        path = logs / f"{label}.log"
        stamp = datetime.now(timezone.utc).isoformat()
        print(stamp, label, path, flush=True)
        with path.open("a", encoding="utf-8") as stream:
            print(stamp, shlex.join(args), file=stream, flush=True)
            subprocess.run(args, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    def stage(name, trial, content):
        directory = root / name
        directory.mkdir(exist_ok=True)
        profile = directory / "input_profile.toml"
        if profile.exists():
            if profile.read_bytes() != content:
                raise ValueError(f"Existing input profile differs: {profile}")
        else:
            profile.write_bytes(content)
        command(f"{name}-train", "train", "--trial", trial, "--id", "A-04", "--hidden-width", "256",
                "--output-root", directory, "--resume", profile=profile)
        command(f"{name}-evaluate", "evaluate", "--model", "A-04", "--diagnostics",
                "--output-dir", directory, profile=profile)
        command(f"{name}-replay", "replay_check", "--model", "A-04", "--require-complete",
                "--output-dir", directory, profile=profile)

    with (root / ".workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage("01_D_256", "D", plain)
        stage("02_A_256", "A", plain)
        report_args = ("--output-root", root, "--baseline-root", baseline)
        command("selection", "round7_report", "--select", *report_args)
        trial = json.loads((root / "selection.json").read_text())["selected_trial"]
        if trial not in ("A", "D"):
            raise ValueError(f"Invalid selected trial: {trial}")
        stage("03_selected_256_points", trial, points)
        command("report", "round7_report", *report_args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=PROJECT / "outputs/ppo_round7")
    parser.add_argument("--baseline-root", type=Path, default=PROJECT / "outputs/ppo_round6")
    args = parser.parse_args()
    run(args.output_root, args.baseline_root)


if __name__ == "__main__":
    main()
