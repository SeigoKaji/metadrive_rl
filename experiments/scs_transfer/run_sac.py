"""Train four fresh SXS SAC agents and compare them with the continuous PPO A series."""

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

from .run import PROJECT

MODELS = ("A-01", "A-02", "A-03", "A-04")
DEFAULT_ROOT = PROJECT / "outputs/sac_sxs_a_w0p6"
DEFAULT_BASELINE = PROJECT / "outputs/scs_transfer_w0p6_continuous"


def environment_profile(baseline: Path) -> bytes:
    content = (baseline / "input_profile.toml").read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    for model in MODELS:
        config = json.loads((baseline / model / "effective_config.json").read_text())
        environment = config["environment"]
        if (environment["source"]["sha256"] != digest or environment["action_space"]["type"] != "Box"
                or environment["lookahead"]["prediction_reward_weight"] != 0.6
                or config["transfer"]["source"] is not None or config["condition"]["map_name"] != "SXS"):
            raise ValueError(f"{model}: expected the saved continuous PPO A-series reference at weight 0.6")
    return content


def run(root: Path, baseline: Path, jobs: int) -> None:
    root, baseline = root.resolve(), baseline.resolve()
    if root == baseline or root in baseline.parents or baseline in root.parents:
        raise ValueError("Use separate output and baseline directories")
    content = environment_profile(baseline)
    root.mkdir(parents=True, exist_ok=True)
    logs = root / "commands"
    logs.mkdir(exist_ok=True)
    profile = root / "input_profile.toml"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "MPLBACKEND": "Agg", "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy",
           "PYGAME_HIDE_SUPPORT_PROMPT": "1", "PYTHONUNBUFFERED": "1", "SCS_TRANSFER_PROFILE": str(profile)}

    def command(label: str, module: str, *options: str) -> None:
        args = [sys.executable, "-B", "-m", f"experiments.scs_transfer.{module}", *options]
        stamp = datetime.now(timezone.utc).isoformat()
        print(stamp, label, flush=True)
        with (logs / f"{label}.log").open("a", encoding="utf-8") as stream:
            print(stamp, shlex.join(args), file=stream, flush=True)
            subprocess.run(args, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    def train(model: str) -> None:
        command(f"train-{model}", "train_sac", "--id", model, "--output-root", str(root), "--resume")

    with (root / ".workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if profile.exists() and profile.read_bytes() != content:
            raise ValueError(f"Existing environmental profile differs: {profile}")
        if not profile.exists():
            tmp = profile.with_suffix(".toml.tmp")
            tmp.write_bytes(content)
            tmp.replace(profile)
        command("geometry", "geometry", "--output-root", str(root), "--map", "SXS")
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            pending = {pool.submit(train, model): model for model in MODELS}
            for completed in as_completed(pending):
                completed.result()
                model = pending[completed]
                command(f"evaluate-{model}", "evaluate", "--output-dir", str(root), "--model", model, "--diagnostics")
        command("replay", "replay_check", "--output-dir", str(root), "--model", *MODELS, "--require-complete")
        command("report", "sac_report", "--output-root", str(root), "--baseline", str(baseline), "--require-complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    run(args.output_root, args.baseline, args.jobs)
