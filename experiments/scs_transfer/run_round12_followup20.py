"""Run the Round 12 photograph recreation and the two paired fixed-five-point comparisons."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from project_paths import OUTPUT_DIR, PROJECT_ROOT


def _jobs(smoke: bool):
    directions = ("X-R",) if smoke else ("X-R", "X-L")
    seeds = (0,) if smoke else (0, 1, 2)
    return (
        [("photo15", 0, direction) for direction in directions]
        + [(arm, seed, direction) for seed in seeds for direction in directions
           for arm in ("base5", "heading5", "asymmetric5")]
    )


def _run(root: Path, job: tuple[str, int, str], args) -> None:
    arm, seed, direction = job
    run = root / arm / f"seed_{seed}" / direction
    logs = run / "commands"
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(run / ".mplconfig"), "SDL_VIDEODRIVER": "dummy",
           "SDL_AUDIODRIVER": "dummy", "PYGAME_HIDE_SUPPORT_PROMPT": "1", "PYTHONUNBUFFERED": "1"}
    stages = ("train", "evaluate") if args.phase == "all" else (args.phase,)
    for stage in stages:
        cmd = [sys.executable, "-B", "-m", f"experiments.scs_transfer.round12_followup_{stage}",
               "--output-root", str(root), "--arm", arm, "--seed", str(seed), "--direction", direction]
        if args.smoke:
            cmd.append("--smoke")
        if args.resume and stage == "train":
            cmd.append("--resume")
        log = logs / f"{stage}.log"
        print(f"{datetime.now():%H:%M:%S} start {stage} {arm} seed={seed} {direction}", flush=True)
        with log.open("a", encoding="utf-8") as stream:
            print(datetime.now().isoformat(), json.dumps(cmd, ensure_ascii=False), file=stream, flush=True)
            status = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if status.returncode:
            raise RuntimeError(f"{stage} exited with {status.returncode}. See {log}")
        print(f"{datetime.now():%H:%M:%S} finished {stage} {arm} seed={seed} {direction}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--phase", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = OUTPUT_DIR / ("round12_followup20_smoke" if args.smoke else "round12_followup20")
    root.mkdir(parents=True, exist_ok=True)
    jobs = _jobs(args.smoke)
    with (root / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(_run, root, job, args) for job in jobs]
            try:
                for idx, future in enumerate(as_completed(futures), 1):
                    future.result()
                    print(f"{idx}/{len(jobs)} finished", flush=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise


if __name__ == "__main__":
    main()
