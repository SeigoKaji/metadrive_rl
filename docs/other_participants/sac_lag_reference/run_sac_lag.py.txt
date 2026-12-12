"""Train and evaluate the selected SAC-Lag stage on scenes 01, 02 and 07."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys

from project_paths import PROJECT_ROOT

from .train_sac_lag import ARMS, SCENES, STAGES, run_directory, stage_arms, stage_output


SUMMARY_FIELDS = (
    "stage", "arm", "scene_id", "acceptance_passed", "passed", "passed_all_participants", "goal_reached", "success",
    "termination_reason", "outcome", "ever_contact", "crash_vehicle", "crash_object", "crash_human",
    "out_of_road", "arrival_lane_index", "minimum_clearance_m",
    "maximum_route_progress_m", "episode_time_s", "final_lagrange_multiplier", "training_transitions",
    "training_elapsed_seconds",
)


def _train(output: Path, arm: str, scene: str, smoke: bool, stage: int) -> None:
    command = [sys.executable, "-B", "-m", "experiments.scs_transfer.train_sac_lag",
               "--scene", scene, "--arm", arm, "--stage", str(stage), "--output-root", str(output)]
    if smoke:
        command.append("--smoke")
    log = run_directory(output, arm, scene, smoke) / "command.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        print(datetime.now(timezone.utc).isoformat(), shlex.join(command), file=stream, flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def summarize(output: Path, smoke: bool, stage: int = 1) -> Path:
    rows = []
    for scene in SCENES:
        for arm in stage_arms(stage):
            path = run_directory(output, arm, scene, smoke) / "evaluation.json"
            result = json.loads(path.read_text(encoding="utf-8"))
            rows.append({field: result.get(field) for field in SUMMARY_FIELDS})
    target = output.resolve() / ("smoke" if smoke else "full") / "summary.csv"
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=STAGES, default=1)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=2, help="Concurrent runs. Each full run holds a 1.5 GB replay buffer.")
    parser.add_argument("--arm", action="append", choices=ARMS)
    parser.add_argument("--scene", action="append", choices=SCENES)
    args = parser.parse_args()
    output = args.output_root or stage_output(args.stage)
    arms = stage_arms(args.stage)
    if args.arm and any(arm not in arms for arm in args.arm):
        parser.error(f"Stage {args.stage} supports only {', '.join(arms)}")
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    selected_arms = tuple(dict.fromkeys(args.arm)) if args.arm else arms
    scenes = tuple(dict.fromkeys(args.scene)) if args.scene else SCENES
    pairs = [(arm, scene) for scene in scenes for arm in selected_arms]
    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(_train, output, arm, scene, args.smoke, args.stage): (arm, scene) for arm, scene in pairs}
        for future in as_completed(pending):
            arm, scene = pending[future]
            try:
                future.result()
                print(f"{arm} {scene} finished", flush=True)
            except subprocess.CalledProcessError:
                failed.append((arm, scene))
                print(f"{arm} {scene} failed. See {run_directory(output, arm, scene, args.smoke)}/command.log",
                      file=sys.stderr, flush=True)
    if failed:
        return 1
    if len(pairs) == len(arms) * len(SCENES):
        print(f"summary: {summarize(output, args.smoke, args.stage)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
