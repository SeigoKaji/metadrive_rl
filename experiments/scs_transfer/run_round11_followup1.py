"""Run the CPU Round 11 paired turn probe, beginning with the A-right final checkpoint."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
import io
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "outputs/ppo_round11_cpu_metadrive"
DEFAULT_OUTPUT = ROOT / "outputs/round11_followup1_cpu_metadrive"
PILOT = "A-X-R-X-0-roach"
CONTROLLERS = ("ppo_ppo", "ppo_speed", "pursuit_ppo", "pursuit_speed")


def _json(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _csv(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _preserve(path, content):
    data = content.encode() if isinstance(content, str) else content
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Different existing artifact at {path}. Use a fresh --output-dir.")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _initialize(root, out):
    if root == out or root in out.parents or out in root.parents:
        raise ValueError("Keep the experiment output separate from the saved CPU source.")
    profile = root / "multi_1to5s_w005/A/input_profile.toml"
    if _sha(profile) != _sha(root / "multi_1to5s_w005/D/input_profile.toml"):
        raise ValueError("The A and D trial profiles differ.")
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "experiment.json"
    if not marker.exists() and any(out.iterdir()):
        raise ValueError(f"Choose an unused output directory: {out}")
    # Compare source bytes on resumption, including the locally modified original evaluator.
    files = ("round11_followup1_cohort", "round11_followup1_replay", "round11_followup1_metrics",
             "evaluate", "environment", "geometry", "from_rest_control_probe", "roach_speed", "telemetry")
    _preserve(marker, _json({
        "experiment": "round11_followup1", "source": str(root), "pilot": PILOT,
        "profile_sha256": _sha(profile),
        "code_sha256": {f: _sha(Path(__file__).with_name(f + ".py")) for f in files},
    }))
    packages = ("metadrive-simulator", "panda3d", "torch", "stable-baselines3", "numpy", "gymnasium")
    _preserve(out / "runtime.json", _json({
        "repo_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "python": platform.python_version(), "packages": {p: version(p) for p in packages},
    }))
    # environment.BASE_PROFILE is resolved at import, including in spawned child processes.
    os.environ.update(SCS_TRANSFER_PROFILE=str(profile), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
                      PYGAME_HIDE_SUPPORT_PROMPT="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(out / ".mplconfig"))
    (out / "cases").mkdir(exist_ok=True)


def _case_result(saved, out):
    folder = out / "cases" / saved.key
    source = {**saved.to_dict(), "saved_result_sha256": _sha(saved.result_path),
              "saved_trace_sha256": _sha(saved.trace_path)}
    if folder.exists():
        data = json.loads((folder / "result.json").read_text())
        if data["source"] != source or data["steps_sha256"] != _sha(folder / "steps.jsonl.gz"):
            raise ValueError(f"Different source or trace for completed case {saved.key}")
        return data
    import torch
    from .round11_followup1_replay import run_case

    torch.set_num_threads(1)
    verification, episodes, traces = run_case(saved.matrix_case, saved.load_result(), saved.load_rows())
    if ({row["controller"] for row in episodes} != set(CONTROLLERS) or len(episodes) != 4
            or set(traces) != set(CONTROLLERS) or verification["branch_step"] != saved.branch_step):
        raise RuntimeError(f"Missing branch or controller for {saved.key}")
    # Only publish a case after all four traces and checks have completed.
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staging = Path(tmp) / "case"
        staging.mkdir()
        path = staging / "steps.jsonl.gz"
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            for controller in CONTROLLERS:
                for row in traces[controller]:
                    line = {"controller": controller, **row}
                    stream.write(json.dumps(line, ensure_ascii=False, allow_nan=False) + "\n")
        result = {"source": source, "verification": verification,
                  "episodes": episodes, "steps_sha256": _sha(path)}
        (staging / "result.json").write_text(_json(result), encoding="utf-8")
        staging.rename(folder)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot", "all"), required=True)
    parser.add_argument("--jobs", type=int, choices=(2, 4), default=4)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    root, out = args.source_root.resolve(), args.output_dir.resolve()
    _initialize(root, out)
    from .round11_followup1_cohort import load_cohort
    cohort = load_cohort(root)
    _preserve(out / "cohort.csv", _csv([case.to_dict() for case in cohort]))
    selected = [case for case in cohort if case.entry_step is not None]
    pilot = next(case for case in selected if case.key == PILOT)
    print(f"{len(selected)}/{len(cohort)} saved episodes entered the turn.", flush=True)
    if args.stage == "pilot":
        result = _case_result(pilot, out)
        print(_json({key: result[key] for key in ("verification", "episodes")}), flush=True)
        return
    if not (out / "cases" / PILOT / "result.json").is_file():
        parser.error("Run --stage pilot first and inspect its four branches.")
    results = {PILOT: _case_result(pilot, out)}
    others = [case for case in selected if case.key != PILOT]
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(_case_result, case, out): case.key for case in others}
        for done in as_completed(jobs):
            key = jobs[done]
            results[key] = done.result()
            print(f"{len(results)}/{len(selected)} cases verified: {key}", flush=True)
    from .round11_followup1_figure import draw_speed_profiles
    from .round11_followup1_report import write_report
    draw_speed_profiles(out, [results[case.key] for case in selected])
    write_report(out, cohort, [results[case.key] for case in selected])
    print(f"Saved {4 * len(results)} paired rollouts and report to {out}", flush=True)


if __name__ == "__main__":
    main()
