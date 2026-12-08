"""Package verified Round 12 tables, evidence references and GIFs for offline use."""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from hashlib import file_digest
from itertools import product
import json
import math
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from project_paths import OUTPUT_DIR, PROJECT_ROOT

from .round8_settings import CHECKPOINTS, MAP_SEEDS


COMPARISONS = OUTPUT_DIR / "round12_extension/comparison_inputs"
DESTINATION = PROJECT_ROOT / "docs/cpu_metadrive_artifacts/round12_extension"
PHASES = ("fixed15", "heading")
CONDITIONS = ("standard_1s", "single_5s_w002", "multi_1to5s_w005")
TRIALS = ("A", "D")
ARMS = ("control", "treatment")
MODES = ("ppo_ppo", "ppo_speed")
KEY = ("condition", "trial", "direction", "x_timesteps")
PAIR_KEY = (*KEY, "controller")
EPISODE_KEY = (*PAIR_KEY, "arm")
HEADING_CONFIGURATION_AUDIT = Path("heading/heading_configuration_audit.csv")
EPISODE_COLUMNS = (
    "phase", *EPISODE_KEY, "is_final", "route_points", "source_origin", "intervention_status", "gif_kind",
)
MANIFEST_COLUMNS = (
    *EPISODE_COLUMNS,
    "gif_href", "gif_sha256", "gif_bytes", "model_sha256", "profile_sha256",
    "ordinary_result_repository_path", "ordinary_result_sha256",
    "replay_result_repository_path", "replay_result_sha256", "step_trace_repository_path", "step_trace_sha256",
)


@lru_cache(maxsize=None)
def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path}: expected a nonempty CSV with all fields present")
    return rows


@lru_cache(maxsize=None)
def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _index(rows: list[dict], fields: tuple[str, ...], expected: set, path: Path) -> dict:
    indexed = {tuple(row[field] for field in fields): row for row in rows}
    if len(indexed) != len(rows) or indexed.keys() != expected:
        raise ValueError(f"{path}: expected {len(expected)} unique rows over {', '.join(fields)}")
    return indexed


def _source(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    allowed = (root / "outputs", root / "docs/cpu_metadrive_artifacts")
    if not relative or not any(path.is_relative_to(directory) for directory in allowed) or not path.is_file():
        raise ValueError(f"{relative}: expected a saved file in the run outputs or CPU archive")
    return path


def _check_summary(rows, episodes, phase, path):
    groups = (("", ""), *product(("", *TRIALS), MAP_SEEDS))
    periods = ("all", "final", "intermediate")
    indexed = _index(
        rows, ("condition", "arm", "controller", "period", "trial", "direction"),
        {(*cohort, period, *group)
         for cohort in product(CONDITIONS, ARMS, MODES) for period in periods for group in groups},
        path,
    )
    for (condition, arm, controller, period, trial, direction), total in indexed.items():
        matching = [
            row for row in episodes
            if row["condition"] == condition and row["arm"] == arm and row["controller"] == controller
            and (period == "all" or (row["is_final"] == "True") == (period == "final"))
            and (not trial or row["trial"] == trial) and (not direction or row["direction"] == direction)
        ]
        success = sum(row["turn_passed_in_target_lane"] == "True" for row in matching)
        if (total["phase"], int(total["episodes"]), int(total["turn_passed_in_target_lane"])) != (
            phase, len(matching), success
        ):
            raise ValueError(f"{path}: main metric disagrees with the matching episode rows")


def _phase_rows(source: Path, phase: str, steps: tuple[int, ...]) -> list[dict]:
    episodes_path = source / phase / "episodes.csv"
    paired_path = source / phase / "paired.csv"
    summary_path = source / phase / "summary.csv"
    episodes = _read_csv(episodes_path)
    keys = set(product(CONDITIONS, TRIALS, MAP_SEEDS, map(str, steps), MODES))
    arms = _index(episodes, EPISODE_KEY, {(*key, arm) for key in keys for arm in ARMS}, episodes_path)
    paired = _index(_read_csv(paired_path), PAIR_KEY, keys, paired_path)
    for key, pair in paired.items():
        final = str(int(key[3]) == steps[-1])
        if (pair["phase"], pair["is_final"]) != (phase, final):
            raise ValueError(f"{paired_path}: inconsistent phase or final checkpoint at {key}")
        for arm in ARMS:
            row = arms[(*key, arm)]
            if (row["phase"], row["is_final"], row["turn_passed_in_target_lane"]) != (
                phase, final, pair[f"turn_passed_in_target_lane_{arm}"]
            ):
                raise ValueError(f"{episodes_path}: paired main metric differs at {key}, {arm}")
    _check_summary(_read_csv(summary_path), episodes, phase, summary_path)
    return episodes


def _heading_configuration(path: Path, root: Path, weight: float) -> int:
    rows = _read_csv(path)
    _index(rows, ("condition", "trial", "direction", "period"),
           set(product(CONDITIONS, TRIALS, MAP_SEEDS, ("intermediate", "final"))), path)
    for row in rows:
        for arm in ARMS:
            config = _source(root, row[f"{arm}_effective_config"])
            if _sha256(config) != row[f"{arm}_effective_config_sha256"]:
                raise ValueError(f"{path}: effective configuration hash differs for {config}")
            init = _read_json(_source(root, str(config.with_name("initialization.json"))))
            if (init["timesteps"] != 0 or init["source_model_sha256"] is not None
                    or init["optimizer_state_entries"] != 0 or init["rl_seed"] != 0
                    or init["policy_sha256"] != row[f"{arm}_initial_policy_sha256"]):
                raise ValueError(f"{path}: step-zero policy provenance differs for {config}")
        matches = row["control_initial_policy_sha256"] == row["treatment_initial_policy_sha256"]
        if (row["initial_policy_sha256_matches"] != str(matches)
                or float(row["treatment_heading_reward_weight"]) != weight):
            raise ValueError(f"{path}: step-zero policy comparison or heading reward weight differs")
    return len(rows)


def _gif_digest(path: Path) -> str:
    with path.open("rb") as stream:
        if stream.read(6) not in (b"GIF87a", b"GIF89a") or len(stream.read(7)) != 7:
            raise ValueError(f"{path}: invalid GIF header")
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) != b";":
            raise ValueError(f"{path}: missing GIF trailer")
    return _sha256(path)


def _evidence(row: dict, root: Path) -> tuple[dict, Path]:
    normal = _source(root, row["ordinary_result"])
    result = _read_json(normal)
    for key in ("trial", "case_id", "model_sha256", "profile_sha256"):
        if result[key] != row[key]:
            raise ValueError(f"{normal}: mismatched evaluation {key}")
    if result["x_timesteps"] != int(row["x_timesteps"]) or result["map_seed"] != MAP_SEEDS[row["direction"]]:
        raise ValueError(f"{normal}: checkpoint step or direction differs")
    replay = _source(root, row["replay_result"]) if row["replay_result"] else None
    trace = _source(root, row["step_trace"])
    gif = _source(root, row["gif"])
    if row["gif_kind"] not in ("metadrive_render", "measured_trace"):
        raise ValueError(f"{gif}: unrecognized GIF source {row['gif_kind']!r}")
    gif_sha = _gif_digest(gif)
    trace_sha = _sha256(trace)
    if row["intervention_status"] == "applied":
        if replay is None:
            raise ValueError(f"{trace}: applied intervention is missing its replay result")
        data = _read_json(replay)
        if (data["source"]["result_sha256"] != _sha256(normal) or data["trace_sha256"] != trace_sha
                or data["gif_sha256"] != gif_sha or data["gif_kind"] != row["gif_kind"]
                or (replay.parent / data["gif"]).resolve() != gif
                or replay.with_name("steps.jsonl.gz") != trace):
            raise ValueError(f"{replay}: intervention evidence differs from the aggregate row")
    elif trace != (normal.parents[2] / result["step_trace"]).resolve():
        raise ValueError(f"{normal}: ordinary trace differs from the aggregate row")
    return {
        **{key: row[key] for key in EPISODE_COLUMNS},
        "gif_sha256": gif_sha, "gif_bytes": gif.stat().st_size,
        "model_sha256": row["model_sha256"], "profile_sha256": row["profile_sha256"],
        "ordinary_result_repository_path": normal.relative_to(root).as_posix(),
        "ordinary_result_sha256": _sha256(normal),
        "replay_result_repository_path": replay.relative_to(root).as_posix() if replay else "",
        "replay_result_sha256": _sha256(replay) if replay else "",
        "step_trace_repository_path": trace.relative_to(root).as_posix(), "step_trace_sha256": trace_sha,
    }, gif


def _check_reused_rows(records: list[dict]) -> None:
    indexed = {(row["phase"], *(row[key] for key in EPISODE_KEY)): row for row in records}
    for row in records:
        key = tuple(row[field] for field in KEY)
        normal = indexed[(row["phase"], *key, "ppo_ppo", row["arm"])]
        if any(normal[name] != row[name] for name in ("model_sha256", "profile_sha256", "ordinary_result_sha256")):
            raise ValueError(f"{key}: ordinary and intervention modes must use the same policy")
        if row["controller"] == "ppo_speed" and row["intervention_status"] != "applied" and any(
            row[name] != normal[name] for name in ("gif_sha256", "step_trace_sha256")
        ):
            raise ValueError(f"{key}: a run without intervention must reuse its ordinary trace and GIF")
        if row["phase"] == "heading" and row["arm"] == "control":
            reused = indexed[("fixed15", *key, row["controller"], "control")]
            if any(row[name] != reused[name] for name in ("model_sha256", "gif_sha256", "step_trace_sha256")):
                raise ValueError(f"{key}: the phases refer to different controls")


def _copy_checked(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, destination)
    if _sha256(destination) != _sha256(source):
        raise IOError(f"{destination}: copy differs from the source")


def _media_links(records, sources, stage: Path, destination: Path, root: Path) -> dict[str, str]:
    preferred = {}
    archive = root / "docs/cpu_metadrive_artifacts"
    for row, gif in zip(records, sources, strict=True):
        digest = row["gif_sha256"]
        if digest not in preferred or gif.is_relative_to(archive):
            preferred[digest] = (row, gif)
    locations = {}
    for digest, (row, gif) in preferred.items():
        if gif.is_relative_to(archive):
            href = Path(os.path.relpath(gif, destination)).as_posix()
        else:
            mode = "ppo" if row["controller"] == "ppo_ppo" else "pedal30m"
            token = "-".join((row["condition"], row["trial"], row["direction"],
                              f"{int(row['x_timesteps']):08d}", row["arm"], mode, digest[:16]))
            href = f"media/{token}.gif"
            _copy_checked(gif, stage / href)
        locations[digest] = href
    return locations


def export(
    comparisons: Path, destination: Path, *, evidence: list[Path],
    root: Path = PROJECT_ROOT, steps: tuple[int, ...] = CHECKPOINTS,
) -> dict:
    _read_json.cache_clear()
    _sha256.cache_clear()
    comparisons, destination, root = comparisons.resolve(), destination.resolve(), root.resolve()
    if (destination.is_relative_to(comparisons) or comparisons.is_relative_to(destination)
            or (root / "docs/cpu_metadrive_artifacts").is_relative_to(destination)):
        raise ValueError("Choose a dedicated export folder separate from the comparison inputs and CPU archive")
    paths = [Path("control_inventory.csv"), Path("fixed15/control_retraining_audit.csv"),
             Path("heading_calibration.json"), HEADING_CONFIGURATION_AUDIT, Path("heading/heading_errors.csv")]
    paths.extend(Path(phase) / file for phase, file in product(PHASES, ("episodes.csv", "paired.csv", "summary.csv")))
    inputs = {Path("data") / path: comparisons / path for path in paths}
    for path in evidence:
        src = _source(root, str(path))
        if src.suffix not in (".csv", ".json"):
            raise ValueError(f"{src}: evidence must be a CSV or JSON")
        inputs[Path("data/evidence") / src.relative_to(root)] = src
    inventory = comparisons / paths[0]
    _index(_read_csv(inventory), KEY, set(product(CONDITIONS, TRIALS, MAP_SEEDS, map(str, steps))), inventory)
    _read_csv(comparisons / paths[1])
    calibration = _read_json(comparisons / paths[2])
    weight = calibration["heading_weight_points_per_rad_per_step"]
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError(f"{comparisons / paths[2]}: heading reward requires a positive finite weight")
    configuration_count = _heading_configuration(comparisons / HEADING_CONFIGURATION_AUDIT, root, weight)
    records, gifs = [], []
    for phase in PHASES:
        for episode in _phase_rows(comparisons, phase, steps):
            row, gif = _evidence(episode, root)
            records.append(row)
            gifs.append(gif)
    _check_reused_rows(records)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".round12-export-", dir=destination.parent) as scratch:
        stage = Path(scratch)
        for relative, path in inputs.items():
            _copy_checked(path, stage / relative)
        links = _media_links(records, gifs, stage, destination, root)
        for row in records:
            row["gif_href"] = links[row["gif_sha256"]]
        manifest = stage / "data/manifest.csv"
        with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()
            writer.writerows(records)
        expected_manifest = [{key: str(value) for key, value in row.items()} for row in records]
        if _read_csv(manifest) != expected_manifest:
            raise IOError("The saved manifest differs from its evaluation rows")
        audit = {
            "schema_version": 1,
            "evaluation_rows": len(records),
            "heading_configuration_audit_rows": configuration_count,
            "checkpoint_steps": steps,
            "unique_gifs": len(links),
            "copied_gifs": sum(value.startswith("media/") for value in links.values()),
            "linked_archive_gifs": sum(not value.startswith("media/") for value in links.values()),
            "manifest_gif_paths_relative_to": "directory containing data/ and media/",
            "manifest_repository_paths_relative_to": "repository root",
            "manifest_sha256": _sha256(manifest),
            "data_sha256": {path.as_posix(): _sha256(src) for path, src in inputs.items()},
        }
        (stage / "data/export_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        for subtree in ("media", "data"):
            for path in sorted((stage / subtree).rglob("*")):
                if path.is_file():
                    target = destination / path.relative_to(stage)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(target)
        for digest, href in links.items():
            if _gif_digest((destination / href).resolve()) != digest:
                raise IOError(f"{href}: published GIF does not match the manifest")
        for relative, digest in {**audit["data_sha256"], "data/manifest.csv": audit["manifest_sha256"]}.items():
            if _sha256(destination / relative) != digest:
                raise IOError(f"{relative}: published data does not match the export audit")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparisons", type=Path, default=COMPARISONS)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--evidence", action="append", type=Path, default=[])
    args = parser.parse_args()
    audit = export(args.comparisons, args.output, evidence=args.evidence)
    print(f"{args.output}: {audit['evaluation_rows']} evaluation rows, {audit['unique_gifs']} verified GIFs")


if __name__ == "__main__":
    main()
