"""Publish four matched Round 12 PPO conditions with portable evidence and GIFs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from html import escape
from html.parser import HTMLParser
from itertools import product
import json
from multiprocessing import get_context
import os
from pathlib import Path
from struct import unpack
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import quote

from project_paths import OUTPUT_DIR, PROJECT_ROOT

from .round8_settings import CHECKPOINTS, MAP_SEEDS
from .round12_export import (
    CONDITIONS, KEY, MODES, TRIALS, _copy_checked, _gif_digest, _index, _read_csv, _read_json, _sha256, _source,
)

if TYPE_CHECKING:
    from .round12_comparison import Source


ARCHIVE = PROJECT_ROOT / "docs/cpu_metadrive_artifacts"
PREVIOUS = ARCHIVE / "round12_extension"
DESTINATION = ARCHIVE / "round12_combined"
RUNS = OUTPUT_DIR / "round12_combined_cpu_metadrive"
NEW = "fixed15_heading"
PREFLIGHT = OUTPUT_DIR / "round12_combined_cpu_metadrive_smoke" / NEW / "standard_1s/A/preflight"
ORDINARY = MODES[0]
ARMS = {
    "fixed5": "5点・向き報酬なし",
    "fixed15": "15点・向き報酬なし",
    "heading5": "5点・向き報酬あり",
    NEW: "15点・向き報酬あり",
}
OLD_ARMS = {
    "fixed5": ("fixed15", "control"),
    "fixed15": ("fixed15", "treatment"),
    "heading5": ("heading", "treatment"),
}
LABELS = {
    "standard_1s": "1秒先1点・重み0.60",
    "single_5s_w002": "5秒先1点・重み0.02",
    "multi_1to5s_w005": "1〜5秒先5点・重み0.05",
}
DIRECTIONS = {"X-R": "右折", "X-L": "左折"}
MEDIA_TYPES = {"metadrive_render": "シミュレーター描画", "measured_trace": "実測ログから描画"}
MANIFEST = (*KEY, "arm", "is_final", "route_points", "heading_reward_enabled", "source_origin", "gif_kind",
            "gif_href", "gif_sha256", "gif_bytes", "checkpoint_zip_sha256", "profile_sha256",
            "ordinary_result", "ordinary_result_sha256", "step_trace", "step_trace_sha256",
            "effective_config", "effective_config_sha256", "initial_policy_sha256")
SOURCE_ONLY_FIELDS = ("gif", "replay_result", "control_effective_config", "treatment_effective_config", "model_sha256")
PACKAGE_ID = "round12_combined_four_arms"


def _relative(path: Path, directory: Path) -> str:
    return Path(os.path.relpath(path, directory)).as_posix()


def _model_run(result: Path, direction: str) -> Path:
    return result.parents[2] / "roach" / direction


def _old_evidence_path(source: Path, stage: Path, destination: Path, published: dict[Path, str]) -> str:
    if source not in published:
        if source.is_relative_to(ARCHIVE):
            href = _relative(source, destination)
        else:
            relative = Path("data/previous") / source.relative_to(OUTPUT_DIR)
            _copy_checked(source, stage / relative)
            href = relative.as_posix()
        published[source] = href
    return published[source]


def _staged_path(stage: Path, destination: Path, relative: str) -> Path:
    root = destination if Path(relative).parts[0] == ".." else stage
    return (root / relative).resolve()


def _digests(row: dict, ordinary: Path, trace: Path, gif: Path) -> dict:
    return {**row, "ordinary_result_sha256": _sha256(ordinary), "step_trace_sha256": _sha256(trace),
            "gif_sha256": _gif_digest(gif), "gif_bytes": gif.stat().st_size}


def _old_episodes(previous: Path, stage: Path, destination: Path) -> list[dict]:
    from .from_rest_budget_evaluate import _initial_policy_digest
    from .round12_comparison import OUTER_BY_EXIT, OUTER_BY_EXIT_DISTANCE, OUTER_BY_EXIT_STEP, OUTER_DISTANCE
    from .round12_report import EVENTS, VALUES

    numeric = (*VALUES, "first_deceleration_distance_m", OUTER_DISTANCE, OUTER_BY_EXIT_DISTANCE, OUTER_BY_EXIT_STEP)
    expected = set(product(CONDITIONS, TRIALS, MAP_SEEDS, map(str, CHECKPOINTS)))
    manifest = _index([row for row in _read_csv(previous / "data/manifest.csv") if row["controller"] == ORDINARY],
                      ("phase", "arm", *KEY), {(*arm, *key) for arm in set(OLD_ARMS.values()) | {("heading", "control")}
                                                for key in expected}, previous / "data/manifest.csv")
    tables = {phase: _index([row for row in _read_csv(previous / f"data/{phase}/episodes.csv")
                             if row["controller"] == ORDINARY],
                            ("arm", *KEY), {(arm, *key) for arm in ("control", "treatment") for key in expected},
                            previous / f"data/{phase}/episodes.csv") for phase in ("fixed15", "heading")}
    episodes = []
    published = {}
    for arm, (phase, group) in OLD_ARMS.items():
        for key in sorted(expected):
            media = manifest[phase, group, *key]
            row = dict(tables[phase][group, *key])
            if arm == "fixed5" and any(media[field] != manifest["heading", "control", *key][field]
                                        for field in ("model_sha256", "ordinary_result_sha256", "gif_sha256")):
                raise ValueError(f"{key}: the 5-point control differs between the published comparisons")
            ordinary = _source(PROJECT_ROOT, media["ordinary_result_repository_path"])
            trace = _source(PROJECT_ROOT, media["step_trace_repository_path"])
            gif = (previous / media["gif_href"]).resolve()
            if not gif.is_relative_to(ARCHIVE) or row["model_sha256"] != media["model_sha256"]:
                raise ValueError(f"{key}: the published evaluation or GIF does not match the comparison")
            for field in (*EVENTS, OUTER_BY_EXIT, "is_final"):
                if field in ("branch_in_target_lane", "lane_kept_through_branch") and row[field] == "":
                    row[field] = None
                elif row[field] in {"True", "False"}:
                    row[field] = row[field] == "True"
                else:
                    raise ValueError(f"{key}: missing archived value for {field}")
            for field in numeric:
                row[field] = float(row[field]) if row[field] else None
            config = _model_run(ordinary, row["direction"]) / "effective_config.json"
            initialization = config.with_name("initialization.json")
            profile = config.parents[2] / "input_profile.toml"
            for receipt in (initialization, profile):
                _old_evidence_path(receipt, stage, destination, published)
            for field in SOURCE_ONLY_FIELDS:
                row.pop(field, None)
            row.update(x_timesteps=int(key[-1]), route_points=int(row["route_points"]), phase="combined",
                       arm=arm, heading_reward_enabled=arm == "heading5", checkpoint_zip_sha256=media["model_sha256"],
                       ordinary_result=_old_evidence_path(ordinary, stage, destination, published),
                       step_trace=_old_evidence_path(trace, stage, destination, published), gif_kind=media["gif_kind"],
                       gif_href=_relative(gif, destination),
                       effective_config=_old_evidence_path(config, stage, destination, published),
                       effective_config_sha256=_sha256(config), initial_policy_sha256=_initial_policy_digest(initialization))
            row = _digests(row, ordinary, trace, gif)
            if any(str(row[field]) != media[field] for field in
                   ("ordinary_result_sha256", "step_trace_sha256", "gif_sha256", "gif_bytes")):
                raise ValueError(f"{key}, {arm}: source hash differs from the previous release")
            episodes.append(row)
    return episodes


def _new_source(runs: Path, condition: str, trial: str, direction: str, step: int) -> Source:
    from .round12_comparison import Source

    return Source(runs / NEW / condition / trial, runs / NEW / "unused_replay",
                  condition, trial, direction, step, 15, "new")


def _copy_run(source: Source, stage: Path, relative: Path) -> tuple[str, str]:
    from .from_rest_budget_evaluate import _initial_policy_digest
    from .round12_comparison import HEADING_SETTING

    config = source.run / "effective_config.json"
    audit = _read_json(source.run / "control_config_audit.json")
    config_sha = _sha256(config)
    initialization_sha = _initial_policy_digest(source.initialization)
    if (audit["arm"] != NEW or audit["heading_reward"] != HEADING_SETTING
            or audit["effective_config_sha256"] != config_sha
            or audit["initialization"]["policy_sha256"] != initialization_sha
            or _read_json(config)["environment"]["heading_reward"] != HEADING_SETTING):
        raise ValueError(f"{config}: the combined arm's saved settings differ from the training audit")
    names = ("control_config_audit.json", "effective_config.json", "initialization.json", "training_summary.json",
             "final.zip", "ppo_updates.csv", "seed_usage.csv", "training_episodes.csv")
    for name in names:
        _copy_checked(source.run / name, stage / relative / "roach" / source.direction / name)
    return config_sha, initialization_sha


def _ordinary_fields(rows: list[dict]) -> dict:
    from .round11_followup1_replay import _find_branch

    step = _find_branch(rows)
    return {
        "branch_reached": step is not None, "branch_in_target_lane": None if step is None else rows[step]["in_target_lane"],
        "lane_kept_through_branch": None if step is None else all(row["in_target_lane"] for row in rows[:step + 1]),
        "intervention_applied": False, "intervention_not_applied": False, "intervention_status": "ordinary",
    }


def _new_evaluation(source: Source, stage: Path, relative: Path, config_sha: str, initialization_sha: str) -> dict:
    from .round12_branch_frames import course_geometry, render_trace
    from .round12_comparison import _audit_heading_trace, _load_ordinary, _metrics_with_outer_departure
    from .run_round9 import TARGET_LANES

    result, trace_rows = _load_ordinary(source)
    trace = source.trial_root / result["step_trace"]
    terms = _audit_heading_trace(trace_rows, result, trace, enabled=True)
    metrics = _metrics_with_outer_departure(trace_rows, result, source)
    result_href = relative / source.result.relative_to(source.trial_root)
    trace_href = relative / result["step_trace"]
    checkpoint_receipt = source.run / "checkpoints" / f"{source.step:08d}.json"
    _copy_checked(source.result, stage / result_href)
    _copy_checked(trace, stage / trace_href)
    _copy_checked(checkpoint_receipt, stage / relative / checkpoint_receipt.relative_to(source.trial_root))
    if result["gif"]:
        for field in ("gif", "trajectory_plot", "timeseries_plot"):
            _copy_checked(source.trial_root / result[field], stage / relative / result[field])
        gif_href, gif_type = relative / result["gif"], "metadrive_render"
    else:
        gif_href = Path(f"media/{source.condition}-{source.trial}-{source.direction}-{source.step:08d}.gif")
        geometry = course_geometry(source.profile, source.run / "final.zip", source.direction,
                                   MAP_SEEDS[source.direction], TARGET_LANES[source.direction])
        (stage / gif_href).parent.mkdir(parents=True, exist_ok=True)
        label = f"{source.condition}  {source.trial}  {source.direction}  {source.step:,} steps  |  15 points + heading"
        render_trace(stage / gif_href, trace_rows, geometry, dt=result["control_dt_s"], label=label)
        gif_type = "measured_trace"
    record = {
        "phase": "combined", "arm": NEW, "condition": source.condition, "trial": source.trial,
        "direction": source.direction, "x_timesteps": source.step, "is_final": source.step == CHECKPOINTS[-1],
        "route_points": 15, "source_origin": "new", "heading_reward_enabled": True, "controller": ORDINARY,
        "checkpoint_zip_sha256": result["model_sha256"], "profile_sha256": result["profile_sha256"],
        "ordinary_result": result_href.as_posix(), "step_trace": trace_href.as_posix(),
        "effective_config": (relative / "roach" / source.direction / "effective_config.json").as_posix(),
        "effective_config_sha256": config_sha, "initial_policy_sha256": initialization_sha,
        "gif_href": gif_href.as_posix(), "gif_kind": gif_type,
        **_ordinary_fields(trace_rows), **metrics, **terms,
    }
    return _digests(record, source.result, trace, stage / gif_href)


def _new_run(task) -> list[dict]:
    runs, stage, condition, trial, direction = task
    relative = Path("data/new") / condition / trial
    source = _new_source(runs, condition, trial, direction, CHECKPOINTS[-1])
    config_sha, initialization_sha = _copy_run(source, stage, relative)
    return [_new_evaluation(_new_source(runs, condition, trial, direction, step), stage, relative,
                            config_sha, initialization_sha) for step in CHECKPOINTS]


def _angle_tables(episodes: list[dict], stage: Path, destination: Path) -> list[dict]:
    from .round12_heading_errors import SCOPES, _load_geometry, _read_trace, _summarize as _summarize_angles

    geometries = {}
    for row in episodes:
        if row["arm"] == "fixed5" and row["is_final"] and row["direction"] not in geometries:
            config = _staged_path(stage, destination, row["effective_config"])
            geometries[row["direction"]] = _load_geometry({**row, "control_effective_config": str(config)})
    groups = defaultdict(list)
    for row in episodes:
        path = _staged_path(stage, destination, row["step_trace"])
        trace = _read_trace(path, geometries[row["direction"]], row["direction"], row["heading_reward_enabled"])
        for scope, (count, median_deg) in trace.scope_samples.items():
            row[f"{scope}_heading_samples"] = count
            row[f"{scope}_median_abs_heading_error_deg"] = median_deg
        flags = {key: str(row[key]) for key in ("stopped_until_timeout", "intervention_applied")}
        for trial in (row["trial"], "all"):
            groups[row["condition"], row["direction"], trial, "final" if row["is_final"] else "intermediate",
                   row["arm"]].append((flags, trace))
    fields = ("condition", "direction", "trial", "period", "arm", "scope")
    return [dict(zip(fields, (*key, scope), strict=True)) | _summarize_angles(cohort, scope)
            for key, cohort in sorted(groups.items()) for scope in SCOPES]


def _gif_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        return unpack("<HH", stream.read(10)[6:])


CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f6f7f9;color:#1f2933;font:1rem/1.55 'Yu Gothic UI',Meiryo,sans-serif}
header,main,footer{padding:12px 24px} h1{font-size:1.35rem;margin:0} p{margin:.35rem 0} a{color:#0b5cad}
nav a{margin-right:1rem} h2{font-size:1.2rem;background:#e8f2ee;border-left:5px solid #287259;padding:4px 10px}
#intermediate>h2{background:#efedf7;border-color:#604782}
.group{margin:0 0 12px;padding:8px 10px 10px;background:#fff;border:1px solid #d5dce5;border-radius:6px}
.group h3{font-size:1rem;margin:0 0 6px}
.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
figure{margin:0;min-width:0;background:#f8fafc;border:1px solid #d8dee6;border-radius:4px;overflow:hidden}
.shot{display:block;background:#142033;text-align:center} img{display:block;width:100%;height:auto;aspect-ratio:5/3;object-fit:contain}
figcaption{padding:5px 8px;font-size:.9rem} figcaption strong,figcaption span{display:block}
figcaption small{color:#475569} .pass{color:#1a6245;font-weight:700}
@media(max-width:960px){.cards{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:520px){header,main,footer{padding-left:8px;padding-right:8px}.cards{grid-template-columns:minmax(0,1fr)}}
"""


def _gallery(groups: dict, stage: Path, destination: Path) -> str:
    html = [f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Round 12 固定点数と向き報酬のGIF比較</title><style>{CSS}</style></head><body>
<header><h1>Round 12 固定点数と向き報酬のGIF比較</h1>
<p>通常PPOの912走行を、同じ試験、方向、学習時点の4走行ずつ横に並べた。画像を開くと原寸で見られる。</p>
<p>各組では、時間先読みと予測位置ペナルティの重みをそろえた。</p>
<nav><a href="#final">最終方策</a><a href="#intermediate">学習途中</a>
<a href="data/summary.csv">通過件数と集計</a><a href="data/episodes.csv">走行別データ</a></nav></header><main>"""]
    first = True
    for identifier, label, steps in (("final", "最終方策", CHECKPOINTS[-1:]),
                                     ("intermediate", "学習途中の18時点", CHECKPOINTS[:-1])):
        html.append(f'<section id="{identifier}"><h2>{label}</h2>')
        for condition, trial, direction, step in product(CONDITIONS, TRIALS, MAP_SEEDS, steps):
            title = f"{LABELS[condition]}　試験{trial}・{DIRECTIONS[direction]}　学習{step:,}ステップ"
            key = (condition, trial, direction, step)
            html.append(f'<section class="group"><h3>{title}</h3><div class="cards">')
            loading = "eager" if first else "lazy"
            for arm, arm_label in ARMS.items():
                row = groups[key][arm]
                href = quote(row["gif_href"], safe="/._-")
                gif = _staged_path(stage, destination, row["gif_href"])
                width, height = _gif_size(gif)
                passed = row["turn_passed_in_target_lane"]
                outcome = "指定車線を維持して出口を通過" if passed else "指定車線を維持した出口通過なし"
                state = "pass" if passed else "outcome"
                alt = escape(f"{title}　{arm_label}　{outcome}", quote=True)
                html.append(f'<figure data-arm="{arm}" data-step="{step}">'
                            f'<a class="shot" href="{href}"><img src="{href}" width="{width}" height="{height}" '
                            f'loading="{loading}" alt="{alt}"></a><figcaption><strong>{arm_label}</strong>'
                            f'<span class="{state}">{outcome}</span><small>{MEDIA_TYPES[row["gif_kind"]]}</small>'
                            '</figcaption></figure>')
            first = False
            html.append('</div></section>')
        html.append('</section>')
    html.append('</main><footer><nav><a href="data/manifest.csv">GIF・実測ログ・設定の照合表</a>'
                '<a href="data/preflight/observation_reward.json">学習前の観測・報酬の確認</a>'
                '<a href="data/preflight/smoke_evaluation.json">短時間学習の確認</a></nav></footer></body></html>')
    return "\n".join(html) + "\n"


class _ImageSources(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.sources = Counter()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img":
            self.sources[dict(attrs).get("src")] += 1


def _shared_file(destination: Path, relative: str) -> Path:
    path = (destination / relative).resolve()
    if Path(relative).is_absolute() or not (path.is_relative_to(destination) or path.is_relative_to(ARCHIVE)):
        raise ValueError(f"{relative}: expected a portable path inside the package or CPU archive")
    return path


def _matches_file(path: Path, digest: str, normalized_text: set[Path]) -> bool:
    if _sha256(path) == digest:
        return True
    if path.suffix not in (".json", ".csv", ".toml", ".html"):
        return False
    # A Windows Git checkout can convert line endings without changing the evidence.
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    if digest not in (sha256(lf).hexdigest(), sha256(lf.replace(b"\n", b"\r\n")).hexdigest()):
        return False
    normalized_text.add(path)
    return True


def verify(destination: Path) -> dict:
    """Verify the shared package using only its files and the linked archive GIFs."""
    from .round12_heading_calibration import HEADING_WEIGHT

    _sha256.cache_clear()
    _read_json.cache_clear()
    path = destination / "data/manifest.csv"
    manifest = _read_csv(path)
    expected = set(product(CONDITIONS, TRIALS, MAP_SEEDS, map(str, CHECKPOINTS), ARMS))
    _index(manifest, (*KEY, "arm"), expected, path)
    audit = _read_json(destination / "data/export_audit.json")
    if (audit["package"], audit["groups"], audit["evaluation_rows"], audit["new_evaluation_rows"]) != (
        PACKAGE_ID, 228, 912, 228,
    ):
        raise ValueError(f"{destination}: the saved comparison is incomplete")
    normalized_text = set()
    for relative, digest in audit["sha256"].items():
        file = (destination / relative).resolve()
        if not file.is_relative_to(destination) or not _matches_file(file, digest, normalized_text):
            raise ValueError(f"{file}: the packaged file differs from its verified copy")
    for row in manifest:
        gif = _shared_file(destination, row["gif_href"])
        if (_gif_digest(gif) != row["gif_sha256"] or gif.stat().st_size != int(row["gif_bytes"])):
            raise ValueError(f"{gif}: shared GIF differs from the recorded evaluation")
        checked = {}
        for field in ("ordinary_result", "step_trace", "effective_config"):
            file = _shared_file(destination, row[field])
            if not _matches_file(file, row[f"{field}_sha256"], normalized_text):
                raise ValueError(f"{file}: evaluation evidence differs from the manifest")
            checked[field] = file
        result = _read_json(checked["ordinary_result"])
        trial = checked["ordinary_result"].parents[2]
        config = checked["effective_config"]
        profile = config.parents[2] / "input_profile.toml"
        environment = _read_json(config)["environment"]
        initialization = _read_json(config.with_name("initialization.json"))
        points = 15 if row["arm"] in ("fixed15", NEW) else 5
        heading = {"enabled": True, "weight": HEADING_WEIGHT} if row["arm"] in ("heading5", NEW) else None
        if ((trial / result["step_trace"]).resolve() != checked["step_trace"]
                or (result["comparison_condition"], result["trial"], result["map_seed"], result["x_timesteps"]) != (
                    row["condition"], row["trial"], MAP_SEEDS[row["direction"]], int(row["x_timesteps"]),
                ) or len(environment["route_points"]["distances_m"]) != points or int(row["route_points"]) != points
                or environment.get("heading_reward") != heading or result.get("heading_reward") != heading
                or (row["heading_reward_enabled"] == "True") != (heading is not None)
                or result["model_sha256"] != row["checkpoint_zip_sha256"]
                or result["profile_sha256"] != row["profile_sha256"]
                or not _matches_file(profile, row["profile_sha256"], normalized_text)
                or initialization["policy_sha256"] != row["initial_policy_sha256"]):
            raise ValueError(f"{checked['ordinary_result']}: evaluation provenance differs from the manifest")
        if row["arm"] == NEW:
            step = int(row["x_timesteps"])
            ledger = _read_json(config.parent / "checkpoints" / f"{step:08d}.json")
            if ledger["model_sha256"] != row["checkpoint_zip_sha256"] or ledger["update"]["stage_timesteps"] != step:
                raise ValueError(f"{config}: checkpoint ledger differs from the evaluated policy")
            if row["is_final"] == "True" and _sha256(config.with_name("final.zip")) != row["checkpoint_zip_sha256"]:
                raise ValueError(f"{config}: packaged final ZIP differs from the evaluated policy")
    gallery = _ImageSources()
    gallery.feed((destination / "gifs.html").read_text(encoding="utf-8"))
    if gallery.sources != Counter(quote(row["gif_href"], safe="/._-") for row in manifest):
        raise ValueError(f"{destination}: the gallery must contain the GIF for every saved evaluation")
    return {**audit, "line_ending_normalized_files": len(normalized_text)}


def build(runs: Path, previous: Path, destination: Path, *, jobs: int, preflight: Path = PREFLIGHT) -> dict:
    from .report_assets import write_csv
    from .round12_comparison import OUTER_BY_EXIT, OUTER_BY_EXIT_DISTANCE, _summarize

    _sha256.cache_clear()
    _read_json.cache_clear()
    if (runs.is_relative_to(destination) or destination.is_relative_to(runs)
            or previous.is_relative_to(destination) or destination.is_relative_to(previous)
            or ARCHIVE.is_relative_to(destination)):
        raise ValueError("Choose a dedicated folder separate from the training runs and previous release")
    receipt = destination / "data/export_audit.json"
    if ((receipt.is_file() and _read_json(receipt).get("package") != PACKAGE_ID)
            or (not receipt.is_file() and any((destination / path).exists() for path in ("data/manifest.csv", "gifs.html")))):
        raise ValueError("The destination already contains a different gallery or manifest")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".round12-combined-", dir=destination.parent) as scratch:
        stage = Path(scratch)
        for filename in ("observation_reward.json", "smoke_evaluation.json"):
            check = preflight / filename
            if _read_json(check)["arm"] != NEW:
                raise ValueError(f"{check}: preflight evidence belongs to a different arm")
            _copy_checked(check, stage / "data/preflight" / filename)
        episodes = _old_episodes(previous, stage, destination)
        for condition, trial in product(CONDITIONS, TRIALS):
            relative = Path(condition) / trial / "input_profile.toml"
            _copy_checked(runs / NEW / relative, stage / "data/new" / relative)
        tasks = [(runs, stage, *key) for key in product(CONDITIONS, TRIALS, MAP_SEEDS)]
        with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
            for count, new in enumerate(pool.map(_new_run, tasks), start=1):
                episodes.extend(new)
                print(f"{count}/{len(tasks)} new model groups packaged", flush=True)
        groups = defaultdict(dict)
        for row in episodes:
            key = tuple(row[field] for field in KEY)
            if row["arm"] in groups[key]:
                raise ValueError(f"{key}: duplicate results for {row['arm']}")
            groups[key][row["arm"]] = row
        if groups.keys() != set(product(CONDITIONS, TRIALS, MAP_SEEDS, CHECKPOINTS)) or any(
            arms.keys() != ARMS.keys() for arms in groups.values()
        ):
            raise ValueError("The four arms must share every condition, trial, turn direction and checkpoint")
        angles = _angle_tables(episodes, stage, destination)
        pair_values = (
            "turn_passed_in_target_lane", "turn_entered", "first_deceleration_distance_m", "reached_10m",
            "approach_10m_overspeed_kmh", OUTER_BY_EXIT, OUTER_BY_EXIT_DISTANCE, "stopped_until_timeout",
        )
        paired = [{**dict(zip(KEY, key, strict=True)), "is_final": key[-1] == CHECKPOINTS[-1],
                   **{f"{field}_{arm}": row[field] for arm, row in group.items() for field in pair_values}}
                  for key, group in sorted(groups.items())]
        write_csv(stage / "data/episodes.csv", episodes, (*KEY, "arm", "is_final", "turn_passed_in_target_lane"))
        write_csv(stage / "data/summary.csv", _summarize(episodes),
                  ("condition", "arm", "period", "trial", "direction", "episodes", "turn_passed_in_target_lane"))
        write_csv(stage / "data/paired.csv", paired, KEY)
        write_csv(stage / "data/heading_errors.csv", angles, ("condition", "direction", "trial", "period", "arm", "scope"))
        write_csv(stage / "data/manifest.csv", [{key: row[key] for key in MANIFEST} for row in episodes], MANIFEST)
        (stage / "gifs.html").write_text(_gallery(groups, stage, destination), encoding="utf-8")
        audit = {
            "package": PACKAGE_ID, "groups": len(groups), "evaluation_rows": len(episodes),
            "new_evaluation_rows": sum(row["arm"] == NEW for row in episodes),
            "checkpoint_steps": list(CHECKPOINTS), "sha256": {path.relative_to(stage).as_posix(): _sha256(path)
                                                               for path in sorted(stage.rglob("*")) if path.is_file()},
        }
        (stage / "data/export_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        for subtree in ("media", "data"):
            for path in sorted((stage / subtree).rglob("*")):
                if path.is_file():
                    target = destination / path.relative_to(stage)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(target)
        (stage / "gifs.html").replace(destination / "gifs.html")
    return verify(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--preflight", type=Path, default=PREFLIGHT)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--verify", action="store_true", help="Verify an existing package without training logs")
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / ".round12-combined-mplconfig"))
    destination = args.output.resolve()
    audit = (verify(destination) if args.verify else
             build(args.runs.resolve(), args.previous.resolve(), destination, jobs=args.jobs,
                   preflight=args.preflight.resolve()))
    print(f"{audit['evaluation_rows']} evaluations in {audit['groups']} groups: {args.output / 'gifs.html'}")
    if audit["line_ending_normalized_files"]:
        print(f"Matched {audit['line_ending_normalized_files']} text files after LF/CRLF normalization.")


if __name__ == "__main__":
    main()
