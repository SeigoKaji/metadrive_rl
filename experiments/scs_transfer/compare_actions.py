"""Compare saved PPO evaluations for the discrete and continuous action spaces."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
from os.path import relpath
from pathlib import Path
from shutil import copyfile
from statistics import mean
from tempfile import TemporaryDirectory
from urllib.parse import quote

from input_attribution.reporting import _write_text

from .compare_weights import CONDITION_KEYS, STAGES, _different_fields, _stop_caption, _trace
from .report import CLASSIFICATION, CSS, REASONS, escaped, fmt, local_path, paragraph, section, table
from .report_assets import MODEL_IDS, PROJECT, evaluation_results, expected_cases, read_json, write_csv


PAGE = "action_comparison.html"
CSV = "action_comparison.csv"
MEDIA = "report/action_comparison_media/discrete"
BASELINE = PROJECT / "outputs/scs_transfer_w0p6"
OUTPUT = PROJECT / "outputs/scs_transfer_w0p6_continuous"
MODES = (("baseline", "Discrete", "離散"), ("candidate", "Box", "連続"))
EXPECTED_SPACES = {
    "Discrete": {"type": "Discrete", "n": 9},
    "Box": {"type": "Box", "shape": [2], "dtype": "float32", "low": [-1.0, -1.0], "high": [1.0, 1.0]},
}
DISTRIBUTIONS = {"Discrete": "CategoricalDistribution", "Box": "DiagGaussianDistribution"}
BUDGET_KEYS = (
    "requested_total_timesteps", "actual_stage_timesteps", "rollout_updates", "optimizer_epochs",
    "scs_timesteps", "sxs_timesteps", "cumulative_timesteps", "map_seeds", "speed_kmh",
)
CASE_METRICS = (
    "success", "strict_success", "turn_pass", "start_stop", "pre_turn_stop", "turn_stop", "post_turn_stop",
    "lane_departure", "timeout", "out_of_road", "crash", "termination_reason", "episode_length", "episode_time_s",
    "time_in_target_lane_ratio", "lateral_offset_rmse_m", "goal_time_s", "turn_enter_speed_kmh", "turn_mean_speed_kmh",
    "turn_min_speed_kmh", "turn_exit_speed_kmh", "measured_lateral_accel_max_abs_mps2", "prediction_error_mean_m",
    "total_reward",
)
MEDIA_CSS = """
.paired-gifs { margin: .6rem 0; }
.paired-gifs summary { cursor: pointer; }
.paired-gifs .pair-grid { display: grid; grid-template-columns: repeat(2,minmax(245px,1fr));
  gap: .7rem; overflow-x: auto; padding: .55rem 0; }
.paired-gifs figure { min-width: 0; margin: 0; }
.paired-gifs figcaption { font-weight: 700; margin-bottom: .3rem; }
.paired-gifs img { display: block; width: 100%; height: auto; margin-bottom: .2rem; }
"""
MEDIA_SCRIPT = """
document.addEventListener("toggle", event => {
  const pair = event.target;
  if (!pair.matches("details.paired-gifs[open]")) return;
  for (const preview of pair.querySelectorAll("template")) {
    preview.replaceWith(preview.content.cloneNode(true));
  }
}, true);

function openLinkedPair() {
  const pair = document.getElementById(location.hash.slice(1));
  if (pair?.matches("details.paired-gifs")) pair.open = true;
}
addEventListener("hashchange", openLinkedPair);
openLinkedPair();
"""


def _normalize_settings(config: dict, mode: str) -> tuple[dict, list[str]]:
    """Allow the known input space and policy head changes while keeping the remaining settings comparable."""
    environment, ppo, transfer = (dict(config[key]) for key in ("environment", "ppo", "transfer"))
    host = dict(environment["host"])
    source = dict(environment["source"])
    issues = []
    if host.pop("discrete_action", None) is not (mode == "Discrete"):
        issues.append("environment.host.discrete_action")
    if environment.pop("action_space", None) != EXPECTED_SPACES[mode]:
        issues.append("environment.action_space")
    if ppo.pop("action_space", None) != {"Discrete": "Discrete(9)", "Box": "Box(-1.0, 1.0, (2,), float32)"}[mode]:
        issues.append("ppo.action_space")
    head_size = {"Discrete": 9, "Box": 2}[mode]
    head = f"(action_net): Linear(in_features=64, out_features={head_size}, bias=True)"
    architecture = ppo["policy_architecture"]
    if architecture.count(head) != 1:
        issues.append("ppo.policy_architecture.action_net")
    ppo["policy_architecture"] = architecture.replace(head, "(action_net)")
    if ppo.pop("action_distribution", DISTRIBUTIONS[mode]) != DISTRIBUTIONS[mode]:
        issues.append("ppo.action_distribution")
    if environment["lookahead"].get("prediction_reward_weight") != 0.6:
        issues.append("environment.lookahead.prediction_reward_weight")

    source.pop("path", None)
    source.pop("sha256", None)
    transfer.pop("source_model_sha256", None)
    settings = {key: value for key, value in config.items() if key != "profile"}
    settings.update(environment=dict(environment, host=host, source=source), ppo=ppo, transfer=transfer)
    return settings, issues


def _training_comparison(baseline: Path, output: Path) -> tuple[int, int, list[str]]:
    matched_configs = matched_budgets = 0
    differences = []
    for model in MODEL_IDS:
        configs = [read_json(root / model / "effective_config.json") for root in (baseline, output)]
        if all(configs):
            config_differences = []
            normalized = []
            for config, (side, mode, _) in zip(configs, MODES, strict=True):
                settings, issues = _normalize_settings(config, mode)
                normalized.append(settings)
                config_differences.extend(f"{side}.{field}" for field in issues)
            if normalized[0] != normalized[1]:
                config_differences.extend(_different_fields(*normalized) or ["missing field in effective settings"])
            differences.extend(f"{model} {field}" for field in config_differences)
            matched_configs += not config_differences
        summaries = [read_json(root / model / "training_summary.json") for root in (baseline, output)]
        if all(summary.get("status") == "success" for summary in summaries):
            old, new = summaries
            budget_differences = [key for key in BUDGET_KEYS if key not in old or key not in new or old[key] != new[key]]
            differences.extend(f"{model} training_summary.{key}" for key in budget_differences)
            matched_budgets += not budget_differences
    return matched_configs, matched_budgets, differences


def _geometry_comparison(baseline: Path, output: Path, conditions: dict) -> tuple[int, list[str]]:
    geometries = {f"{condition['map']}_{condition['map_seed']}" for condition in conditions.values()}
    matched = 0
    differences = []
    for map_name in sorted(geometries):
        path = Path("geometry") / f"{map_name}.json"
        before, after = (read_json(root / path) for root in (baseline, output))
        if before and after:
            if before == after:
                matched += 1
            else:
                differences.append(map_name)
    return matched, differences


def _control_metrics(result: dict, trace: list[dict], mode: str) -> dict:
    rows = trace[1:]
    if not rows or trace[0].get("action_id") is not None or trace[0].get("requested_action") is not None:
        raise ValueError(f"{result['case_id']}: invalid reset or empty control trace")
    for row in rows:
        commands = tuple(row[key] for key in ("steering", "accelerator", "brake"))
        if (not all(math.isfinite(value) and abs(value) <= 1.0 for value in commands)
                or min(commands[1:]) < 0.0):
            raise ValueError(f"{result['case_id']}: invalid applied control at step {row['step']}")
        requested = row.get("requested_action")
        if mode == "Box" and (
            row["action_id"] is not None or not isinstance(requested, list) or len(requested) != 2
            or not all(math.isfinite(value) and abs(value) <= 1.0 for value in requested)
        ):
            raise ValueError(f"{result['case_id']}: invalid continuous command at step {row['step']}")
        if mode == "Discrete" and (type(row["action_id"]) is not int or not 0 <= row["action_id"] < 9):
            raise ValueError(f"{result['case_id']}: invalid discrete command at step {row['step']}")
    first = rows[0]
    return {
        "first_applied_steering": first["steering"],
        "first_applied_signed_pedal": first["accelerator"] - first["brake"],
        "mean_abs_applied_steering": mean(abs(row["steering"]) for row in rows),
        "mean_applied_accelerator": mean(row["accelerator"] for row in rows),
        "mean_applied_brake": mean(row["brake"] for row in rows),
        "fractional_command_ratio": mean(
            any(0 < abs(row[key]) < 1 for key in ("steering", "accelerator", "brake")) for row in rows
        ),
        "peak_speed_kmh": max(row["speed_kmh"] for row in trace),
        "maximum_route_progress_m": max(row["route_s_m"] for row in trace) - trace[0]["route_s_m"],
    }


def _case_fields(result: dict | None, root: Path, side: str, mode: str) -> dict:
    if not result:
        return {f"{side}_available": False}
    episode = result["episodes"][0]
    fields = {key: episode[key] for key in CASE_METRICS}
    fields.update(available=True, turn_entered=episode["turn_enter_speed_kmh"] is not None,
                  model_sha256=result["model_sha256"],
                  stops=json.dumps(episode["stops"], ensure_ascii=False))
    trace = _trace(root, result)
    if trace is not None:
        fields.update(_control_metrics(result, trace, mode))
    fields["control_trace_available"] = trace is not None
    return {f"{side}_{key}": value for key, value in fields.items()}


def _pair_rows(baseline: Path, output: Path, conditions: dict, pairs: dict) -> list[dict]:
    paired = []
    for identifier, condition in conditions.items():
        old, new = pairs[identifier]
        row = {
            **condition,
            **_case_fields(old, baseline, "baseline", "Discrete"),
            **_case_fields(new, output, "candidate", "Box"),
        }
        if old and new:
            row["evaluation_inputs_match"] = (
                all(key in old and key in new and old[key] == new[key] for key in CONDITION_KEYS)
                and old["status"] == new["status"] == "success"
                and old["evaluation_episodes"] == 1 and old["deterministic"]
                and old.get("action_space_type", "Discrete") == "Discrete" and new.get("action_space_type") == "Box"
            )
            row["reset_observation_identical"] = old["initial_observation"] == new["initial_observation"]
            row["lane_time_difference_pp"] = 100 * (
                row["candidate_time_in_target_lane_ratio"] - row["baseline_time_in_target_lane_ratio"]
            )
            row["total_reward_difference"] = row["candidate_total_reward"] - row["baseline_total_reward"]
            if row["baseline_control_trace_available"] and row["candidate_control_trace_available"]:
                row["maximum_route_progress_difference_m"] = (
                    row["candidate_maximum_route_progress_m"] - row["baseline_maximum_route_progress_m"]
                )
        paired.append(row)
    return paired


def _gif_asset(root: Path, result: dict | None) -> Path | None:
    path = local_path(root, result.get("gif")) if result else None
    if path is None:
        return None
    path = path.resolve()
    if (path.parent != root / "evaluation" / result["case_id"]
            or path.suffix.lower() != ".gif" or path.stat().st_size < 7):
        return None
    with path.open("rb") as gif:
        signature = gif.read(6)
        gif.seek(-1, 2)
        if signature not in (b"GIF87a", b"GIF89a") or gif.read(1) != b";":
            return None
    return path


def _file_stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _stage_gif(source: Path, destination: Path, previous_copy: dict) -> dict | None:
    if destination.is_file() and not destination.is_symlink() and source.samefile(destination):
        return None
    source_stamp = {"path": str(source), "source": _file_stamp(source)}
    if destination.is_file() and not destination.is_symlink():
        if previous_copy == {**source_stamp, "destination": _file_stamp(destination)}:
            return previous_copy
    with TemporaryDirectory(prefix=".stage-gif-", dir=destination.parent) as directory:
        staged = Path(directory) / "episode.gif"
        try:
            staged.hardlink_to(source)
        except OSError:
            copyfile(source, staged)
            if _file_stamp(source) != source_stamp["source"]:
                raise RuntimeError(f"Baseline GIF changed while being copied: {source}")
        staged.replace(destination)
    return None if source.samefile(destination) else {**source_stamp, "destination": _file_stamp(destination)}


def _paired_media(baseline: Path, output: Path, paired: list[dict], pairs: dict) -> list[str]:
    media_root = output / MEDIA
    if media_root.resolve() != media_root:
        raise ValueError(f"Comparison media must be stored in its output directory: {media_root}")
    cache = media_root / ".copies.json"
    try:
        previous = {} if cache.is_symlink() else read_json(cache)
    except ValueError:
        previous = {}
    cached = dict(previous)
    missing = []
    for row in paired:
        identifier = row["case_id"]
        old, new = pairs[identifier]
        left, right = _gif_asset(baseline, old), _gif_asset(output, new)
        if left is None or right is None:
            missing.append(identifier)
            continue
        media_root.mkdir(parents=True, exist_ok=True)
        archived = media_root / f"{identifier}.gif"
        copied = _stage_gif(left, archived, previous.get(identifier, {}))
        if copied is not None:
            cached[identifier] = copied
        else:
            cached.pop(identifier, None)
        row["baseline_comparison_gif"] = archived.relative_to(output).as_posix()
        row["candidate_comparison_gif"] = right.relative_to(output).as_posix()
    if cached != previous:
        _write_text(cache, json.dumps(cached, ensure_ascii=False) + "\n")
    return missing


def _group_summary(paired: list[dict]) -> str:
    groups = (
        ("事前学習後のSCS・学習済み", "pretraining_scs", "classification", "seen"),
        ("事前学習後のSCS・未学習", "pretraining_scs", "classification", "unseen"),
        ("SXS・初速0 km/h", "comparison_sxs", "evaluation_initial_speed_kmh", 0),
        ("SXS・初速30 km/h", "comparison_sxs", "evaluation_initial_speed_kmh", 30),
        ("追加学習後のSCS・学習済み", "retention_scs", "classification", "seen"),
        ("追加学習後のSCS・未学習", "retention_scs", "classification", "unseen"),
    )
    metrics = ("turn_entered", "turn_pass", "success", "strict_success", "start_stop", "pre_turn_stop", "turn_stop",
               "lane_departure")
    rows = []
    for label, stage, key, value in groups:
        members = [row for row in paired if row["stage"] == stage and row[key] == value]
        if not members:
            continue
        counts = [
            " → ".join(f"{sum(row[f'{side}_{metric}'] for row in members)}/{len(members)}" for side, _, _ in MODES)
            for metric in metrics
        ]
        rows.append((label, *counts))
    return table(("離散 → 連続", "旋回進入", "旋回通過", "ゴール到達", "厳密成功", "発進地点で停止",
                  "進入前に停止", "旋回内で停止", "指定車線を逸脱"), rows)


def _outcome(row: dict, side: str) -> str:
    if not row[f"{side}_available"]:
        return '<span class="note">取得待ち</span>'
    glyphs = ("○" if row[f"{side}_{field}"] else "×" for field in ("turn_pass", "success", "strict_success"))
    turn, goal, strict = glyphs
    reason = row[f"{side}_termination_reason"]
    stop = _stop_caption(row[f"{side}_stops"])
    lane_time = fmt(row[f"{side}_time_in_target_lane_ratio"], metric="time_in_target_lane_ratio")
    departure = "あり" if row[f"{side}_lane_departure"] else "なし"
    progress = fmt(row.get(f"{side}_maximum_route_progress_m"))
    return (f"通過{turn}・到達{goal}・厳密成功{strict}<br><small>"
            f"停止 {escaped(stop)}<br>終了 {escaped(REASONS.get(reason, reason))}"
            f"<br>経路上の最大前進 {progress} m<br>指定車線内 {lane_time}・逸脱 {departure}</small>")


def _control_cell(row: dict, side: str) -> str:
    if not row.get(f"{side}_control_trace_available"):
        return "—"

    def value(key: str, signed: bool = False) -> str:
        return fmt(row[f"{side}_{key}"], sign=signed)

    intermediate = fmt(row[f"{side}_fractional_command_ratio"], metric="fractional_command_ratio")
    return (f"最初の操舵 {value('first_applied_steering', True)}・ペダル {value('first_applied_signed_pedal', True)}"
            f"<br><small>平均 |操舵| {value('mean_abs_applied_steering')}・"
            f"アクセル {value('mean_applied_accelerator')}・ブレーキ {value('mean_applied_brake')}"
            f"<br>中間値が入った制御ステップ {intermediate}</small>")


def _gif_pair(row: dict) -> str:
    identifier = row["case_id"]
    figures = []
    for side, _, label in MODES:
        url = quote(relpath(row[f"{side}_comparison_gif"], "report"))
        title = f"{identifier} {label}の走行"
        figures.append(
            f'<figure><figcaption>{label}</figcaption><a href="{url}">'
            f'<template><img src="{url}" alt="{escaped(title)}" decoding="async"></template>'
            "原寸で開く</a></figure>"
        )
    return (f'<details class="paired-gifs" id="gif-{escaped(identifier)}">'
            f'<summary>{escaped(identifier)}の離散・連続GIF</summary>'
            f'<div class="pair-grid">{"".join(figures)}</div></details>')


def _case_tables(output: Path, rows: list[dict]) -> str:
    has_gallery = local_path(output, "report/gifs.html") is not None
    parts = []
    for stage, title in STAGES:
        stage_rows = []
        control_rows = []
        previews = []
        for row in rows:
            if row["stage"] != stage:
                continue
            identifier = row["case_id"]
            label = escaped(identifier)
            if has_gallery and row["candidate_available"]:
                label = f'<a href="gifs.html#{quote(identifier)}">{label}</a>'
            category = CLASSIFICATION[row["classification"]]
            speed = row["evaluation_initial_speed_kmh"]
            label += f"<br><small>{escaped(category)}・初速 {speed} km/h</small>"
            preview = "—"
            if row.get("baseline_comparison_gif") and row.get("candidate_comparison_gif"):
                previews.append(_gif_pair(row))
                preview = f'<a href="#gif-{quote(identifier)}">並べて見る</a>'
            stage_rows.append((label, *(_outcome(row, side) for side, _, _ in MODES), preview))
            control_rows.append((label, *(_control_cell(row, side) for side, _, _ in MODES)))
        parts.append(section(stage, title, table(("評価条件", "離散", "連続", "対応GIF"), stage_rows)
                             + "".join(previews)
                             + '<details><summary>ステアリングとペダルの実測指令</summary>'
                             + table(("評価条件", "離散", "連続"), control_rows) + "</details>"))
    return "".join(parts)


def _make_page(output: Path, rows: list[dict], paired: list[dict], status: dict) -> str:
    navigation = [(CSV, "比較CSV"), ("#summary", "最終評価の比較")]
    navigation.extend((f"#{stage}", title) for stage, title in STAGES)
    navigation.extend((filename, label) for filename, label in (
        ("analysis.html", "詳細分析"), ("gifs.html", "全33条件の走行GIF"), ("driving_walkthrough.html", "走行解説"),
    ) if local_path(output, f"report/{filename}"))
    nav = "".join(f'<a href="{target}">{escaped(label)}</a>' for target, label in navigation)
    issue_keys = ("training_differences", "geometry_differences", "inconsistent_cases", "missing_traces", "missing_media")
    issues = [item for key in issue_keys for item in status[key]]
    audit = paragraph(f"設定の照合を通過 {status['matched_training_configs']}/9。学習ステップ数が一致 "
                      f"{status['matched_training_budgets']}/9、道路形状と目標経路が一致 {status['matched_geometries']}/7。")
    if issues:
        audit += paragraph("条件照合で差または欠落が見つかりました。 " + "、".join(issues))
    method = paragraph(
        "先読み位置ペナルティ重みは両方0.6です。離散PPOは9選択肢のうち確率が最大の操作を選びます。"
        "連続PPOは正規分布の平均を使い、操舵と符号付きペダルをそれぞれ−1〜1の範囲に収めます。"
        "各方式で学習乱数は1種類、各評価条件は同じ初期観測で決定論的に1走行です。"
    ) + paragraph(
        "厳密成功は、指定車線の逸脱や発進後の停止を伴わず旋回を通過し、ゴールに到達した走行です。"
        "車線内時間には停止中も含みます。sは基準経路の始点から停止位置までの距離です。"
        "操作の平均は走行全体を集計します。中間値は、操舵・アクセル・ブレーキのいずれかの指令の絶対値が0と1の間の値です。",
        note=True,
    )
    summary = section("summary", "最終評価の比較", _group_summary(paired))
    return f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>離散行動と連続行動の比較</title><style>{CSS}{MEDIA_CSS}</style></head>
<body><header><h1>離散行動と連続行動の比較</h1><nav>{nav}</nav></header>
<main><p class="summary">両方の最終結果を取得済み {len(paired)}/{len(rows)} 条件</p>
{summary}{audit}{method}{_case_tables(output, rows)}</main>
<script>{MEDIA_SCRIPT}</script></body></html>
"""


def build_comparison(baseline: Path, output: Path) -> dict:
    baseline, output = baseline.resolve(), output.resolve()
    if baseline == output or baseline in output.parents or output in baseline.parents:
        raise ValueError("The baseline and output must be separate experiment directories.")
    directory = output / "report"
    if directory.resolve() != directory:
        raise ValueError(f"Comparison reports must be stored in their output directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".action_comparison.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _write_comparison(baseline, output)


def _write_comparison(baseline: Path, output: Path) -> dict:
    conditions = expected_cases()
    before, after = (evaluation_results(root)[0] for root in (baseline, output))
    pairs = {identifier: (before.get(identifier), after.get(identifier)) for identifier in conditions}
    rows = _pair_rows(baseline, output, conditions, pairs)
    paired = [row for row in rows if row["baseline_available"] and row["candidate_available"]]
    configs, budgets, training_differences = _training_comparison(baseline, output)
    geometries, geometry_differences = _geometry_comparison(baseline, output, conditions)
    directory = output / "report"
    status = {
        "paired_cases": len(paired),
        "matched_training_configs": configs,
        "matched_training_budgets": budgets,
        "matched_geometries": geometries,
        "training_differences": training_differences,
        "geometry_differences": geometry_differences,
        "inconsistent_cases": [row["case_id"] for row in paired
                               if not row["evaluation_inputs_match"] or not row["reset_observation_identical"]],
        "missing_traces": [row["case_id"] for row in paired
                           if not row["baseline_control_trace_available"] or not row["candidate_control_trace_available"]],
        "missing_media": _paired_media(baseline, output, paired, pairs),
        "html": str(directory / PAGE),
        "csv": str(directory / CSV),
    }
    write_csv(directory / CSV, rows, ("case_id", "stage", "map", "map_seed", "evaluation_initial_speed_kmh"))
    _write_text(directory / PAGE, _make_page(output, rows, paired, status))
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    status = build_comparison(args.baseline, args.output_root)
    print(json.dumps(status, ensure_ascii=False))
    if args.require_complete and (
        status["paired_cases"] != len(expected_cases()) or status["matched_training_configs"] != len(MODEL_IDS)
        or status["matched_training_budgets"] != len(MODEL_IDS) or status["matched_geometries"] != 7
        or any(status[key] for key in ("training_differences", "geometry_differences", "inconsistent_cases", "missing_traces",
                                      "missing_media"))
    ):
        parser.exit(1, "Comparison requires matched conditions, settings, budgets, geometry, traces, and GIFs.\n")


if __name__ == "__main__":
    main()
