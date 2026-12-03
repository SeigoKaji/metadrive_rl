"""Select round 8 observation trials and report the saved X evaluations."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import json
import math
from pathlib import Path

from input_attribution.reporting import _write_text

from .compare_weights import _trace
from .environment import X_RIGHT_TURN_SEEDS
from .evaluate import EVALUATION_SEED, METRICS_VERSION
from .report import CSS, REGION_LABELS, escaped, fmt, local_path, paragraph, section, table
from .report_assets import PROJECT, read_csv, read_json, write_csv
from .round6_report import _asset, _reason_name, _require_fields, _sha256, _url
from .round6_settings import INITIAL_LEARNING_RATE, N_STEPS, NUM_ENVS, TRIALS
from .round7_report import (
    MILESTONES, POINT_DISTANCES_M, RECENT_COUNT, SELECTION_RULE, Spec, _candidate_values,
    _metrics, _point_counts, _select,
)
from .round8_settings import CHECKPOINTS, MAP_SEEDS, POINTS_VARIANT, VARIANTS, WIDTH_VARIANTS, Variant
from .sac_report import _check_trace
from .telemetry import STOP_SECONDS, STOP_SPEED_KMH


DEFAULT_OUTPUT = PROJECT / "outputs/ppo_round8"
FINAL_STEP = CHECKPOINTS[-1]
POINTS = POINTS_VARIANT.name
MEDIA = {"gif": "走行GIF", "trajectory_plot": "軌跡", "timeseries_plot": "速度・操作・報酬"}
COLORS = ("#1e6091", "#a04b18", "#11765a", "#1e6091", "#a04b18")


@dataclass
class Run:
    root: Path
    variant: Variant
    direction: str
    config: dict
    summary: dict
    updates: list[dict]
    results: dict[int, dict]
    metrics: dict[int, dict]

    @property
    def trial(self) -> str:
        return self.config.get("trial", self.variant.trial) or "—"

    @property
    def title(self) -> str:
        suffix = "＋5点" if self.variant.name == POINTS else ""
        return f"{self.trial}・{self.variant.hidden_width}幅{suffix}"

    @property
    def final(self) -> dict:
        return self.metrics[FINAL_STEP]

    def case_id(self, step: int) -> str:
        case = f"{self.direction}-X-{MAP_SEEDS[self.direction]}"
        return case if step == FINAL_STEP else f"{case}-{step:08d}"

    def result_path(self, step: int) -> Path:
        return self.root / "evaluation" / self.case_id(step) / "result.json"


def _load_run(root: Path, variant: Variant, direction: str) -> Run:
    root = root / variant.name
    model = root / direction
    config = read_json(model / "effective_config.json")
    summary = read_json(model / "training_summary.json")
    run = Run(root, variant, direction, config, summary, read_csv(model / "ppo_updates.csv"), {}, {})
    if not config:
        return run
    seed = MAP_SEEDS[direction]
    lane = 2 if seed in X_RIGHT_TURN_SEEDS else 0
    points = variant.name == POINTS
    spec = Spec(variant.name, run.trial, variant.hidden_width, points)
    profile_sha256 = _sha256(root / "input_profile.toml")
    env, ppo = config["environment"], config["ppo"]
    _require_fields(env, {"map_name": "X", "scenario_seeds": [seed], "spawn_speed_kmh": 30}, model)
    if (env["source"]["sha256"] != profile_sha256 or env["observation_space"]["shape"] != [spec.input_size]
            or run.trial not in ("A", "D") or (variant.trial is not None and run.trial != variant.trial)):
        raise ValueError(f"{model}: unexpected trial, observation space or saved profile")
    settings = TRIALS[run.trial]
    _require_fields(ppo, {
        "rl_seed": 0, "vec_normalize": False, "n_steps": N_STEPS, "num_envs": NUM_ENVS,
        "batch_size": settings.batch_size, "n_epochs": settings.n_epochs,
        "learning_rate": INITIAL_LEARNING_RATE, "learning_rate_final": settings.final_learning_rate,
        "net_arch": {head: [spec.width, spec.width] for head in ("pi", "vf")},
    }, model)

    initial = None
    for step in CHECKPOINTS:
        path = run.result_path(step)
        result = read_json(path)
        if not result:
            continue
        final = step == FINAL_STEP
        checkpoint = model / ("final.zip" if final else f"checkpoints/{step:08d}.zip")
        expected = summary if final else read_json(checkpoint.with_suffix(".json"))
        _require_fields(result, {
            "case_id": run.case_id(step), "map": "X", "map_seed": seed, "target_lane_number": lane,
            "evaluation_initial_speed_kmh": 30, "x_timesteps": step, "deterministic": True,
            "evaluation_seed": EVALUATION_SEED, "evaluation_episodes": 1, "action_space_type": "Box",
            "checkpoint": checkpoint.relative_to(root).as_posix(), "profile_sha256": profile_sha256,
            "metrics_version": METRICS_VERSION, "model_sha256": expected["model_sha256"], "status": "success",
        }, path)
        if _sha256(checkpoint) != result["model_sha256"]:
            raise ValueError(f"{checkpoint}: model ZIP does not match evaluated checkpoint")
        reset = result["initial_observation"]
        if (len(reset) != spec.input_size or not all(math.isfinite(value) and 0 <= value <= 1 for value in reset)
                or (initial is not None and reset != initial)):
            raise ValueError(f"{path}: reset observation is inconsistent")
        initial = reset
        trace = _trace(root, result)
        if not _check_trace(result, trace) or trace[0]["vehicle_lane_index"][-1] != lane:
            raise ValueError(f"{path}: the trace does not match continuous control or the required reset lane")
        run.results[step] = result
        run.metrics[step] = {**_metrics(result, trace, path), **_point_counts(spec, trace, reset, path)}
        if points:
            run.metrics[step]["point_reset_valid"] = [int(value) for value in reset[264::3]]
    return run


def _selection(runs: list[Run]) -> dict:
    if any(list(run.results) != list(CHECKPOINTS) or run.summary.get("status") != "success" for run in runs):
        raise ValueError(f"{runs[0].direction}: both 256-width runs need all {len(CHECKPOINTS)} evaluations")
    left, right = runs
    if (left.config["environment"]["source"]["sha256"] != right.config["environment"]["source"]["sha256"]
            or left.results[FINAL_STEP]["initial_observation"] != right.results[FINAL_STEP]["initial_observation"]):
        raise ValueError(f"{left.direction}: initial conditions differ between A and D")
    candidates = {run.trial: _candidate_values(run) for run in runs}
    recent = CHECKPOINTS[-RECENT_COUNT - 1:-1]
    for run in runs:
        candidates[run.trial]["recent_model_sha256"] = [run.results[step]["model_sha256"] for step in recent]
    selected, reason = _select(candidates)
    return {
        "selected_trial": selected, "reason": reason, "rule": SELECTION_RULE, "milestones": list(MILESTONES),
        "recent_steps": list(recent), "candidates": candidates,
    }


def _select_directions(root: Path, directions: list[str]) -> None:
    path = root / "selection.json"
    recorded = read_json(path) or {"directions": {}}
    for direction in directions:
        value = _selection([_load_run(root, variant, direction) for variant in WIDTH_VARIANTS])
        existing = recorded["directions"].get(direction)
        if existing is not None and existing != value:
            raise ValueError(f"{path}: saved selection for {direction} differs from the current evaluation")
        recorded["directions"][direction] = value
        print(f"{direction}: {value['selected_trial']} · {value['reason']}")
    _write_text(path, json.dumps(recorded, ensure_ascii=False, indent=2) + "\n")


def _replay_verified(run: Run) -> bool:
    result = run.results[FINAL_STEP]
    replay = next((row for row in read_csv(run.root / "report/replay_check.csv")
                   if row["case_id"] == run.case_id(FINAL_STEP)), {})
    return replay.get("verification_status") == "complete" and replay.get("replay_matches") == "True" and (
        replay.get("model_sha256") == result["model_sha256"]
        and replay.get("reference_trace_sha256") == _sha256(run.root / result["step_trace"])
        and replay.get("reference_result_sha256") == _sha256(run.result_path(FINAL_STEP))
    )


def _cells(*values) -> list[str]:
    return [escaped(fmt(value)) for value in values]


def _measures(value: dict) -> list[str]:
    return _cells(
        *("達成" if value[key] else "—" for key in MILESTONES), value["lane_departure"],
        value["in_lane_progress_m"], value["maximum_route_progress_m"],
        None if value["time_in_target_lane_ratio"] is None else f"{value['time_in_target_lane_ratio']:.1%}",
        value["any_noninitial_stop"], _reason_name(value["termination_reason"]),
    )


METRIC_HEADINGS = (
    *MILESTONES.values(), "車線逸脱", "逸脱前進捗 (m)", "最大進捗 (m)", "指定車線内時間", "持続停止", "終了理由",
)


def _overview(groups: dict[str, list[Run]], selection: dict) -> str:
    runs = [run for group in groups.values() for run in group]
    final = [run.final for run in runs if FINAL_STEP in run.results]
    all_evaluations = [value for run in runs for value in run.metrics.values()]
    counts = table(("集計対象", "評価済み", *MILESTONES.values(), "車線逸脱", "持続停止"), (
        _cells(label, f"{len(values)}/{expected}", *(sum(row[key] for row in values) for key in
               (*MILESTONES, "lane_departure", "any_noninitial_stop")))
        for label, values, expected in (("最終モデル", final, len(runs)),
                                        ("途中・最終モデル", all_evaluations, len(runs) * len(CHECKPOINTS)))
    ))
    comparisons = []
    for direction, group in groups.items():
        by_variant = {run.variant.name: run for run in group}
        pairs = [
            (f"{width.trial}・256幅 − {width.trial}・64幅", by_variant[width.name],
             by_variant[f"baseline_{width.trial}_64"])
            for width in WIDTH_VARIANTS
        ]
        if direction in selection:
            trial = selection[direction]["selected_trial"]
            width = next(run for run in group if run.variant in WIDTH_VARIANTS and run.trial == trial)
            pairs.append((f"{trial}・256幅＋5点 − {trial}・256幅", by_variant[POINTS], width))
        for label, left, right in pairs:
            if FINAL_STEP in left.results and FINAL_STEP in right.results:
                gap = left.final["in_lane_progress_m"] - right.final["in_lane_progress_m"]
                comparisons.append(_cells(direction, label) + [f"{gap:+.2f}"] + _cells(
                    _reason_name(left.final["termination_reason"]), _reason_name(right.final["termination_reason"]),
                ))
    return counts + table(("コース", "最終モデルの比較", "逸脱前進捗の差 (m)", "左項の終了", "右項の終了"), comparisons)


def _chart(runs: list[Run], destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained", sharex=True)
    for ax, (title, metric, training) in zip(axes.flat, (
        ("In-lane progress before first departure (m)", "in_lane_progress_m", False),
        ("Maximum route progress (m)", "maximum_route_progress_m", False),
        ("Mean episode reward during training", "mean_episode_reward", True),
        ("Destination arrival rate during training", "success_rate", True),
    ), strict=True):
        for run, color in zip(runs, COLORS, strict=True):
            data = (
                {int(row["stage_timesteps"]): float(row[metric]) for row in run.updates if row.get(metric)}
                if training else {step: row[metric] for step, row in run.metrics.items()}
            )
            if data:
                ax.plot([step / 1000 for step in data], list(data.values()), marker=".", color=color,
                        linestyle="--" if run.variant.hidden_width == 64 else "-", linewidth=1.7,
                        label=f"{run.trial} {run.variant.hidden_width}" + (" + 5 points" if run.variant.name == POINTS else ""))
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(alpha=.22)
        if ax.lines:
            ax.legend(fontsize=8, loc="best", frameon=False)
        if metric == "success_rate":
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    for ax in axes[-1]:
        ax.set_xlabel("Training transitions (thousands)")
    pending = destination.with_suffix(".tmp.png")
    fig.savefig(pending, dpi=150)
    plt.close(fig)
    pending.replace(destination)


def _data_rows(runs: list[Run], directory: Path) -> tuple[list[dict], list[dict], list[dict]]:
    checkpoints, final, updates = [], [], []
    for run in runs:
        group = {"direction": run.direction, "map_seed": MAP_SEEDS[run.direction], "variant": run.variant.name,
                 "trial": run.trial, "hidden_width": run.variant.hidden_width, "route_points": run.variant.name == POINTS}
        updates.extend({**group, **row} for row in run.updates)
        for step, result in run.results.items():
            row = {
                **group, "transitions": step, "stage": "final" if step == FINAL_STEP else "checkpoint",
                "target_lane_number": result["target_lane_number"], "model_sha256": result["model_sha256"],
                "model_zip": _url(run.root / result["checkpoint"], directory),
                "evaluation_json": _url(run.result_path(step), directory),
                **{key: _url(run.root / result[key], directory) if result[key] else None
                   for key in (*MEDIA, "step_trace")},
                **{key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
                   for key, value in run.metrics[step].items()},
            }
            checkpoints.append(row)
            if step == FINAL_STEP:
                final.append({**row, "training_seconds": run.summary["elapsed_seconds"],
                              "gradient_updates": run.summary["gradient_updates"],
                              "replay_verified": _replay_verified(run)})
    return checkpoints, final, updates


def _media(run: Run, directory: Path) -> str:
    result = run.results[FINAL_STEP]
    links = [_asset(directory, run.root / result["checkpoint"], "最終モデル ZIP"),
             _asset(directory, run.result_path(FINAL_STEP), "評価 JSON"),
             _asset(directory, run.root / result["step_trace"], "ステップ記録"),
             _asset(directory, run.root / run.direction / "effective_config.json", "実効設定")]
    replay_path = run.root / "report" / "replay_check.csv"
    if replay_path.is_file():
        links.append(_asset(directory, replay_path, "再走行の照合CSV"))
    figures = []
    for key, label in MEDIA.items():
        path = local_path(run.root, result.get(key))
        if path is not None:
            url = _url(path, directory)
            figures.append(f'<figure><a href="{url}"><img src="{url}" alt="{label}" loading="lazy"></a>'
                           f'<figcaption>{label}</figcaption></figure>')
    stops = run.final["stops"]
    stop_summary = "持続停止なし" if not stops else "、".join(
        f"{REGION_LABELS[stop['region']]}の座標 ({stop['position_xy'][0]:.2f}, {stop['position_xy'][1]:.2f}) mで"
        f"{stop['duration_s']:.2f}秒、"
        f"{'再発進あり' if stop['restarted'] else '再発進なし'}" for stop in stops
    )
    departure = run.final["first_lane_departure_xy"]
    if departure is not None:
        stop_summary += (f"。初回車線逸脱は座標 ({departure[0]:.2f}, {departure[1]:.2f}) m、"
                         f"開始{run.final['first_lane_departure_time_s']:.2f}秒")
    evidence = "再走行一致" if _replay_verified(run) else "再走行照合待ち"
    return (f'<details class="case"><summary>{escaped(run.title)}の走行素材</summary>'
            + paragraph(f"{stop_summary}。{evidence}。")
            + '<p>' + ' · '.join(links) + '</p><div class="media-grid">' + ''.join(figures) + '</div></details>')


def _direction_html(direction: str, runs: list[Run], directory: Path, selection: dict) -> str:
    progress = table(("条件", "学習遷移", "保存済み評価", "学習状態", "設定"), (
        _cells(run.title, run.summary.get("actual_stage_timesteps"), f"{len(run.results)}/{len(CHECKPOINTS)}",
               {"running": "学習中", "success": "学習完了", "interrupted": "中断", "failed": "失敗"}.get(
                   run.summary.get("status"), "開始待ち"))
        + [" · ".join((_asset(directory, run.root / run.direction / "effective_config.json", "実効値"),
                      _asset(directory, run.root / "input_profile.toml", "入力プロファイル"))) if run.config else "—"]
        for run in runs
    ))
    selected = selection.get(direction)
    selection_html = paragraph(
        f"先読み5点の試験設定は{selected['selected_trial']}。{selected['reason']}" if selected else "試験A・Dを評価後に選定します。"
    )
    if selected:
        selection_html += table(("候補", "最終で達成", "直前3時点の達成数 (厳密・到達・通過・進入)",
                                 "逸脱前進捗の最終・直前中央値 (m)"), (
            _cells(trial, "・".join(label for label, hit in zip(MILESTONES.values(), row["final_milestones"],
                   strict=True) if hit) or "—", " / ".join(map(str, row["recent_milestone_counts"])),
                   f"{row['final_in_lane_progress_m']:.2f} / {row['recent_median_in_lane_progress_m']:.2f}")
            for trial, row in selected["candidates"].items()
        ))
    finals = table(("条件", *METRIC_HEADINGS, "総報酬", "学習時間 (分)", "勾配更新"), (
        _cells(run.title) + _measures(run.final)
        + _cells(run.final["total_reward"], run.summary["elapsed_seconds"] / 60, run.summary["gradient_updates"])
        for run in runs if FINAL_STEP in run.results
    ))
    checkpoint_tables = []
    for run in runs:
        if not run.results:
            continue
        rows = []
        for step, result in run.results.items():
            links = [_asset(directory, run.root / result["checkpoint"], "モデル"),
                     _asset(directory, run.result_path(step), "評価")]
            for key, label in MEDIA.items():
                path = local_path(run.root, result.get(key))
                if path is not None:
                    links.append(_asset(directory, path, label))
            rows.append(_cells(step) + _measures(run.metrics[step]) + [" · ".join(links)])
        checkpoint_tables.append(f'<details class="case"><summary>{escaped(run.title)}の全評価</summary>'
                                 + table(("遷移", *METRIC_HEADINGS, "保存ファイル"), rows) + '</details>')
    points = next((run for run in runs if run.variant.name == POINTS and run.results), None)
    point_html = ""
    if points:
        value = points.metrics[max(points.metrics)]
        samples = value["point_samples"]
        point_html = '<h3>先読み5点の有効性</h3>' + table(("先読み距離 (m)", "リセット時", "有効ステップ", "クリップ"), (
            _cells(distance, "有効" if valid else "無効", f"{count}/{samples}", f"{clipped}/{samples}")
            for distance, valid, count, clipped in zip(POINT_DISTANCES_M, value["point_reset_valid"],
                value["point_valid_counts"], value["point_clipped_counts"], strict=True)
        ))
    chart_html = ""
    if any(run.updates or run.results for run in runs):
        chart = directory / f"learning_{direction}.png"
        _chart(runs, chart)
        chart_html = (f'<h3>学習と決定論的評価</h3><figure><a href="{chart.name}"><img src="{chart.name}" '
                      f'alt="{direction}の学習曲線と評価進捗"></a>'
                      '<figcaption>上段は保存モデルの決定論的評価、下段は学習中に完了したエピソードの集計。</figcaption></figure>')
    return (progress + selection_html + '<h3>最終評価</h3>' + finals + chart_html + point_html
            + '<h3>保存モデルごとの評価</h3>' + ''.join(checkpoint_tables)
            + '<h3>最終走行</h3>' + ''.join(_media(run, directory) for run in runs if FINAL_STEP in run.results))


def _report(root: Path, *, partial: bool) -> Path:
    groups = {direction: [_load_run(root, variant, direction) for variant in VARIANTS] for direction in MAP_SEEDS}
    runs = [run for group in groups.values() for run in group]
    selection_path = root / "selection.json"
    selection = read_json(selection_path).get("directions", {})
    complete = all(len(run.results) == len(CHECKPOINTS) and run.summary.get("status") == "success"
                   and all(local_path(run.root, run.results[FINAL_STEP].get(key)) is not None for key in MEDIA)
                   and _replay_verified(run) for run in runs)
    if not partial and not complete:
        raise ValueError("Round 8 is incomplete. Use --partial to build a snapshot of available checkpoints.")
    for direction, group in groups.items():
        if direction in selection:
            if selection[direction] != _selection(group[:len(WIDTH_VARIANTS)]):
                raise ValueError(f"{direction}: recorded selection lost its original evaluation evidence")
            points = next(run for run in group if run.variant.name == POINTS)
            if points.config and points.trial != selection[direction]["selected_trial"]:
                raise ValueError(f"{direction}: the route-point run did not use the selected trial")
        elif complete:
            raise ValueError(f"{direction}: missing selection evidence")
        resets = [next(iter(run.results.values()))["initial_observation"][:262] for run in group if run.results]
        if resets and any(value != resets[0] for value in resets[1:]):
            raise ValueError(f"{direction}: the first 262 reset features changed across comparisons")

    directory = root / "report"
    directory.mkdir(exist_ok=True)
    for name, rows in zip(("checkpoints.csv", "comparison.csv", "training_updates.csv"),
                          _data_rows(runs, directory), strict=True):
        write_csv(directory / name, rows, ("direction", "map_seed", "variant", "trial", "hidden_width"))
    assets = ["checkpoints.csv", "comparison.csv", "training_updates.csv"]
    extras = ((selection_path, "選定記録"), (root / "lane_preflight.json", "走行レーンの実測"))
    extras += ((root / "seed_preview" / "index.html", "マップの一覧とコース図"),)
    links = [_asset(directory, directory / name, name) for name in assets]
    links.extend(_asset(directory, path, name) for path, name in extras if path.is_file())
    saved = sum(len(run.results) for run in runs)
    state = "全評価完了" if complete else "途中集計"
    conditions = table(("コース", "マップ・シード", "指定車線", "旋回半径", "旋回入口・出口", "経路終端"), [
        _cells("X-R 右折", "X / 0", "右端 (2)", "10.0 m", "45.00 m / 60.71 m", "95.71 m"),
        _cells("X-L 左折", "X / 5", "左端 (0)", "20.5 m", "45.00 m / 77.20 m", "112.20 m"),
    ])
    design = conditions + paragraph(
        "各距離は発進地点から指定車線の中心線に沿って計測。第7回の比較対象はSXS seed 1、lane 0、"
        "右折半径17 m、発進から旋回入口まで123.59 m。第8回ではマップ、右折の指定車線、旋回条件が変わるため、"
        "隠れ層幅の比較には同じXコースで学習した64幅の対照を使用。"
    ) + paragraph(
        "学習・評価の初速は30 km/h。学習seedと決定論的評価のseedは0。各条件は連続操舵・ペダルのPPOを"
        f"新規学習し、{CHECKPOINTS[0]:,}遷移ごとに保存した18の途中モデルと{FINAL_STEP:,}遷移の最終モデルを"
        "学習と同一のコースで1走行ずつ評価。入力は既存の262次元、5点追加では277次元。"
    ) + table(("PPO試験", "バッチサイズ", "各ロールアウトのエポック数", "学習率 (初期 → 最終)"), (
        _cells(trial, TRIALS[trial].batch_size, TRIALS[trial].n_epochs,
               f"{INITIAL_LEARNING_RATE:g} → {TRIALS[trial].final_learning_rate:g}") for trial in ("D", "A")
    )) + paragraph(
        "先読み点は指定車線の経路に沿った " + "・".join(map(str, POINT_DISTANCES_M)) + " m先。"
        "右折は発進地点から95.71 mで経路が終わるため、100 m点はリセット時点で無効。"
        "左折は112.20 m先まで経路があり、リセット時点で全5点が有効。"
    ) + paragraph(
        f"厳密成功はゴール到達、指定旋回通過、指定車線の維持、発進後の持続停止なしをすべて満たす走行。"
        f"持続停止は同じ区画で{STOP_SPEED_KMH:g} km/h未満が{STOP_SECONDS:g}秒以上続く状態。"
        "評価では交差点全体を旋回内の停止判定に使用。学習CSVのturn_stop_rateは指定旋回側の道路面で判定。"
    ) + paragraph(SELECTION_RULE, note=True)
    path = directory / "index.html"
    sections = section("results", "結果", _overview(groups, selection)) + section("conditions", "試験条件", design) + ''.join(
        section(direction, "X-R 右折" if direction == "X-R" else "X-L 左折",
                _direction_html(direction, group, directory, selection)) for direction, group in groups.items()
    ) + section("files", "集計ファイル", '<p>' + ' · '.join(links) + '</p>')
    _write_text(path, f'''<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>第8回 PPO 交差点の右折・左折</title><style>{CSS}</style>
<header><h1>第8回 PPO 交差点の右折・左折</h1>
<p class="summary">{state} · 評価 {saved}/{len(runs) * len(CHECKPOINTS)}件</p>
<nav><a href="#results">結果</a><a href="#conditions">試験条件</a><a href="#X-R">X-R 右折</a><a href="#X-L">X-L 左折</a><a href="#files">集計ファイル</a></nav>
</header><main>{sections}</main></html>''')
    _write_text(directory / "analysis.html", '''<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=index.html">
<title>第8回 PPO 交差点の右折・左折</title><a href="index.html">第8回 PPO 結果</a></html>''')
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--partial", action="store_true", help="report available training and evaluation results")
    action.add_argument("--select", action="store_true", help="record the selected trial after comparing A and D")
    parser.add_argument("--direction", choices=MAP_SEEDS, help="direction to use with --select")
    args = parser.parse_args()
    if args.direction and not args.select:
        parser.error("--direction requires --select")
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".report.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.select:
            _select_directions(root, [args.direction] if args.direction else list(MAP_SEEDS))
        else:
            print(_report(root, partial=args.partial))


if __name__ == "__main__":
    main()
