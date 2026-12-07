"""Compare Round 10 target-route progress with the saved Round 9 Roach runs."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from itertools import takewhile
import math
from pathlib import Path
from typing import NamedTuple

from input_attribution.reporting import _write_text

from .report import CSS, escaped, paragraph, section, table
from .report_assets import PROJECT, read_csv
from .round8_settings import CHECKPOINTS, REQUESTED_TIMESTEPS
from .round9_report import (
    DIRECTIONS, Evaluation, Run, _check_pair, _gif_figure, _link, _load_run, _number, _page_link, _values,
)
from .run_round10 import NO_ARRIVAL_REWARD_OUTPUT as NEW_ORIGINAL
from .run_round10_lookahead import NO_ARRIVAL_REWARD_OUTPUT as NEW_LOOKAHEAD
from .run_round10_matrix import NO_ARRIVAL_REWARD_OUTPUT as NEW_MATRIX
from .telemetry import STOP_SECONDS, STOP_SPEED_KMH, _turn_crossing


DEFAULT_BASELINE = PROJECT / "outputs/ppo_round9_280"
DEFAULT_OUTPUT = PROJECT / "outputs/ppo_round10"
DEFAULT_HTML = PROJECT / "docs/round10_report.html"
DEFAULT_GIFS = PROJECT / "docs/round10_gifs.html"
EXPLANATION = PROJECT / "docs/round10_progress_reward.html"
RECOVERY = PROJECT / "docs/round10_recovery.html"
LABELS = ("Round 9", "Round 10")
PROGRESS_MODES = ("current_lane", "target_route")


def _require_archived_output_roots(*roots: Path) -> None:
    new_roots = [path.resolve() for path in (NEW_ORIGINAL, NEW_MATRIX, NEW_LOOKAHEAD)]
    for root in roots:
        resolved = root.resolve()
        if any(resolved.is_relative_to(path) for path in new_roots):
            raise ValueError(f"{root}: 旧Round 10レポートには到着報酬ありの出力を指定してください")


def _require_archived_arrival_reward(path: Path, settings: dict) -> None:
    if settings.get("arrival_reward_enabled", True) is not True:
        raise ValueError(f"{path}: 旧Round 10レポートには到着報酬ありの記録を指定してください")


def _comparison_config(run: Run, expected_mode: str) -> Run:
    if not run.config:
        return run
    environment = run.config["environment"]
    _require_archived_arrival_reward(run.directory / "effective_config.json", environment)
    if (environment.get("progress_reward_mode", "current_lane") != expected_mode
            or environment["observation_space"]["shape"] != [280]
            or environment.get("start_lane_observation") is not True):
        raise ValueError(f"{run.directory}: 進捗報酬方式または280次元入力が設定と一致しません")
    for evaluation in run.evaluations.values():
        _require_archived_arrival_reward(evaluation.filename, evaluation.result)
        if evaluation.result.get("progress_reward_mode", "current_lane") != expected_mode:
            raise ValueError(f"{evaluation.filename}: 評価の進捗報酬方式が学習時と異なります")
        if expected_mode == "target_route" and any(
            row.get("progress_reward_details", {}).get("weighted_reward") != row["reward_progress"]
            for row in evaluation.rows[1:]
        ):
            raise ValueError(f"{evaluation.filename}: 参照経路を使った進捗報酬の内訳が一致しません")
    shared = {key: value for key, value in environment.items() if key != "progress_reward_mode"}
    return replace(run, config={**run.config, "environment": shared})


def _entry_row(evaluation: Evaluation) -> dict | None:
    return next((now for previous, now in zip(evaluation.rows, evaluation.rows[1:])
                 if previous["turn_phase"] == "before" and now["turn_footprint"]), None)


def _entry_speeds(evaluation: Evaluation) -> tuple[float | None, float | None]:
    if (row := _entry_row(evaluation)) is None:
        return None, None
    desired_mps = row["speed_reward_details"]["desired_speed_mps"]
    return row["speed_kmh"], None if desired_mps is None else desired_mps * 3.6


class Outcome(NamedTuple):
    entry: bool
    in_lane_entry: bool
    passage: bool
    in_lane_passage: bool
    goal: bool
    stop: bool
    timeout: bool
    stopped_until_timeout: bool


def _outcome_flags(evaluation: Evaluation) -> Outcome:
    lane_rows = list(takewhile(lambda row: row["in_target_lane"], evaluation.rows))
    lane_entry, lane_passage = _turn_crossing(lane_rows)
    episode = evaluation.episode
    return Outcome(_entry_row(evaluation) is not None, lane_entry is not None, episode["turn_pass"],
                   lane_passage is not None, episode["success"], bool(episode["stops"]), episode["timeout"],
                   episode["stopped_until_timeout"])


METRIC_HEADINGS = ("進入", "車線維持で進入", "通過", "車線維持で通過", "ゴール", "持続停止", "時間切れ", "停止したまま時間切れ")


def _final_comparison(pairs: list[tuple[Run, Run]], destination: Path) -> str:
    comparisons = []
    rows = []
    for before, after in pairs:
        direction = DIRECTIONS[before.direction]
        if before.final is not None and after.final is not None:
            delta = after.final.progress - before.final.progress
            comparisons.append(paragraph(
                f"{direction}の車線内進捗は {before.final.progress:.2f} → {after.final.progress:.2f} m"
                f"（{delta:+.2f} m）。終了は {before.final.outcome} → {after.final.outcome} でした。"
            ))
        for run, label in zip((before, after), LABELS, strict=True):
            prefix = _values(direction, label)
            if (evaluation := run.final) is None:
                rows.append(prefix + _values(*([None] * 8)) + [""])
                continue
            actual, desired = _entry_speeds(evaluation)
            flags = _outcome_flags(evaluation)
            rows.append(prefix + _values(
                _number(evaluation.progress), "車線維持" if flags.in_lane_entry else _mark(flags.entry),
                "車線維持" if flags.in_lane_passage else _mark(flags.passage), _mark(flags.goal),
                _number(actual), _number(desired), _mark(flags.stop), evaluation.outcome,
            ) + [_link(destination, evaluation.filename, "評価JSON")])
    return (
        "".join(comparisons)
        + table(("コース", "条件", "車線内進捗 (m)", "旋回進入", "通過", "ゴール", "進入時の実車速 (km/h)",
                 "進入時のRoach目標 (km/h)", "持続停止", "終了理由", "記録"), rows)
        + paragraph("入口速度は最初に対象の旋回区間へ入ったステップの値です。"
                    "車線内進捗は出発から最初の指定車線逸脱までの最大進捗を指します。"
                    "「—」は未達・該当なしを示します。", note=True)
    )


def _checkpoint_comparison(pairs: list[tuple[Run, Run]], destination: Path) -> str:
    counts = []
    details = []
    for pair in pairs:
        before, after = pair
        direction = DIRECTIONS[before.direction]
        matched = sorted(before.evaluations.keys() & after.evaluations.keys())
        if matched:
            for run, label in zip(pair, LABELS, strict=True):
                evaluations = [run.evaluations[step] for step in matched]
                flags = zip(*map(_outcome_flags, evaluations), strict=True)
                highest = max(evaluations, key=lambda evaluation: evaluation.progress)
                counts.append(_values(direction, label, f"{len(matched)}/{len(CHECKPOINTS)}", *(
                    f"{sum(metric)}/{len(matched)}" for metric in flags
                ), _number(highest.progress), f"{highest.result['x_timesteps']:,}"))
        rows = []
        for step in sorted(before.evaluations.keys() | after.evaluations.keys()):
            for run, label in zip(pair, LABELS, strict=True):
                prefix = _values(f"{step:,}", label)
                evaluation = run.evaluations.get(step)
                if evaluation is None:
                    rows.append(prefix + _values(*([None] * 9)) + [""])
                    continue
                actual, desired = _entry_speeds(evaluation)
                flags = _outcome_flags(evaluation)
                rows.append(prefix + _values(
                    _number(evaluation.progress), *(_mark(flag) for flag in flags[:6]),
                    f"{_number(actual)} / {_number(desired)}", evaluation.outcome,
                ) + [_link(destination, evaluation.filename, "JSON")])
        details.append(f"<details><summary>{escaped(direction)}の各時点</summary>" + table(
            ("学習遷移数", "条件", "車線内進捗 (m)", *METRIC_HEADINGS[:6], "実車速 / 目標 (km/h)", "終了理由", "記録"),
            rows,
        ) + "</details>")
    about = (f"集計対象は同じ学習遷移数で両条件の評価が揃った時点です。各時点の決定論的評価は固定コースで1走行です。"
             f"持続停止は速度{STOP_SPEED_KMH:g} km/h未満が{STOP_SECONDS:g}秒以上続いた走行で、発進前の停止も含みます。")
    return table(("コース", "条件", "対応時点", *METRIC_HEADINGS, "最長の車線内進捗 (m)", "最長時の学習遷移数"), counts) + (
        paragraph(about, note=True) + "".join(details)
    )


def _mark(flag: bool) -> str:
    return "あり" if flag else "—"


def _adoption(pairs: list[tuple[Run, Run]], complete: bool) -> str:
    if not complete:
        return ""
    baseline, candidate = zip(*pairs, strict=True)
    old_outcomes = [_outcome_flags(run.final) for run in baseline]
    new_outcomes = [_outcome_flags(run.final) for run in candidate]
    old_passes = sum(outcome.in_lane_passage for outcome in old_outcomes)
    new_passes = sum(outcome.in_lane_passage for outcome in new_outcomes)
    old_goals = sum(outcome.goal for outcome in old_outcomes)
    new_goals = sum(outcome.goal for outcome in new_outcomes)
    denominator = len(pairs)
    if new_passes == denominator and new_goals == denominator and old_passes < denominator:
        decision = "会社PCでの採用候補はRound 10です。"
    else:
        decision = "今回の評価に基づく会社PCでの標準採用は保留です。"
    evidence = (f"最終モデルの車線維持での旋回通過は {old_passes}/{denominator} → {new_passes}/{denominator}、"
                f"ゴールは {old_goals}/{denominator} → {new_goals}/{denominator} でした。")
    scope = "各条件・各方向の学習seedは0で、19時点は同じ学習のチェックポイントです。"
    return paragraph(decision + evidence + scope)


def _settings(pairs: list[tuple[Run, Run]], destination: Path) -> str:
    rows = []
    for pair in pairs:
        for run, label, mode in zip(pair, LABELS, ("走行中の車線基準", "指定の参照経路基準"), strict=True):
            if not run.config:
                continue
            steps = run.summary.get("actual_stage_timesteps")
            ppo = run.config["ppo"]
            rows.append(_values(
                DIRECTIONS[run.direction], label, mode, run.config["trial"], ppo["num_envs"], ppo["n_steps"],
                f"{steps:,}" if steps is not None else None,
            ) + [_link(destination, run.directory / "effective_config.json", "実効設定"),
                 _link(destination, run.directory / "training_summary.json", "学習記録")])
    return table(("コース", "条件", "進捗報酬", "PPO試行", "並列環境", "環境ごとの収集長", "実学習遷移数",
                  "設定", "記録"), rows) + paragraph(
        f"各条件で{REQUESTED_TIMESTEPS:,}遷移を指定し、新規初期化から学習しました。"
        "280次元入力、初速0 km/h、道路の制限速度60 km/h、車両最高速度80 km/h、"
        "Roach速度報酬重み0.1、横加速度ペナルティ重み0.1です。", note=True,
    )


def _progress_rewards(pairs: list[tuple[Run, Run]]) -> str:
    rows = []
    for pair in pairs:
        for run, label in zip(pair, LABELS, strict=True):
            if (evaluation := run.final) is None:
                continue
            outside = [row for row in evaluation.rows[1:] if not row["in_target_lane"]]
            rows.append(_values(
                DIRECTIONS[run.direction], label, len(outside),
                _number(math.fsum(row["reward_progress"] for row in outside)),
                _number(evaluation.episode["reward_progress"]),
            ))
    return table(("コース", "条件", "指定車線外のステップ数", "指定車線外での進捗報酬", "進捗報酬の合計"), rows)


def _training_outcomes(pairs: list[tuple[Run, Run]], destination: Path) -> str:
    rows = []
    for pair in pairs:
        for run, label in zip(pair, LABELS, strict=True):
            prefix = _values(DIRECTIONS[run.direction], label)
            path = run.directory / "training_episodes.csv"
            if run.summary.get("status") != "success" or not path.is_file():
                rows.append(prefix + _values(None, None, None, None, None) + [""])
                continue
            counts = Counter(row["termination_reason"] for row in read_csv(path))
            total = counts.total()
            goals, departures, timeouts = (counts[key] for key in ("success", "out_of_road", "max_step_truncation"))
            values = (total, goals, departures, timeouts, total - goals - departures - timeouts)
            rows.append(prefix + _values(*(f"{value:,}" for value in values)) + [_link(destination, path, "学習CSV")])
    return paragraph("PPOが探索しながらデータを集める間に終了したエピソードの集計です。", note=True) + table(
        ("コース", "条件", "終了エピソード", "ゴール", "道路逸脱", "時間切れ", "その他", "記録"), rows,
    )


def _page(title: str, navigation: str, body: str, status: str = "") -> str:
    return f"""<!doctype html>
<html lang="ja"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escaped(title)}</title>
<style>{CSS}
.media-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
details {{ margin: .75rem 0; }}
details .table-wrap {{ margin-top: .5rem; }}
summary {{ cursor: pointer; font-weight: 600; }}
@media (max-width: 680px) {{ .media-grid {{ grid-template-columns: 1fr; }} }}
</style>
</head><body>
<header><h1>{escaped(title)}</h1>{status}<nav>{navigation}</nav></header>
<main>{body}</main>
</body></html>
"""


def build_report(baseline: Path, output: Path, destination: Path, gifs: Path, *, partial: bool = False) -> None:
    _require_archived_output_roots(baseline, output)
    pairs = [(_load_run(baseline, "roach", direction), _load_run(output, "roach", direction)) for direction in DIRECTIONS]
    for pair in pairs:
        _check_pair(*(_comparison_config(run, mode) for run, mode in zip(pair, PROGRESS_MODES, strict=True)))
    runs = [run for pair in pairs for run in pair]
    complete = all(run.summary.get("status") == "success" and len(run.evaluations) == len(CHECKPOINTS) for run in runs)
    if not complete and not partial:
        raise ValueError("左右のRound 9・Round 10の学習記録、全19時点の評価、最終GIFが必要です")
    panels = []
    for pair in pairs:
        figures = "".join(_gif_figure(run, label) for run, label in zip(pair, LABELS, strict=True))
        panels.append(section(pair[0].direction.lower(), DIRECTIONS[pair[0].direction],
                              f'<div class="media-grid">{figures}</div>'))
    gallery_page = _page("Round 10　最終モデルの走行GIF", _page_link(gifs, destination, "比較結果に戻る"),
                         "".join(panels), paragraph("左右それぞれで、Round 9とRound 10の最終評価を表示します。"))

    matched = sum(len(before.evaluations.keys() & after.evaluations.keys()) for before, after in pairs)
    prefix = "途中経過 · " if not complete else ""
    status = paragraph(f"{prefix}同じ学習遷移数で {matched}/{len(CHECKPOINTS) * len(pairs)} 組の評価", note=True)
    navigation = " ".join(filter(None, (
        _page_link(destination, gifs, "走行GIFを並べて見る"),
        _link(destination, EXPLANATION, "進捗報酬の変更内容"),
        _link(destination, RECOVERY, "追加調査｜横ずれ後の停止と復帰"),
    )))
    final = _adoption(pairs, complete) + _final_comparison(pairs, destination)
    body = section("final", "最終モデルの評価", final)
    body += section("checkpoints", "全学習時点の比較", _checkpoint_comparison(pairs, destination))
    body += section("training", "学習中の探索での終了理由", _training_outcomes(pairs, destination))
    body += "<details><summary>最終評価の進捗報酬</summary>" + _progress_rewards(pairs) + "</details>"
    body += "<details><summary>実行時の設定</summary>" + _settings(pairs, destination) + "</details>"
    _write_text(gifs, gallery_page)
    _write_text(destination, _page("Round 10　進捗報酬の比較", navigation, body, status))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--gifs", type=Path, default=DEFAULT_GIFS)
    parser.add_argument("--partial", action="store_true", help="Write an explicitly incomplete report")
    args = parser.parse_args()
    build_report(args.baseline_root.resolve(), args.output_root.resolve(), args.html.resolve(), args.gifs.resolve(),
                 partial=args.partial)


if __name__ == "__main__":
    main()
