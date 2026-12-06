"""Compare the Round 9 Roach runs with and without the lateral-acceleration penalty."""

from __future__ import annotations

import argparse
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

from input_attribution.reporting import _write_text

from .report import CSS, escaped, paragraph, section, table
from .report_assets import PROJECT
from .round8_settings import CHECKPOINTS
from .round9_report import (
    DEFAULT_GIFS, DEFAULT_HTML as COMPARISON_HTML, DIRECTIONS, Evaluation, Run, _check_pair, _gif_figure,
    _input_description, _lane_input_details, _link, _load_run, _milestones, _values,
)
from .run_round9 import DEFAULT_OUTPUT as DEFAULT_BASELINE, NO_LATERAL_OUTPUT as DEFAULT_OUTPUT


DEFAULT_HTML = PROJECT / "docs/round9_no_lateral.html"
LABELS = ("あり（0.1）", "なし（0）")
POLICY_MEMBERS = ("policy.pth", "policy.optimizer.pth")
MOTION_FIELDS = ("requested_action", "x_m", "y_m", "speed_kmh")


def _entries(run: Run) -> tuple[int, int, int, int]:
    episodes = [evaluation.episode for evaluation in run.evaluations.values()]
    return (
        sum(episode["turn_enter_speed_kmh"] is not None for episode in episodes),
        sum(_milestones(evaluation)[0] == "車線維持" for evaluation in run.evaluations.values()),
        sum(episode["turn_pass"] for episode in episodes),
        sum(episode["success"] for episode in episodes),
    )


def _same_trace(before: Evaluation, after: Evaluation, fields: tuple[str, ...]) -> bool:
    if len(before.rows) != len(after.rows):
        return False
    return all(left[field] == right[field]
               for left, right in zip(before.rows, after.rows, strict=True) for field in fields)


def _trajectory_comparison(pairs: list[tuple[Run, Run]]) -> str:
    rows = []
    all_matched = True
    for before, after in pairs:
        steps = before.evaluations.keys() & after.evaluations.keys()
        same_motion = 0
        same_reward = 0
        for step in steps:
            old, new = before.evaluations[step], after.evaluations[step]
            if _same_trace(old, new, MOTION_FIELDS):
                same_motion += 1
                same_reward += _same_trace(old, new, ("reward_total",))
        penalty_cases = sum(
            any(row["reward_lateral_accel"] not in (None, 0.0) for row in evaluation.rows[1:])
            for evaluation in before.evaluations.values()
        )
        first, second = before.final, after.final
        all_matched &= (
            same_motion == len(CHECKPOINTS) and first is not None and second is not None
            and first.progress == second.progress and _milestones(first) == _milestones(second)
            and first.outcome == second.outcome
        )
        counts = (f"{same_motion}/{len(steps)}", f"{same_reward}/{len(steps)}") if steps else ("比較待ち", "比較待ち")
        rows.append(_values(DIRECTIONS[before.direction], *counts,
                            f"{penalty_cases}/{len(before.evaluations)}" if before.evaluations else None))

    result = ""
    if all_matched:
        result = paragraph("左右とも全19時点で操舵・ペダル指令、位置、速度が一致しました。最終モデルの車線内進捗、"
                           "旋回・ゴールの達成状況、終了理由も同じで、この比較では改善が見られませんでした。")
    about = ("同じ学習時点で操舵・ペダル指令、車両位置、速度を全ステップ照合し、"
             "そのうち各ステップの総報酬も一致した時点を数えました。")
    return result + paragraph(about, note=True) + table(
        ("コース", "同一走行／比較時点", "総報酬まで一致／比較時点", "元Roachで減点あり／全評価"), rows,
    )


def _policy_comparison(pairs: list[tuple[Run, Run]]) -> str:
    rows = []
    all_matched = True
    for before, after in pairs:
        steps = sorted(before.evaluations.keys() & after.evaluations.keys())
        same = []
        different = []
        for step in steps:
            name = f"{step:08d}.zip"
            left = before.directory / "checkpoints" / name
            right = after.directory / "checkpoints" / name
            with ZipFile(left) as old, ZipFile(right) as new:
                for member in POLICY_MEMBERS:
                    with old.open(member) as first, new.open(member) as second:
                        if file_digest(first, "sha256").digest() != file_digest(second, "sha256").digest():
                            different.append(step)
                            break
                else:
                    same.append(step)
        all_matched &= len(same) == len(CHECKPOINTS)
        rows.append(_values(DIRECTIONS[before.direction], f"{len(same)}/{len(steps)}" if steps else None,
                            f"{different[0]:,}" if different else "なし" if steps else None))
    about = "学習seed 0で、チェックポイントZIP内の方策とPPOのオプティマイザをハッシュで照合しました。"
    if all_matched:
        about += "両方向の全19時点で両方とも一致しました。"
    return paragraph(about, note=True) + table(("コース", "両方が一致した時点", "最初に差が出た学習遷移数"), rows)


def _final_rows(runs: list[Run], destination: Path) -> list[list[str]]:
    rows = []
    for run, label in zip(runs, LABELS * len(DIRECTIONS), strict=True):
        final = run.final
        columns = _values(DIRECTIONS[run.direction], label)
        if final is None:
            rows.append(columns + _values(*([None] * 9), ""))
            continue
        episode = final.episode
        columns += _values(
            f"{final.progress:.2f}", f"{episode['episode_time_s']:.1f}",
            f"{final.rows[1]['requested_action'][0]:+.3f}", f"{final.peak_speed:.2f}",
            *_milestones(final), final.outcome, f"{episode['reward_lateral_accel']:.3f}",
        )
        rows.append(columns + [_link(destination, final.filename, "評価JSON")])
    return rows


def _all_evaluations(pairs: list[tuple[Run, Run]], destination: Path) -> str:
    counts = []
    details = []
    for before, after in pairs:
        for run, label in zip((before, after), LABELS, strict=True):
            if not run.evaluations:
                continue
            best = max(run.evaluations.values(), key=lambda item: item.progress)
            counts.append(_values(
                DIRECTIONS[run.direction], label, f"{len(run.evaluations)}/{len(CHECKPOINTS)}",
                *_entries(run), f"{best.progress:.2f}", f"{best.result['x_timesteps']:,}",
            ))
        rows = []
        for step in CHECKPOINTS:
            old = before.evaluations.get(step)
            new = after.evaluations.get(step)
            if old is None and new is None:
                continue
            change = None if old is None or new is None else f"{new.progress - old.progress:+.2f}"
            rows.append(_values(f"{step:,}") + _checkpoint_cells(old, destination)
                        + _checkpoint_cells(new, destination) + _values(change))
        heading = escaped(DIRECTIONS[before.direction])
        matched = len(before.evaluations.keys() & after.evaluations.keys())
        details.append(
            f"<details><summary>{heading}の学習経過（同じ遷移数で {matched}/{len(CHECKPOINTS)} 時点）</summary>"
            + table(("学習遷移数", "ありの進捗 (m)", "ありの終了理由", "なしの進捗 (m)",
                     "なしの終了理由", "進捗の差 (m)"), rows)
            + "</details>"
        )
    return table(("コース", "横加速度ペナルティ", "評価数", "旋回進入", "車線維持で進入", "旋回通過",
                  "ゴール", "最長の車線内進捗 (m)", "最長時の学習遷移数"), counts) + "".join(details)


def _checkpoint_cells(evaluation: Evaluation | None, destination: Path) -> list[str]:
    if evaluation is None:
        return _values(None, None)
    return [_link(destination, evaluation.filename, f"{evaluation.progress:.2f}"), escaped(evaluation.outcome)]


def build_report(baseline: Path, output: Path, destination: Path, *, partial: bool = False) -> None:
    pairs = [(_load_run(baseline, "roach", direction), _load_run(output, "roach", direction, no_lateral=True))
             for direction in DIRECTIONS]
    for before, after in pairs:
        _check_pair(before, after)
    runs = [run for pair in pairs for run in pair]
    if not partial and any(run.summary.get("status") != "success" or len(run.evaluations) != len(CHECKPOINTS)
                           for run in runs):
        raise ValueError("Full training and evaluation records are required for both directions and both weights")
    comparisons = []
    galleries = []
    for before, after in pairs:
        heading = DIRECTIONS[before.direction]
        galleries.append(f'<h3>{escaped(heading)}</h3><div class="media-grid">' + "".join(
            _gif_figure(run, f"横加速度ペナルティ{label}") for run, label in zip((before, after), LABELS, strict=True)
        ) + "</div>")
        if before.final is not None and after.final is not None:
            change = after.final.progress - before.final.progress
            comparisons.append(paragraph(f"{heading}の最終モデルは、車線内進捗が"
                                         f" {before.final.progress:.2f} m → {after.final.progress:.2f} m"
                                         f"（{change:+.2f} m）。"
                                         f"終了理由は{before.final.outcome} → {after.final.outcome}でした。"))

    final = table(("コース", "横加速度ペナルティ", "車線内進捗 (m)", "走行時間 (秒)", "初回操舵",
                   "最高速度 (km/h)", "旋回進入", "旋回通過", "ゴール", "終了理由", "横加速度の報酬合計",
                   "記録"), _final_rows(runs, destination))
    navigation = (
        _link(destination, destination.with_name(COMPARISON_HTML.name), "全条件の比較結果"),
        _link(destination, destination.with_name(DEFAULT_GIFS.name), "全条件の走行GIF"),
    )
    links = " · ".join(filter(None, navigation))
    settings = []
    for pair in pairs:
        for run, label in zip(pair, LABELS, strict=True):
            if run.config:
                settings.append(_values(DIRECTIONS[run.direction], label) + [
                    _link(destination, run.directory / "effective_config.json", "実効設定"),
                    _link(destination, run.directory / "training_summary.json", "学習記録"),
                    _link(destination, run.directory / "training_episodes.csv", "学習エピソードCSV"),
                ])
    page = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Round 9 追加比較 | 横加速度ペナルティ</title>
<style>
{CSS}
details {{ margin: .75rem 0; }}
summary {{ cursor: pointer; font-weight: 600; }}
</style>
</head>
<body>
<header><h1>Round 9 追加比較　横加速度ペナルティ</h1>
<p>Roachの速度報酬で、横加速度ペナルティの係数 0.1 と 0 を比較します。</p>
{paragraph(_input_description(runs), note=True)}
{paragraph("途中経過") if partial else ""}
<nav><a href="#gif">最終モデルの走行GIF</a> · <a href="#steps">全評価時点</a>{f" · {links}" if links else ""}</nav>
</header>
<main>
{section("final", "比較結果", _trajectory_comparison(pairs) + "<h3>最終モデルの評価</h3>"
         + "".join(comparisons) + final
         + paragraph("車線内進捗は発進地点から最初に指定車線を外れるまでの最大距離。初回操舵の正は左、負は右です。",
                     note=True))}
{section("gif", "最終モデルの走行GIF", "".join(galleries))}
{section("steps", "全評価時点", _all_evaluations(pairs, destination)
         + "<h3>チェックポイントの照合</h3>" + _policy_comparison(pairs))}
<details><summary>比較条件</summary>
<p>Round 8は右折と左折で各5構成、計10本です。元のRound 9は幅256・経路5点の選定構成（右折D・左折A）で、
各方向につき従来の速度報酬とRoachの速度報酬の2種類、計4本を比較しました。今回の追加後は各方向3種類、
計6本です。Round 8のその他の構成は今回の条件では未検証です。</p>
<p>双方とも初速0 km/h、道路制限60 km/h、車両最高80 km/h、Roachの速度報酬の重み0.1、
目標速度の計算に使う横加速度基準0.8 m/s²です。各方向の学習seedは0で同じ初期方策から新規に
60万遷移を指定し、実際は622,592遷移です。各時点で同じ固定コースを決定論的に1走行しました。</p>
{_lane_input_details(runs)}
{table(("コース", "横加速度ペナルティ", "実効設定", "学習記録", "学習エピソード"), settings)}
</details>
</main>
</body>
</html>
"""
    _write_text(destination, page)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--partial", action="store_true", help="Generate an explicitly incomplete comparison")
    args = parser.parse_args()
    build_report(args.baseline_root.resolve(), args.output_root.resolve(), args.html.resolve(), partial=args.partial)


if __name__ == "__main__":
    main()
