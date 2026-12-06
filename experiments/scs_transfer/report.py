"""Build the offline GIF gallery and analysis HTML from saved experiment outputs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import gzip
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import shlex
from urllib.parse import unquote, urljoin, urlsplit

from input_attribution.reporting import _image_link, _media_grid, _safe_relative, _write_text

from .report_assets import (
    C_IDS, MODEL_IDS, REWARD_TERMS, SCS_SEEDS, SEEN_SEEDS, TOP_METRICS,
    action_mode, archive_profile, build_plots, case_id, copy_audits, delta_table, display_path,
    evaluation_results, expected_cases,
    is_rate, metrics, number, phase_comparisons, rate_groups, read_csv, read_json,
    stored_config, sxs_setting, training_termination_counts, write_report_csvs,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "scs_transfer"
REPORT = "report/analysis.html"
GALLERY = "report/gifs.html"
WALKTHROUGH = "report/driving_walkthrough.html"
WEIGHT_COMPARISON = "report/weight_comparison.html"
ACTION_COMPARISON = "report/action_comparison.html"
STATUS = {"running": "学習中", "success": "完了", "interrupted": "中断", "failed": "エラー"}
CLASSIFICATION = {"seen": "学習済み", "unseen": "未学習", "held_out": "未学習", "sxs": "同一SXS"}
REASONS = {
    "arrive_dest": "ゴール到達", "out_of_road": "道路逸脱", "max_step": "時間切れ",
    "wrong_lane_arrival": "指定車線外で到着", "start_lane_departure": "指定車線逸脱",
    "crash_vehicle": "車両衝突", "crash_object": "障害物衝突",
    "crash_human": "歩行者衝突", "crash_building": "建物衝突", "crash_sidewalk": "歩道衝突",
    "timeout": "時間切れ", "time_limit": "時間切れ", "max_step_truncation": "時間切れ",
}
PHASES = {
    "start": "スタート直後", "approach": "進入前", "turn": "旋回中",
    "pre_stop": "停止直前", "stopped": "停止中", "after": "旋回通過後",
}
REGION_LABELS = {
    "initial": "初期位置", "before": "旋回進入前", "turn": "旋回内",
    "after": "旋回通過後", "outside": "経路道路外",
}
METRIC_LABELS = {
    "success_rate": "ゴール到達率", "turn_pass_rate": "旋回通過率",
    "turn_stop_rate": "旋回内停止率", "lane_departure_rate": "指定車線逸脱率",
    "time_in_target_lane_ratio": "指定車線内の時間比率", "mean_total_reward": "平均総報酬",
    "strict_success_rate": "指定車線維持・停止なしでの到達率", "timeout_rate": "時間切れ率",
    "out_of_road_rate": "道路逸脱率", "crash_rate": "衝突率",
    "mean_goal_time_s": "到達時間 [s]", "lateral_offset_rmse_m": "横偏差RMSE [m]",
    "turn_enter_speed_kmh": "旋回進入速度 [km/h]", "turn_min_speed_kmh": "旋回最低速度 [km/h]",
    "turn_mean_speed_kmh": "旋回平均速度 [km/h]", "turn_exit_speed_kmh": "旋回出口速度 [km/h]",
    "required_lateral_accel_exceedance_rate": "必要横加速度 0.8 m/s² 超過率",
    "prediction_error_mean_m": "先読み誤差平均 [m]",
    "approach_speed_delta_kmh": "進入前10 mでの速度変化 [km/h]",
    "recovery_speed_delta_kmh": "旋回通過後10 mでの速度変化 [km/h]",
}
TERM_LABELS = {
    "progress": "進捗", "speed": "速度", "lateral_accel": "横加速度", "prediction": "先読み",
    "terminal": "終端", "total": "総報酬",
}
CSS = """
:root { color-scheme: light; font-family: Inter, "Noto Sans CJK JP", system-ui, sans-serif;
  background: #f3f6f7; color: #1b2c38; --line:#d7e2e5; --accent:#075a63; --muted:#475e69; }
* { box-sizing: border-box; }
body { max-width: 1480px; margin: auto; padding: 0 clamp(14px, 3vw, 44px) 4rem; line-height: 1.65; }
header { padding: clamp(1.3rem, 3vw, 2.75rem) 0 0.8rem; }
nav { display: flex; flex-wrap:wrap; gap: .25rem 1.25rem; font-size: .95rem; }
h1, h2, h3, h4 { line-height: 1.35; }
h1 { font-size: clamp(1.75rem, 4vw, 2.75rem); margin: .45rem 0; letter-spacing: -.025em; }
h2 { font-size: clamp(1.3rem, 2.6vw, 1.75rem); padding: 0 0 .4rem; border-bottom: 1px solid var(--line); }
h3 { margin-bottom: .5rem; } h4 { margin: 0 0 .65rem; }
section { margin: 2rem 0; scroll-margin-top: 1rem; } p { margin: .55rem 0 .95rem; }
a { color: var(--accent); text-underline-offset: .16em; }
.summary { padding: .65rem 1rem; border: 1px solid var(--line); border-left: 4px solid var(--accent);
  background:#e8f2f2; font-weight: 600; margin: .8rem 0; }
.missing { padding: .7rem; background: #f3f6f7; color: var(--muted); border-radius: .2rem; }
.note { font-size: .94rem; color: var(--muted); }
.table-wrap, .gallery-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; background: white; }
th, td { text-align: left; vertical-align: top; border: 1px solid var(--line); padding: .42rem .55rem; }
th { background: #e9f0f2; white-space: nowrap; } td { white-space: nowrap; }
figure, .case { margin: 0; min-width: 0; border: 1px solid var(--line);
  background: white; padding: .75rem; border-radius: .45rem; }
figure img, .case img { display: block; width: 100%; height: auto; }
figcaption { color: var(--muted); padding-top: .4rem; font-size: .93rem; }
.media-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 27rem), 1fr));
  gap: .8rem; align-items: start; }
.gallery-grid { display: grid; grid-template-columns: repeat(var(--columns, 2), minmax(270px, 1fr));
  gap: .65rem; padding-bottom: .4rem; align-items: start; }
.gallery-wrap:focus-visible { outline: 2px solid var(--accent); outline-offset: .2rem; }
.case header { padding: 0; }
.case dl { display: grid; grid-template-columns: minmax(6.6rem, auto) minmax(0, 1fr);
  gap: .15rem .45rem; font-variant-numeric: tabular-nums; font-size: .86rem; margin: .75rem 0; }
.case dt { color: var(--muted); } .case dd { margin: 0; overflow-wrap: anywhere; }
.case summary { cursor: pointer; margin: .45rem 0; color: var(--accent); }
.case .media-grid { grid-template-columns: 1fr; }
.details-grid { display: grid; gap: .5rem; }
.audit { max-width: 76rem; }
.audit td { white-space: normal; }
pre { background: white; border: 1px solid var(--line); border-radius: .35rem; padding: .8rem; overflow-x: auto; }
code { overflow-wrap: anywhere; }
.flow { display:flex; flex-wrap:wrap; align-items:center; gap: .5rem; padding: 0; list-style: none; }
.flow li { border: 1px solid var(--line); padding: .52rem .7rem; border-radius: .32rem; background: white; }
.flow .arrow { border: 0; background: transparent; padding: 0; }
@media (max-width: 620px) {
  .sxs-grid { grid-template-columns: repeat(var(--columns, 2), minmax(245px, 1fr)); }
  .case { padding: .55rem; } th, td { padding: .38rem; }
}
"""


def escaped(value) -> str:
    return html.escape(str(value), quote=True)


def fmt(value, *, metric: str = "", sign: bool = False) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return "あり" if value else "なし"
    numeric = number(value)
    if numeric is not None:
        if metric and is_rate(metric):
            return format(numeric * 100, "+.1f" if sign else ".1f") + "%"
        if numeric.is_integer() and abs(numeric) >= 1000 and not sign:
            return f"{numeric:,.0f}"
        return format(numeric, "+.3g" if sign else ".4g")
    if isinstance(value, (tuple, list)):
        return "・".join(str(item) for item in value)
    return str(value)


def local_path(root: Path, value) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return None
    path = root / path
    return path if _safe_relative(path, root) is not None and path.is_file() else None


def link(path: Path | None, root: Path, label: str) -> str:
    if path is None or not path.is_file():
        return escaped(label)
    relative = _safe_relative(path, root)
    if relative is None:
        return escaped(label)
    return f'<a href="{escaped(relative)}">{escaped(label)}</a>'


def paragraph(content: str, *, note: bool = False) -> str:
    css_class = ' class="note"' if note else ""
    return f"<p{css_class}>{escaped(content)}</p>"


def table(headers, rows) -> str:
    rows = list(rows)
    if not rows:
        return '<p class="missing">集計に必要な結果を取得待ち</p>'
    head = "".join(f'<th scope="col">{escaped(label)}</th>' for label in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def section(identifier: str, heading: str, content: str) -> str:
    return f'<section id="{identifier}"><h2>{escaped(heading)}</h2>{content}</section>'


def page(
    root: Path, title: str, current: str, sections: str, progress: str,
    navigation: tuple[tuple[str, str], ...],
) -> str:
    opposite = (GALLERY, "走行GIF比較") if current == REPORT else (REPORT, "分析レポート")
    related = [(href, label) for href, label in (
        (WALKTHROUGH, "走行を追う解説"), (WEIGHT_COMPARISON, "先読み重みの比較"),
        (ACTION_COMPARISON, "離散行動と連続行動の比較"),
    ) if local_path(root, href)]
    top_links = (opposite, *related, *((f"{current}#{anchor}", label) for anchor, label in navigation))
    nav = "".join(f'<a href="{href}">{escaped(label)}</a>' for href, label in top_links)
    return f"""<!doctype html>
<html lang="ja"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<base href="../">
<title>{escaped(title)}</title>
<style>{CSS}</style>
</head><body>
<header><h1>{escaped(title)}</h1><nav aria-label="ページ内と関連ページ">{nav}</nav></header>
<main><p class="summary">{escaped(progress)}</p>{sections}</main>
</body></html>
"""


def case_caption(case: dict) -> str:
    return (
        f"{case['experiment_id']} · {case['map']} シード {case['map_seed']} · "
        f"評価 {case['evaluation_initial_speed_kmh']} km/h"
    )


def result_caption(representative: dict) -> str:
    episode = representative.get("episode")
    reason = representative.get("termination_reason")
    flags = []
    if representative.get("turn_stop"):
        flags.append("旋回区間内で停止")
    if representative.get("lane_departure"):
        flags.append("指定車線逸脱")
    return f"走行 {fmt(episode)} · {REASONS.get(reason, fmt(reason))}" + "".join(f" · {flag}" for flag in flags)


def card(root: Path, specification: dict, result: dict | None, *, anchor: bool) -> str:
    identifier = specification["case_id"]
    element_id = f' id="{escaped(identifier)}"' if anchor else ""
    title = case_caption(specification)
    media_link = _usable_gif(root, result) if result is not None else None
    media_attr = f' data-representative-gif="{escaped(media_link)}"' if media_link else ""
    header = (
        f'<article class="case" data-case-id="{escaped(identifier)}"{element_id}{media_attr}>'
        f"<header><h4>{escaped(title)}</h4></header>"
    )
    if result is None:
        return header + '<p class="missing">評価結果の取得待ち</p></article>'
    gif_path = local_path(root, result.get("gif"))
    representatives = result.get("representatives") or [result]
    primary = representatives[0]
    pretraining_seeds = result.get("pretraining_map_seeds")
    if pretraining_seeds is None and (result["pretrained"] or result["experiment_id"] == "P"):
        pretraining_seeds = SEEN_SEEDS
    rows = [
        ("評価マップ", f"{result['map']} / {result['map_seed']}"),
        ("評価道路の分類", CLASSIFICATION.get(result["classification"], result["classification"])),
        ("学習マップ・シード", f"{result['training_map']} / {fmt(result['training_map_seeds'])}"),
        ("SCS事前学習シード", fmt(pretraining_seeds) if pretraining_seeds else "なし"),
        ("学習時 / 評価時初速", f"{fmt(result['training_initial_speed_kmh'])} / {fmt(result['evaluation_initial_speed_kmh'])} km/h"),
        ("モデル", link(local_path(root, result.get("checkpoint")), root, str(result.get("checkpoint") or "—"))),
        ("SCS / SXS遷移数", f"{fmt(result['scs_timesteps'])} / {fmt(result['sxs_timesteps'])}"),
        ("ゴール到達", fmt(result.get("success_rate"), metric="success_rate")),
        ("旋回区間内停止", fmt(primary.get("turn_stop"))),
        ("指定車線逸脱", fmt(primary.get("lane_departure"))),
        ("終了理由", REASONS.get(primary.get("termination_reason"), fmt(primary.get("termination_reason")))),
        ("代表走行の総報酬", fmt(primary.get("total_reward"))),
    ]
    metadata = "".join(
        f"<dt>{escaped(key)}</dt><dd>{value if key == 'モデル' else escaped(value)}</dd>" for key, value in rows
    )
    markup = header + _image_link(gif_path, root, alt=title + "の走行GIF") + "<dl>" + metadata + "</dl>"
    for index, representative in enumerate(representatives):
        if index:
            image = local_path(root, representative.get("gif"))
            markup += _image_link(image, root, alt=f"{title} · 走行 {representative.get('episode')} GIF")
        plots = [
            (local_path(root, representative.get(key)), caption)
            for key, caption in (("trajectory_plot", "道路と走行軌跡"), ("timeseries_plot", "時系列と各報酬項"))
            if local_path(root, representative.get(key))
        ]
        if plots:
            markup += (
                f'<details><summary>{escaped(result_caption(representative))} · グラフ</summary>'
                + _media_grid(plots, root) + "</details>"
            )
    trace = link(local_path(root, result.get("step_trace")), root, "圧縮時系列")
    evaluation = link(local_path(root, f"evaluation/{identifier}/result.json"), root, "条件別評価JSON")
    markup += f'<p class="note">{trace} · {evaluation}</p>'
    return markup + "</article>"


def gallery_grid(cards: list[str], *, columns: int, sxs: bool = False) -> str:
    cls = "gallery-grid sxs-grid" if sxs else "gallery-grid"
    return (
        f'<div class="gallery-wrap" tabindex="0" aria-label="走行結果の横並び比較">'
        f'<div class="{cls}" style="--columns:{columns}">' + "".join(cards) + "</div></div>"
    )


def _checkpoint_pair_id(row: dict) -> str:
    return f"pair-{row['before_case_id']}-{row['after_case_id']}"


def _checkpoint_outcome(row: dict, stage: str) -> str:
    passed = row[f"{stage}_turn_pass"].casefold() == "true"
    entered = row[f"{stage}_entered_turn"].casefold() == "true"
    reason = row[f"{stage}_termination_reason"]
    movement = "旋回通過" if passed else "旋回進入後に未通過" if entered else "旋回進入なし"
    details = [movement, REASONS.get(reason, reason)]
    stop = row.get("after_terminal_stop_region")
    if stage == "after" and stop:
        position = fmt(row.get("after_terminal_stop_route_s_m"))
        details.append(f"{REGION_LABELS.get(stop, stop)}の s={position} m で持続停止")
    return " · ".join(details)


def _checkpoint_caption(row: dict, stage: str) -> str:
    position = row[f"{stage}_sxs_timesteps"] if row["map"] == "SXS" else row[f"{stage}_scs_timesteps"]
    return f"{fmt(position)}遷移 · {_checkpoint_outcome(row, stage)}"


def checkpoint_pairs(root: Path, final: dict[str, dict], diagnostics: list[dict]) -> list[dict]:
    available = set(final) | {row["case_id"] for row in diagnostics}
    return [
        pair for pair in read_csv(root / "evaluation" / "checkpoint_comparisons.csv")
        if pair["before_case_id"] in available and pair["after_case_id"] in available
        and all(local_path(root, pair.get(f"{stage}_gif")) for stage in ("before", "after"))
    ]


def checkpoint_gallery(
    root: Path, pairs: list[dict], final: dict[str, dict], diagnostics: list[dict],
) -> tuple[str, set[str]]:
    available = {**final, **{row["case_id"]: row for row in diagnostics}}
    groups = []
    shown = set()
    for pair in pairs:
        before_id, after_id = pair["before_case_id"], pair["after_case_id"]
        cards = []
        for stage, identifier in (("before", before_id), ("after", after_id)):
            result = available[identifier]
            caption = _checkpoint_caption(pair, stage)
            first_diagnostic_display = identifier not in final and identifier not in shown
            cards.append(
                f'<div><p class="note">{escaped(caption)}</p>'
                + card(root, result, result, anchor=first_diagnostic_display) + "</div>"
            )
            shown.add(identifier)
        label = (
            f"{pair['experiment_id']} · {pair['map']} シード{pair['map_seed']}"
            f" · 初速{pair['evaluation_initial_speed_kmh']} km/h"
        )
        groups.append(
            f'<h3 id="{escaped(_checkpoint_pair_id(pair))}">{escaped(label)}</h3>'
            + gallery_grid(cards, columns=2, sxs=pair["map"] == "SXS")
        )
    return "".join(groups), shown


def gallery_html(root: Path, final: dict[str, dict], diagnostics: list[dict], progress: str) -> str:
    expected = expected_cases()

    def render(identifier: str, *, primary: bool = True) -> str:
        return card(root, expected[identifier], final.get(identifier), anchor=primary)

    pretraining = ""
    for classification, seeds in (("学習済み道路", SEEN_SEEDS), ("未学習道路", SCS_SEEDS[3:])):
        pretraining += f"<h3>{classification}</h3>" + gallery_grid(
            [render(case_id("P", "SCS", seed)) for seed in seeds], columns=len(seeds),
        )
    segments = [section("pretraining", "SCS事前学習済みモデルP", pretraining)]
    for seed in (0, 1):
        rows = []
        for speed_index, speed in enumerate((0, 30)):
            number_in_id = 2 * seed + speed_index + 1
            identifiers = [case_id(f"{prefix}-{number_in_id:02d}", "SXS", seed) for prefix in ("A", "C")]
            rows.append(f"<h3>初速 {speed} km/h</h3>" + gallery_grid(
                [render(identifier) for identifier in identifiers], columns=2, sxs=True,
            ))
        segments.append(section(f"sxs-{seed}", f"SXS シード{seed} · 事前学習なしとあり", "".join(rows)))
    retention = paragraph("PとCを同一のSCS道路・評価初速0 km/hで比較します。画像をクリックすると原寸で表示します。狭い画面は横にスクロールできます。")
    for seed in SCS_SEEDS:
        classification = "学習済み" if seed in SEEN_SEEDS else "未学習"
        retention += f"<h3>シード {seed} · {classification}</h3>" + gallery_grid(
            [render(case_id(model, "SCS", seed), primary=model != "P") for model in ("P", *C_IDS)], columns=5,
        )
    segments.append(section("retention", "SXS追加学習後のSCS再評価", retention))
    if diagnostics:
        pairs, shown = checkpoint_gallery(root, checkpoint_pairs(root, final, diagnostics), final, diagnostics)
        cards = [
            card(root, result, result, anchor=True) for result in diagnostics
            if result.get("gif") and result["case_id"] not in shown
        ]
        chart_link = f'<a href="{REPORT}#sxs">SXSの途中評価グラフ</a>'
        segments.append(section(
            "diagnostics", "学習途中と追加学習前の診断",
            paragraph("対応する途中チェックポイントと後段の走行を同じ道路・初速で比較します。"
                      "最終の走行GIFは上の一覧から再利用し、途中評価は最終33条件の集計に加えていません。")
            + f'<p>{chart_link} · {link(root / "report/diagnostic_checkpoints.csv", root, "全チェックポイントの集計CSV")}</p>'
            + pairs
            + ("<h3>その他の途中評価</h3>" + gallery_grid(cards, columns=3) if cards else "")
            + (paragraph("可視化を保存した途中条件の取得待ちです。") if not pairs and not cards else ""),
        ))
    navigation = (
        ("pretraining", "SCS事前学習"), ("sxs-0", "SXS シード0"), ("sxs-1", "SXS シード1"),
        ("retention", "SCS再評価"), *((("diagnostics", "途中診断"),) if diagnostics else ()),
    )
    return page(root, "MetaDrive × PPO 走行GIF比較", GALLERY, "".join(segments), progress, navigation)


def summary_table(rows: list[dict], columns: tuple[str, ...] = TOP_METRICS) -> str:
    headers = ("条件", "マップシード", "初速 [km/h]", "評価回数", *(METRIC_LABELS[column] for column in columns))
    return table(headers, (
        (
            f'<a href="{GALLERY}#{escaped(row["case_id"])}">{escaped(row["case_id"])}</a>',
            escaped(row["map_seed"]), escaped(row["evaluation_initial_speed_kmh"]), escaped(row["evaluation_episodes"]),
            *(escaped(fmt(row.get(column), metric=column)) for column in columns),
        )
        for row in rows
    ))


def training_table(root: Path, summaries: dict[str, dict]) -> str:
    rows = []
    for model in MODEL_IDS:
        summary = summaries[model]
        seed, speed = (None, 0) if model == "P" else sxs_setting(model)
        detail = link(local_path(root, f"{model}/effective_config.json"), root, "実効設定")
        final_model = link(local_path(root, f"{model}/final.zip"), root, "最終モデル")
        log = link(local_path(root, f"commands/train-{model}.log"), root, "学習ログ")
        source_check = local_path(root, f"{model}/transfer_verification.json")
        related = [detail, final_model, log]
        if source_check:
            related.append(link(source_check, root, "重みの照合"))
        requested = summary.get("requested_total_timesteps", 150_000 if model in C_IDS else 600_000)
        rows.append((
            escaped(model), escaped("SCS / 1・5・10" if seed is None else f"SXS / {seed}"), str(speed),
            escaped(STATUS.get(summary.get("status"), summary.get("status", "未開始"))),
            escaped(fmt(requested)), escaped(fmt(summary.get("scs_timesteps"))),
            escaped(fmt(summary.get("sxs_timesteps"))), escaped(fmt(summary.get("rollout_updates"))),
            escaped(fmt(summary.get("cumulative_timesteps"))), escaped(fmt(summary.get("elapsed_seconds"))),
            " / ".join(related),
        ))
    return table(
        ("実験", "学習道路とシード", "初速 [km/h]", "状態", "指定遷移数", "実SCS遷移数",
         "実SXS遷移数", "PPO更新回数", "モデル累計遷移数", "学習時間 [s]", "実行の記録"),
        rows,
    )


def speed_settings(environment: dict) -> tuple[float | None, float | None]:
    vehicle = environment.get("host", {}).get("vehicle_config", {})
    vehicle_limit = vehicle.get("max_speed_km_h")
    # Older runs used the vehicle limit for both settings.
    reward_reference = environment.get("speed_reward_reference_kmh", vehicle_limit)
    return vehicle_limit, reward_reference


def settings_section(root: Path, audits: list[Path], config: dict, profile: Path | None) -> str:
    environment = config.get("environment", {})
    lookahead = environment.get("lookahead", {})
    vehicle_limit, reward_reference = speed_settings(environment)
    ppo = config.get("ppo", {})
    evaluation = config.get("evaluation", {})
    deterministic_action = {
        "Box": "正規分布の平均を [−1, +1] にクリップ",
        "Discrete": "カテゴリ分布の最大確率の行動",
    }.get(environment.get("action_space", {}).get("type"))
    rows = [
        ("並列環境数", ppo.get("num_envs")), ("n_steps", ppo.get("n_steps")),
        ("batch_size", ppo.get("batch_size")), ("n_epochs", ppo.get("n_epochs")),
        ("gamma", ppo.get("gamma")), ("gae_lambda", ppo.get("gae_lambda")),
        ("clip_range", ppo.get("clip_range")), ("ent_coef", ppo.get("ent_coef")),
        ("vf_coef", ppo.get("vf_coef")), ("max_grad_norm", ppo.get("max_grad_norm")),
        ("優位性正規化", ppo.get("normalize_advantage")),
        ("Actor / Critic", ppo.get("net_arch")), ("Optimizer", ppo.get("optimizer")),
        ("実行デバイス", ppo.get("device")), ("PPO乱数シード", ppo.get("rl_seed")),
        ("学習率", ppo.get("learning_rate")), ("学習率スケジューラ", ppo.get("learning_rate_schedule")),
        ("操作方式", action_mode(environment)),
        ("観測空間", ppo.get("observation_space")), ("行動空間", ppo.get("action_space")),
        ("VecNormalize", "無効" if ppo.get("vec_normalize") is False else ppo.get("vec_normalize")),
        ("制御周期 [s]", environment.get("control_dt")),
        ("物理周期 [s]", environment.get("physical_dt")),
        ("車両の速度上限設定 [km/h]", vehicle_limit),
        ("速度報酬の基準速度 [km/h]", reward_reference),
        ("保存間隔 [遷移]", ppo.get("checkpoint_interval_transitions")),
        ("決定論的推論", evaluation.get("deterministic")),
        ("決定論的な操作の選択", deterministic_action if evaluation.get("deterministic") else None),
        ("評価エピソード数 / 条件", evaluation.get("episodes_per_condition")),
        ("先読みモデル", lookahead.get("prediction_motion_model")),
        ("先読み誤差重み", lookahead.get("prediction_reward_weight")),
        ("先読み時間 [s]", lookahead.get("lookahead_time_s")),
        ("先読み誤差の尺度 [m]", lookahead.get("prediction_error_scale_m")),
        ("入力TOMLのSHA-256", environment.get("source", {}).get("sha256")),
    ]
    lookup = ("horizon", "out_of_road_done", "out_of_route_done", "on_broken_line_done",
              "crash_vehicle_done", "crash_object_done", "crash_human_done", "start_lane_objective")
    rows.extend((name, environment.get("host", {}).get(name)) for name in lookup)
    table_rendered = table(("実効設定", "値"), (
        (escaped(label), escaped(str(value) if label == "先読み誤差重み" else fmt(value)))
        for label, value in rows if value is not None
    ))
    labels = {
        "environment_audit": "環境・報酬・初速の実装監査",
        "training_audit": "PPO設定・学習再開・重み継承の実装監査",
        "evaluation_audit": "推論・指標・GIFの実装監査",
    }
    docs = "<ul>" + "".join(f"<li>{link(path, root, labels[path.stem])}</li>" for path in audits) + "</ul>" if audits else ""
    profile_link = f"<p>{link(profile, root, '保存時のSHA-256と一致する入力TOML')}</p>" if profile else ""
    return section(
        "settings", "実装調査・実効設定",
        paragraph("表はこの出力フォルダに記録した実効設定です。"
                  "マップシードとPPO乱数を区別しています。Cの4条件はPのActor・Criticを読み込み、各条件で新しいAdamを初期化します。"
                  "SXSの遷移数は0から数え、PのSCS実遷移数を別欄に記録します。")
        + table_rendered + profile_link + docs,
    )


def action_label(action) -> str:
    if isinstance(action, (tuple, list)):
        steering, pedal = action
        return f"操舵 {fmt(steering, sign=True)} / ペダル {fmt(pedal, sign=True)}"
    return f"ID {fmt(action)}" if action is not None else "—"


def preflight_results(root: Path) -> str:
    result = read_json(root / "preflight/preflight.json")
    if result.get("status") != "passed":
        return paragraph("リセットと初回ステップの確認結果を取得待ちです。")
    setting = result["effective_config"]
    host = setting["host"]
    terms = ("driving_reward", "speed_reward", "success_reward", "out_of_road_penalty",
             "crash_vehicle_penalty", "crash_object_penalty", "crash_sidewalk_penalty",
             "start_lane_terminal_penalty", "timeout_penalty")
    sampled = ((escaped(key), escaped(fmt(host.get(key)))) for key in terms)
    columns = (
        "道路", "シード", "指定初速 [km/h]", "実初速 [km/h]", "初観測の速度成分",
        "最初の操作", "操作後速度 [km/h]", "速度差分の加速度 [m/s²]", "横加速度報酬", "先読み報酬",
    )
    initial_rows = []
    for row in result["initial_steps"]:
        step = row["first_transition"]
        initial_rows.append(tuple(escaped(fmt(value)) for value in (
            row["map"], row["scenario_seed"], row["requested_speed_kmh"],
            row["reset_state"]["speed_kmh"], row["reset_speed_observation_value"], action_label(row["first_action"]),
            step["speed_kmh"], step["acceleration_mps2"], step["rewards"]["lateral_accel"],
            step["rewards"]["prediction"],
        )))
    cap = result["reward_checks"]["above_cap"]
    _, reward_reference = speed_settings(setting)
    note = (
        f"速度報酬の基準 {fmt(reward_reference)} km/h を超える速度を設定した試験で、"
        f"実速 {fmt(cap['speed_kmh'])} km/h に対し"
        f"速度報酬は {fmt(cap['rewards']['speed'])} でした。初速確認ではリセット時の速度を"
        "前ステップとして使い、横加速度・先読みを各初回操作の値で照合しました。"
    )
    controls = result.get("continuous_control_probes")
    probes = ""
    if controls:
        probes = (
            paragraph("SXSシード0、初速30 km/hで連続行動の中間値を入力しました。"
                      "ペダルは正で加速、負で制動です。", note=True)
            + table(("要求値", "車両への適用値", "加速度 [m/s²]"), (
                (escaped(action_label(row["requested"])), escaped(action_label(row["applied"])),
                 escaped(fmt(row["acceleration_mps2"], sign=True)))
                for row in controls
            ))
        )
    return (
        "<h3>動作確認で取得した実効係数と初回遷移</h3>"
        + table(("既存の係数", "設定値"), sampled) + table(columns, initial_rows)
        + probes + paragraph(note, note=True)
    )


def inference_initials(root: Path, results: list[dict]) -> str:
    preflight = read_json(root / "preflight/preflight.json")
    observations = preflight.get("initial_steps", [])
    speed_index = observations[0]["reset_speed_observation_index"] if observations else None
    samples = []
    for result in results:
        trace = local_path(root, result.get("step_trace"))
        if trace is None:
            continue
        with gzip.open(trace, "rt", encoding="utf-8") as stream:
            reset = json.loads(next(stream))
            first = json.loads(next(stream))
        initial_obs = result.get("initial_observation") or []
        speed_observation = initial_obs[speed_index] if speed_index is not None and speed_index < len(initial_obs) else None
        action = first["action_id"] if first["action_id"] is not None else first.get("requested_action")
        samples.append(tuple(escaped(fmt(value)) for value in (
            result["case_id"], reset["speed_kmh"], speed_observation, action_label(action),
            first["previous_speed_kmh"], first["speed_kmh"], first["acceleration_mps2"],
            first.get("reward_lateral_accel"), first.get("reward_prediction"), first.get("prediction_skip_reason"),
        )))
    return table((
        "評価条件", "実初速 [km/h]", "初観測の速度成分", "最初の操作",
        "加速度計算の前速 [km/h]", "操作後速度 [km/h]", "速度差分の加速度 [m/s²]",
        "横加速度報酬", "先読み報酬", "先読み計算のスキップ理由",
    ), samples)


def rewards_section(root: Path, phases: list[dict], stops: list[dict], plots: dict[str, str], config: dict) -> str:
    environment = config.get("environment", {})
    lookahead = environment.get("lookahead", {})
    host = environment.get("host", {})

    def show(settings: dict, key: str, symbol: str) -> str:
        value = settings.get(key)
        return str(value) if value is not None else symbol

    progress_weight = show(host, "driving_reward", "w_進捗")
    speed_weight = show(host, "speed_reward", "w_速度")
    vehicle_limit, reward_reference = speed_settings(environment)
    max_speed = fmt(vehicle_limit) if vehicle_limit is not None else "V_車両"
    reward_speed = fmt(reward_reference) if reward_reference is not None else "V_報酬"
    lateral_weight = show(lookahead, "lateral_accel_weight", "w_横加速度")
    lateral_limit = show(lookahead, "max_lateral_accel", "a_max")
    prediction_weight = show(lookahead, "prediction_reward_weight", "w_先読み")
    prediction_scale = show(lookahead, "prediction_error_scale_m", "d_先読み")
    formula_rows = (
        ("進捗", f"{progress_weight} × 現在参照車線上の縦座標差 × 道路符号"),
        ("速度", f"{speed_weight} × min(v, {reward_speed} km/h) / ({reward_speed} km/h) × 道路符号"),
        ("横加速度", f"−{lateral_weight} × Δt × max(0, v²K / ({lateral_limit} m/s²) − 1)²"),
        ("先読み誤差", f"−{prediction_weight} × Δt × ‖予測点 − 目標点‖₂ / ({prediction_scale} m)"),
        ("終端", "到達や失敗分岐で既存の終端スカラーを適用。時間切れの追加罰則は0。"),
    )
    preflight = link(local_path(root, "preflight/preflight.json"), root, "初速・観測・報酬の動作確認JSON")
    formula = table(("有効な報酬項", "1ステップの式"), ((escaped(term), escaped(expression)) for term, expression in formula_rows))
    notes = (
        paragraph("必要横加速度の v は操作後の平面速度 [m/s]、K は先読み経路区間の最大絶対曲率 [1/m]。"
                  f"{lateral_limit} m/s² は超過判定と正規化に使います。実測横加速度も別に記録しています。")
        + paragraph(f"先読み時間は {show(lookahead, 'lookahead_time_s', 'T')} s です。"
                    "等加速度予測は制御刻み Δt の前後の速度差から加速度 [m/s²] を求めます。"
                    "前後の方位差と移動距離から曲率を求め、操作後の位置・方位から予測距離だけ進めた点を使います。"
                    "目標点は指定経路への投影点から同じ予測距離だけ前方です。予測中に速度が0に達すると、その時点までの移動距離を使います。"
                    "終端・初期化・履歴不足などの適用条件と各重みは実装調査に記載しています。")
        + paragraph(f"車両の速度上限設定は {max_speed} km/h で、この値を超えると正方向の駆動力がゼロになります。"
                    f"速度報酬は実測速度 [km/h] に {reward_speed} km/h の上限を適用し、同じ値で割ります。"
                    "初速30 km/hは車両前方軸の8.333… m/sとしてリセット時に設定します。")
        + paragraph("時間切れの環境報酬は進捗と速度を使用します。PPOは時間切れで最後の観測の価値を"
                    "割引率γで掛けて学習バッファの値に加えます。評価の報酬とこの表には割引なしの環境返却値を使用します。")
        + f"<p>{preflight}</p>" + preflight_results(root)
    )
    labels = ("条件", "区間", "遷移数", "時間 [s]", *(TERM_LABELS[term] for term in REWARD_TERMS))
    final_ids = expected_cases()
    use_phases = [
        row for row in phases if row["case_id"] in final_ids and row["phase"] in {"turn", "pre_stop", "stopped"}
    ]
    phase_table = table(labels, (
        (
            escaped(row["case_id"]), escaped(PHASES.get(row["phase"], row["phase"])),
            escaped(fmt(row["steps"])), escaped(fmt(row["seconds"])),
            *(escaped(fmt(row.get(f"reward_{term}_mean"))) for term in REWARD_TERMS),
        )
        for row in use_phases
    ))
    delta_headers = (
        "条件", "走行", "時刻 [s] 直前 → 停止", "経路位置 [m] 直前 → 停止",
        "平均速度 [km/h] 直前 → 停止", "遷移数 直前 → 停止", *(TERM_LABELS[term] for term in REWARD_TERMS),
    )
    fields = ("start_time_s", "start_s_m", "mean_speed_kmh", "steps")
    stop_table = table(delta_headers, (
        (
            escaped(row["case_id"]), escaped(row["episode"]),
            *(escaped(f"{fmt(row.get('before_' + key))} → {fmt(row.get('stopped_' + key))}") for key in fields),
            *(escaped(fmt(row.get(f"delta_reward_{term}_mean"), sign=True)) for term in REWARD_TERMS),
        )
        for row in stops if row["case_id"] in final_ids
    )) if stops else paragraph("停止直前と停止中を対応付けられる窓は、取得した走行にありません。")
    matched_path = root / "evaluation" / "matched_stop_rewards.csv"
    matched = read_csv(matched_path)

    def interval(row: dict, side: str, coordinate: str) -> str:
        start = row.get(f"{side}_start_{coordinate}")
        end = row.get(f"{side}_end_{coordinate}")
        return f"{fmt(start)}–{fmt(end)}" if start not in (None, "") and end not in (None, "") else "—"

    matched_table = table((
        "停止条件 → 移動条件", "停止の区分", "照合した物理領域", "移動サンプル",
        "経路上の照合範囲 [m]", "実測経路位置 [m] 停止 / 移動",
        "実測時刻 [s] 停止 / 移動", "区間長 [s] 停止 / 移動", "ステップ数 停止 / 移動",
        "平均速度 [km/h] 停止 / 移動", *(TERM_LABELS[term] for term in REWARD_TERMS),
    ), (
        (
            escaped(f"{row['stopped_case']} → {row['moving_case']}"),
            escaped(REGION_LABELS.get(row.get("stop_region"), fmt(row.get("stop_region")))),
            escaped(REGION_LABELS.get(row.get("matched_physical_region"), fmt(row.get("matched_physical_region")))),
            "取得済み" if row["comparison_status"] == "observed" else "照合範囲にサンプルなし",
            escaped(f"{fmt(row['matched_s_min_m'])}–{fmt(row['matched_s_max_m'])}"),
            escaped(f"{interval(row, 'stopped', 's_m')} / {interval(row, 'moving', 's_m')}"),
            escaped(f"{interval(row, 'stopped', 'time_s')} / {interval(row, 'moving', 'time_s')}"),
            escaped(f"{fmt(row.get('stopped_seconds'))} / {fmt(row.get('moving_seconds'))}"),
            escaped(f"{fmt(row['stopped_steps'])} / {fmt(row['moving_samples'])}"),
            escaped(f"{fmt(row['stopped_mean_speed_kmh'])} / {fmt(row['moving_mean_speed_kmh'])}"),
            *(escaped(fmt(row[f"stopped_minus_moving_{term}_mean"], sign=True)) for term in REWARD_TERMS),
        ) for row in matched
    )) if matched else paragraph("取得した最終推論の範囲では、同じ道路・初速・位置で照合できる停止と移動の組はありません。")
    return section(
        "rewards", "5種類の報酬と停止時の内訳", formula + notes + plot(root, plots, "sxs_turn_rewards", "SXS旋回中の割引なし報酬 [1ステップ当たり]")
        + plot(root, plots, "evaluation_rewards", "全区間の割引なし報酬 [1ステップ当たり]。SCSは道路ごとの値の平均。")
        + "<h3>旋回・停止区間の報酬</h3>"
        + paragraph("表は区間の割引なし報酬合計を該当ステップ数で割った値です。区間窓は重複することがあります。"
                    "全区間の累積報酬と平均報酬はCSVに保存しています。", note=True) + phase_table
        + "<h3>同じ停止の前後差 · 停止中−直前</h3>"
        + paragraph("各項を同じ1ステップ当たりの尺度で比較しています。観測された差は、その走行前後の速度と位置が異なる条件での記録です。", note=True)
        + stop_table + "<h3>同じ道路・初速・物理領域・経路位置での差 · 停止中−移動時</h3>"
        + paragraph("対象は初期位置、旋回進入前、旋回内、旋回通過後の停止です。停止区間の経路位置範囲を前後2.5 mずつ広げ、"
                    "同じ道路・初速・物理領域で速度1 km/h以上の実測ステップを照合します。各項は割引なしの1ステップ平均の差です。"
                    "区間長はサンプル数と制御周期の積です。平面座標と累積報酬はCSVに記録しました。")
        + matched_table + f"<p>{link(matched_path, root, '停止・移動の経路位置照合CSV')}</p>",
    )


def geometry_section(root: Path, geometry: list[dict]) -> str:
    fields = (
        "map_name", "map_seed", "classification", "turn_direction", "turn_angle_deg", "turn_radius_m",
        "lane_count", "lane_width_m", "spawn_x_m", "spawn_y_m", "target_lane_index",
        "distance_to_turn_m", "route_from_spawn_m", "route_length_m",
    )
    header = (
        "マップ", "シード", "分類", "方向", "旋回角 [°]", "半径 [m]", "車線数", "車線幅 [m]",
        "初期X [m]", "初期Y [m]", "指定車線", "旋回まで [m]", "初期位置からゴール [m]", "経路全長 [m]",
    )
    rows = (
        (
            escaped(fmt(CLASSIFICATION.get(row.get(key), row.get(key)))) if key == "classification"
            else escaped(fmt(row.get(key)))
            for key in fields
        )
        for row in geometry
    )
    diagrams = [
        (local_path(root, row.get("diagram")), f"{row['map_name']} シード {row['map_seed']} · 指定車線と目標経路")
        for row in geometry if local_path(root, row.get("diagram"))
    ]
    existing_geometry = (
        paragraph("SCSの5道路とSXSの2道路を実際に生成し、初期指定車線に続く経路を取得しました。"
                  "旋回半径は目標車線中心線の値を表示します。")
        if geometry else paragraph("道路形状の測定結果を取得待ちです。")
    )
    route_report = ""
    if geometry:
        label = "道路境界の進捗報酬・基準車線切替と先読み誤差"
        reference = link(local_path(root, "route_analysis/index.html"), root, label)
        route_report = f"<p>{reference}</p>"
    return section(
        "geometry", "実環境の道路形状と指定経路",
        existing_geometry + route_report + table(header, rows)
        + (_media_grid(diagrams, root) if diagrams else ""),
    )


def plot(root: Path, plots: dict[str, str], key: str, caption: str) -> str:
    return _media_grid([(root / "report" / plots[key], caption)], root) if key in plots else ""


def group_table(groups: list[dict]) -> str:
    names = TOP_METRICS
    return table(("モデル", "SCS道路", "評価済み道路数 / 対象数", "評価シード", *(METRIC_LABELS[name] for name in names)), (
        (
            escaped(row["experiment_id"]), escaped(CLASSIFICATION[row["classification"]]),
            f"{row['evaluated_maps']} / {row['expected_maps']}", escaped(fmt(row["evaluated_seeds"])),
            *(escaped(fmt(row.get(name), metric=name)) for name in names),
        )
        for row in groups
    ))


def comparison_rows(deltas: list[dict], comparison: str) -> str:
    selected = [
        row for row in deltas if row["comparison"] == comparison and row["metric"] in TOP_METRICS
    ]
    grouped = {}
    for row in selected:
        seeds = (
            f"{row['baseline_seed']} → {row['comparison_seed']}"
            if row["comparison"] == "sxs_seed_1_minus_0" else row["available_seeds"]
        )
        settings = (row["baseline_model"], row["comparison_model"], row.get("classification"),
                    seeds, row["baseline_sxs_timesteps"], row["comparison_sxs_timesteps"])
        grouped.setdefault(settings, {})[row["metric"]] = row

    def delta_row(values: dict, metric: str) -> str:
        if metric not in values:
            return "—"
        row = values[metric]
        unit = " pp" if row["difference_unit"] == "pp" else ""
        return escaped(f"{row['change']:+.3g}{unit}")

    headers = (
        "モデルの順序", "SCS分類", "評価シード", "SXS遷移数 基準 → 比較",
        *(METRIC_LABELS[name] + "の差" for name in TOP_METRICS),
    )
    rows = (
        (
            escaped(f"{baseline} → {compared}"), escaped(CLASSIFICATION.get(classification, "—")), escaped(seeds),
            escaped(f"{fmt(before)} → {fmt(after)}"), *(delta_row(values, name) for name in TOP_METRICS),
        )
        for (baseline, compared, classification, seeds, before, after), values in grouped.items()
    )
    return table(headers, rows)


def checkpoint_comparisons_table(pairs: list[dict]) -> str:
    if not pairs:
        return ""
    rows = []
    for pair in pairs:
        label = f"{pair['experiment_id']} / {pair['map']} {pair['map_seed']} / {pair['evaluation_initial_speed_kmh']}"
        location = _checkpoint_pair_id(pair)
        rows.append((
            escaped(label),
            escaped(_checkpoint_caption(pair, "before")),
            escaped(_checkpoint_caption(pair, "after")),
            f'<a href="{GALLERY}#{escaped(location)}">前後のGIF</a>',
        ))
    return (
        "<h3>学習途中と後段で走行が変化した条件</h3>"
        + paragraph("同じ道路と初速で評価した、学習時点の異なる二つのモデルを並べました。"
                    "旋回への進入、通過、終了理由を区別しています。")
        + table(("実験 / 道路 / 初速 [km/h]", "早い時点の走行", "後段の走行", "同条件の映像"), rows)
    )


def focused_findings(final: dict[str, dict], groups: list[dict], deltas: list[dict], diagnostics: list[dict]) -> str:
    scs_base = [row for row in groups if row["experiment_id"] == "P" and row["evaluated_maps"] > 0]
    sxs_rows = [row for row in final.values() if row["map"] == "SXS"]
    lines = []
    for row in scs_base:
        coverage = f"{row['evaluated_maps']}/{row['expected_maps']}道路"
        classification = CLASSIFICATION[row["classification"]]
        lines.append(
            f"Pの{classification}SCS（{coverage}、シード {row['evaluated_seeds']}）では"
            f"ゴール到達率 {fmt(row.get('success_rate'), metric='success_rate')}、"
            f"旋回通過率 {fmt(row.get('turn_pass_rate'), metric='turn_pass_rate')}、"
            f"旋回内停止率 {fmt(row.get('turn_stop_rate'), metric='turn_stop_rate')}。"
        )
    p_runs = [
        final[identifier] for seed in SCS_SEEDS if (identifier := case_id("P", "SCS", seed)) in final
    ]
    if len(p_runs) == 5 and all(row.get("turn_pass_rate") == 0 for row in p_runs):
        lines.append(
            "Pは五つの評価道路で旋回を通過しませんでした。今回の比較が扱うのは、この事前学習モデルからの転移です。"
            "カーブを習得したモデルを使う場合の効果は、追加実験で検証できます。"
        )
    careful_scs = [row for row in p_runs if row.get("strict_success_rate") == 1]
    if careful_scs:
        lines.append("Pが指定車線を維持し、途中停止を挟まず到達したSCSシードは"
                     + "・".join(str(row["map_seed"]) for row in careful_scs) + "。")
    for row in sxs_rows:
        if row["evaluation_initial_speed_kmh"] != 30:
            continue
        speed_deltas = {
            change["metric"]: change["change"] for change in deltas
            if change["comparison"] == "sxs_initial_speed_30_minus_0"
            and change["comparison_model"] == row["experiment_id"]
        }
        goal_delta = speed_deltas.get("success_rate")
        stop_delta = speed_deltas.get("turn_stop_rate")
        if goal_delta is not None and stop_delta is not None:
            lines.append(
                f"{row['experiment_id'][0]}群のSXSシード{row['map_seed']}では、"
                f"初速30 km/hと0 km/hのゴール到達率差は {goal_delta:+.3g} pp、"
                f"旋回内停止率差は {stop_delta:+.3g} pp。"
            )
    for row in (row for row in sxs_rows if row["experiment_id"] in C_IDS):
        identifier = row["experiment_id"]
        by_name = {
            (change["comparison"], change["metric"]): change["change"]
            for change in deltas if change["comparison_model"] == identifier
        }
        matched = by_name.get(("sxs_pretraining_matched", "success_rate"))
        if matched is not None:
            stop = by_name.get(("sxs_pretraining_matched", "turn_stop_rate"))
            lane = by_name.get(("sxs_pretraining_matched", "time_in_target_lane_ratio"))
            more = (
                f" 旋回内停止率は {stop:+.3g} pp、指定車線内の時間比は {lane:+.3g} pp。"
                if stop is not None and lane is not None else ""
            )
            lines.append(
                f"SXSシード{row['map_seed']}・初速{row['evaluation_initial_speed_kmh']} km/hで、"
                f"同じSXS学習遷移数での{identifier}のゴール到達率は対応するA条件から {matched:+.3g} pp。"
                + more
            )
    complete_deltas = {
        (row["comparison_model"], row["classification"]): row["change"]
        for row in deltas
        if row["comparison"] == "retention_paired_maps" and row["metric"] == "success_rate"
        and row["matched_maps"] == (3 if row["classification"] == "seen" else 2)
    }
    for model in C_IDS:
        if (model, "seen") in complete_deltas and (model, "unseen") in complete_deltas:
            lines.append(
                f"{model}のSCSゴール到達率の変化は、学習済み {complete_deltas[model, 'seen']:+.3g} pp、"
                f"未学習 {complete_deltas[model, 'unseen']:+.3g} pp。"
            )
            sxs_gain = next((
                row["change"] for row in deltas
                if row["comparison"] == "sxs_finetuning_same_initialization"
                and row["metric"] == "success_rate" and row["comparison_model"] == model
            ), None)
            if sxs_gain is not None and sxs_gain > 0 and min(complete_deltas[model, "seen"], complete_deltas[model, "unseen"]) < 0:
                lines.append(
                    f"{model}は追加学習前のPよりSXSのゴール到達率が高く、SCSの一部で低下しています。"
                    "この組み合わせは交差点への適応に伴う既習能力の低下と整合します。機序の判定には追加の検証が必要です。"
                )
    for row in sxs_rows:
        previous = [
            item for item in diagnostics
            if item["experiment_id"] == row["experiment_id"] and item["map"] == "SXS"
            and item["map_seed"] == row["map_seed"] and item.get("turn_pass_rate", 0) == 1
            and item.get("turn_stop_rate", 0) == 0
        ]
        if previous and row.get("turn_stop_rate") == 1:
            first = min(previous, key=lambda item: item["sxs_timesteps"])
            lines.append(
                f"{row['experiment_id']}ではSXS {first['sxs_timesteps']:,}遷移時に停止なしで通過し、"
                f"最終 {row['sxs_timesteps']:,}遷移時は旋回区間内で停止しました。"
            )
    for row in p_runs:
        earlier = [
            item for item in diagnostics
            if item["experiment_id"] == "P" and item["map"] == "SCS" and item["map_seed"] == row["map_seed"]
            and item.get("success_rate") == 1
        ]
        if earlier and row["success_rate"] == 0:
            first = min(earlier, key=lambda item: item["scs_timesteps"])
            reason = row["episodes"][0]["termination_reason"]
            lines.append(
                f"PのSCSシード{row['map_seed']}では {first['scs_timesteps']:,}遷移時に到達し、"
                f"最終 {row['scs_timesteps']:,}遷移時の終了理由は{REASONS.get(reason, reason)}でした。"
            )
    if not lines:
        return paragraph("各仮説の判断に必要な推論結果を取得待ちです。")
    return "<ul>" + "".join(f"<li>{escaped(line)}</li>" for line in lines) + "</ul>"


def hypothesis_results(groups: list[dict], deltas: list[dict]) -> str:
    rows = []
    for classification, expected, label in (
        ("seen", 3, "Pが学習済みSCSのカーブを通過"), ("unseen", 2, "Pが未学習SCSに汎化")
    ):
        row = next(item for item in groups if item["experiment_id"] == "P" and item["classification"] == classification)
        if row["evaluated_maps"] != expected or row.get("turn_pass_rate") is None:
            rows.append((label, "評価待ち", f"{row['evaluated_maps']}/{expected}道路を評価"))
            continue
        successes = round(row["turn_pass_rate"] * expected)
        observed = ("全道路で確認" if successes == expected else "一部の道路で確認" if successes else "通過例なし")
        rows.append((label, observed, f"{successes}/{expected}道路で旋回を通過"))

    conditions = [
        ("事前学習が同じSXS経験量で到達を改善", "sxs_pretraining_matched", "success_rate", 1, None),
        ("初速30 km/hでSXSの到達が低下", "sxs_initial_speed_30_minus_0", "success_rate", -1, None),
        ("事前学習により初速30 km/hでの到達が改善", "sxs_pretraining_matched", "success_rate", 1, 30),
        ("事前学習により初速30 km/hでの旋回内停止が減少", "sxs_pretraining_matched", "turn_stop_rate", -1, 30),
    ]
    for label, name, metric, direction, speed in conditions:
        changes = [
            row["change"] * direction for row in deltas if row["comparison"] == name and row["metric"] == metric
            and (speed is None or row.get("speed_kmh") == speed)
        ]
        expected = 4 if speed is None else 2
        if len(changes) != expected:
            rows.append((label, "対応評価待ち", f"{len(changes)}/{expected}組の比較を取得"))
            continue
        improved = sum(value > 0 for value in changes)
        tied = sum(value == 0 for value in changes)
        contrary = len(changes) - improved - tied
        rows.append((label, "該当例あり" if improved else "該当例なし",
                     f"仮説の方向 {improved}組、同値 {tied}組、逆方向 {contrary}組"))
    for model in C_IDS:
        for classification, expected in (("seen", 3), ("unseen", 2)):
            matched = [
                row for row in deltas if row["comparison"] == "retention_same_scs_seed"
                and row["classification"] == classification and row["comparison_model"] == model
                and row["metric"] == "turn_pass_rate"
            ]
            label = f"{model}が{CLASSIFICATION[classification]}SCSの旋回通過を維持"
            if len(matched) != expected:
                rows.append((label, "対応評価待ち", f"{len(matched)}/{expected}道路を取得"))
                continue
            previously_passed = [row for row in matched if row["baseline"] > 0]
            newly_passed = sum(row["comparison_value"] > 0 and row["baseline"] == 0 for row in matched)
            if not previously_passed:
                rows.append((label, "Pの通過例なし", f"Cで新たに {newly_passed}/{expected}道路を通過"))
                continue
            retained = sum(row["change"] >= 0 for row in previously_passed)
            rows.append((label, "全通過例を維持" if retained == len(previously_passed) else "通過できない例あり",
                         f"Pが通過したうち {retained}/{len(previously_passed)}道路でCも通過。新規通過 {newly_passed}道路。"))
    return table(("検証項目", "今回の観測", "根拠"), (tuple(escaped(cell) for cell in row) for row in rows))


def replay_note(root: Path, count: int) -> str:
    path = root / "report" / "replay_check.csv"
    rows = read_csv(path)
    if not rows:
        return ""
    matching = [row for row in rows if str(row["replay_matches"]).casefold() in {"true", "1"}]
    reference = link(path, root, "同一条件の再現性確認CSV")
    return (
        paragraph(f"固定初期状態での再走行を別に確認し、記録した {len(rows)}条件のうち"
                  f" {len(matching)}条件で照合基準を満たしました。最終評価の取得済み条件は {count}件です。"
                  "再走行は評価分母の1エピソードに加えていません。")
        + f"<p>{reference}</p>"
    )


def reproduction_steps(root: Path, profile: Path | None) -> str:
    output = display_path(root)
    runner = ".venv/bin/python -B -m experiments.scs_transfer."
    output_command = f"SCS_TRANSFER_OUTPUT={shlex.quote(output)}"
    commands = [output_command]
    comparison = local_path(root, ACTION_COMPARISON)
    compare_option = ' --compare-actions-to "$SCS_TRANSFER_DISCRETE"' if comparison else ""
    if comparison:
        commands.append("SCS_TRANSFER_DISCRETE=outputs/scs_transfer_w0p6")
    if profile:
        commands.extend((
            'export SCS_TRANSFER_PROFILE="$SCS_TRANSFER_OUTPUT/report/experiment_profile.toml"',
            "",
            f'{runner}run --jobs 3 --output-root "${{SCS_TRANSFER_OUTPUT}}_repeat"{compare_option}',
            "",
            f'{runner}preflight --output-root "$SCS_TRANSFER_OUTPUT"',
            f'{runner}geometry --output-root "$SCS_TRANSFER_OUTPUT"',
            f'{runner}train --id P --resume --output-root "$SCS_TRANSFER_OUTPUT"',
            f'{runner}evaluate --output-dir "$SCS_TRANSFER_OUTPUT" --model P --diagnostics',
            f'{runner}replay_check --output-dir "$SCS_TRANSFER_OUTPUT" --require-complete',
        ))
        if comparison:
            commands.append(f'{runner}compare_actions --baseline "$SCS_TRANSFER_DISCRETE" '
                            '--output-root "$SCS_TRANSFER_OUTPUT" --require-complete')
        if local_path(root, WALKTHROUGH):
            commands.append(f'{runner}walkthrough --output-root "$SCS_TRANSFER_OUTPUT"')
    commands.append(f'{runner}report --output-root "$SCS_TRANSFER_OUTPUT"')
    if profile:
        commands.append(f'{runner}verify_results --output-root "$SCS_TRANSFER_OUTPUT"')
    explanation = (
        paragraph("同梱の入力TOMLを指定する最初のrunコマンドは、現在の出力と別の未使用フォルダに再現します。"
                  "個別段階では現在の出力を指定します。中断したワークフローの再開ではrunの出力先を同じフォルダにしてください。")
        if profile else paragraph("保存済みデータからこのレポートを再生成するコマンドを示します。")
    )
    shell = "\n".join(commands)
    return (
        explanation + f"<pre>{escaped(shell)}</pre>"
        + f'<p><a href="{GALLERY}">走行GIF比較</a>を開いてください。成果物一式を移す際は '
          f"<code>{escaped(output)}</code> 全体を一緒に移してください。</p>"
    )


def analysis_html(
    root: Path, final: dict[str, dict], diagnostics: list[dict], summaries: dict[str, dict],
    groups: list[dict], deltas: list[dict], phases: list[dict], stops: list[dict],
    geometry: list[dict], plots: dict[str, str], audits: list[Path], progress: str,
    config: dict, profile: Path | None,
) -> str:
    from .behavior import behavior_section

    design = (
        paragraph("SCSの指定車線での減速、旋回、再加速をPPOで学習し、SXS交差点への転移と"
                  "ファインチューニング後のSCS走行能力の維持を検証する実験です。AとCを、SXSシード0・1と初速0・30 km/hの組み合わせで比較します。")
        + '<p>事前学習から追加学習への構成は、SACで99%の到達率を報告した公式デモを参照しています。今回の手法はPPOです。'
          ' <a href="https://metadrive-simulator.readthedocs.io/en/latest/multigoal_intersection.html">MetaDrive公式デモ</a></p>'
        + '<ol class="flow" aria-label="実験の流れ"><li>P · SCSシード1・5・10で1モデル</li>'
          '<li class="arrow" aria-hidden="true">→</li><li>C · Pから独立に4条件へ分岐</li>'
          '<li class="arrow" aria-hidden="true">→</li><li>CをSXSとSCSで評価</li></ol>'
        + paragraph("Aの4条件はSXSで新規初期化します。最終評価はPのSCS 5条件、A・CのSXS 8条件、"
                    "CのSCS再評価20条件です。未学習のSCSシード2・9は固定の評価用です。")
    )
    training_note = paragraph(
        "PのSCS学習は4つのCで共有します。モデル別の学習経験は表の実SCSと実SXSの合計です。"
        "実験全体の遷移数は、各学習器が最適化まで終えて保存したロールアウトを数え、PのSCS学習は一度だけ計上します。"
        "短時間確認・推論・再走行検証はこの集計と別です。学習中の性能は各更新区間で終了したエピソードが対象です。"
        "SXSのチェックポイント比較はSXS実遷移数を横軸とします。",
        note=True,
    )
    seed_headers = ("実験", "環境", "シード", "開始エピソード数", "終了エピソード数", "収集遷移数")
    worker_headers = ("実験", "worker", "シード", "開始エピソード数", "終了エピソード数", "収集遷移数")
    seed_rows = []
    worker_rows = []
    for model, summary in summaries.items():
        totals = defaultdict(lambda: [0, 0, 0])
        for usage in summary.get("seed_usage", []):
            seed = usage["env_seed"]
            counts = (usage["episodes_started"], usage["episodes_completed"], usage["steps"])
            worker_rows.append(tuple(escaped(fmt(value)) for value in (model, usage["worker"], seed, *counts)))
            for index, count in enumerate(counts):
                totals[seed][index] += count
        for seed, counts in sorted(totals.items()):
            seed_rows.append(tuple(escaped(fmt(cell)) for cell in (
                model, summary.get("map_name"), seed, *counts,
            )))
    pretraining_rows = [final[identifier] for seed in SCS_SEEDS if (identifier := case_id("P", "SCS", seed)) in final]
    sxs_rows = sorted(
        (row for row in final.values() if row["stage"] == "comparison_sxs"),
        key=lambda row: (row["map_seed"], row["evaluation_initial_speed_kmh"], row["experiment_id"]),
    )
    retention_rows = [
        final[identifier] for seed in SCS_SEEDS for model in C_IDS
        if (identifier := case_id(model, "SCS", seed)) in final
    ]
    pairs = checkpoint_pairs(root, final, diagnostics)
    ppo_final = [row for row in summaries.values() if row.get("actual_stage_timesteps")]
    actual_unique = sum(summary["actual_stage_timesteps"] for summary in ppo_final)
    learning = training_table(root, summaries) + training_note
    if ppo_final:
        learning += paragraph(f"最適化・保存済みの学習遷移数の合計は {actual_unique:,}。")
        total_time = sum(row.get("elapsed_seconds", 0) for row in ppo_final)
        wall_time = elapsed_workflow(root)
        full_time = f" ワークフロー開始からこのHTMLの生成までは {fmt(wall_time)} s です。" if wall_time is not None else ""
        learning += paragraph(f"各学習条件が記録した経過時間の合計は {fmt(total_time)} s です。"
                              f"この合計は異なる条件の並行実行時間をそれぞれ含みます。{full_time}")
    restarted = {
        model: [
            int(value) for path in sorted((root / model / "logs").glob("from_*"))
            if (value := path.name.split("_")[1]).isdecimal() and int(value) > 0
        ]
        for model in MODEL_IDS
    }
    restart_labels = [f"{model} {', '.join(fmt(step) for step in steps)}遷移" for model, steps in restarted.items() if steps]
    if restart_labels:
        learning += paragraph(
            "学習ログに記録された中断後の再開点は " + "、".join(restart_labels) + "。"
            "再開時は直近の更新済みActor・Critic、Adamの状態、収集済み遷移数を復元しました。"
            "進行中のエピソードは再開時にリセットし、学習乱数を基準シードと保存済み遷移数から再設定しました。"
            "中断直前の収集途中に未保存の遷移があった場合、その件数と時間は記録から判定できません。"
            "条件別の学習時間とその合計はチェックポイントに記録された時間を引き継いでおり、"
            "最後の保存から中断までの稼働時間が含まれない場合があります。"
        )
    learning += (
        "<h3>収集した道路シード</h3>" + table(seed_headers, seed_rows)
        + '<details><summary>並列環境ごとのシードと収集数</summary>' + table(worker_headers, worker_rows) + "</details>"
        + plot(root, plots, "training_performance", "学習中の到達・停止・エピソード報酬・指定車線維持")
        + plot(root, plots, "ppo_diagnostics", "PPO更新ごとの学習指標。Entropyを含む全指標はCSV。")
    )
    definition = paragraph(
        "速度1 km/h未満の連続2秒を停止の基準とし、初期停止、進入前、旋回内、通過後を集計しています。"
        "SXSの停止は地図から得た交差点領域、SCSの停止は旋回車道内で判定します。"
        "指定車線は初期指定車線から続く経路で評価するため、正常な道路ブロック境界でのlane ID変更を許容します。"
        "横偏差、旋回速度、必要横加速度と実測横加速度、先読み誤差、終了理由の数値は条件別CSVに収録しています。"
    )
    comparison = (
        summary_table(sxs_rows) + plot(root, plots, "sxs_final_comparison", "SXS最終モデルの比較 · シードと初速を固定")
        + "<h3>推論リセットと最初の実遷移</h3>" + inference_initials(root, sxs_rows)
        + "<h3>初速の影響 · 30 km/h−0 km/h</h3>" + comparison_rows(deltas, "sxs_initial_speed_30_minus_0")
        + "<h3>事前学習の影響 · 最終C−最終A</h3>" + comparison_rows(deltas, "sxs_pretraining_final")
        + "<h3>道路シードの比較 · シード1−シード0</h3>" + comparison_rows(deltas, "sxs_seed_1_minus_0")
        + "<h3>同じSXS学習遷移数でのC−A</h3>" + comparison_rows(deltas, "sxs_pretraining_matched")
        + "<h3>PのSXS推論から追加学習後Cへの変化</h3>" + comparison_rows(deltas, "sxs_finetuning_same_initialization")
        + plot(root, plots, "sxs_checkpoint_performance", "同一手順で評価したSXSの学習途中チェックポイントと最終モデル")
        + checkpoint_comparisons_table([pair for pair in pairs if pair["map"] == "SXS"])
        + paragraph("最終モデル同士ではSXSの実遷移数とSCS事前学習経験の両方が異なります。"
                    "一致するSXS遷移数での比較は、SXS経験量をそろえたときの学習効率を評価します。", note=True)
    )
    retention = (
        group_table(groups)
        + plot(root, plots, "scs_retention", "SCSのファインチューニング前後 · 学習済み道路と未学習道路の平均")
        + summary_table(retention_rows)
        + "<h3>対応する道路集合上の変化 · C−P</h3>" + comparison_rows(deltas, "retention_paired_maps")
        + "<h3>同じ評価道路での変化 · C−P</h3>" + comparison_rows(deltas, "retention_same_scs_seed")
        + paragraph("学習済みはシード1・5・10、未学習はシード2・9です。各道路を同じ重みで平均し、差は両方が取得済みの同一シードに限定します。"
                    "割合の差はパーセントポイントです。速度などの未観測値は空欄です。", note=True)
    )
    notes = (
        hypothesis_results(groups, deltas) + focused_findings(final, groups, deltas, diagnostics)
        + paragraph("固定マップ・固定初期状態から決定論的に各条件を1回評価しました。"
                    "割合はこの試行と道路集合での値です。同じ条件を反復しても独立な試行数は増えません。"
                    "学習乱数の反復を含めていないため、今回の学習実行で観測された差を示します。")
        + replay_note(root, len(final))
        + paragraph("SCSとSXSの比較では、上の道路形状表で旋回角、中心線半径、旋回までの距離を照合します。"
                    "進捗・先読みの異常を検討するときは、同じ時間帯または経路上の位置のログを確認します。"
                    "停止の原因と既習能力低下の機序は、形状や報酬の差だけからは特定できません。")
    )
    available_csv = (
        ("pretraining_scs.csv", "PのSCS 5条件"), ("comparison_sxs.csv", "SXS 8条件"),
        ("retention_scs.csv", "CのSCS 20条件"), ("scs_seen_unseen.csv", "SCS学習済み／未学習の集計"),
        ("scs_retention_differences.csv", "SCSの対応シードと道路集合上の差分"),
        ("sxs_comparison_differences.csv", "SXS学習予算・初速・事前学習の差分"),
        ("termination_reasons.csv", "評価の終了理由別集計"), ("training_termination_reasons.csv", "学習の終了理由別集計"),
        ("ppo_metrics.csv", "Value Loss、Explained Variance、Entropy、Approx. KL、Clip Fraction"),
        ("phase_reward_comparison.csv", "各区間の報酬の合計と1ステップ平均"), ("stop_reward_pairs.csv", "各停止の直前と停止中"),
        ("diagnostic_checkpoints.csv", "学習途中とファインチューニング開始前の評価"),
    )
    resources = "<ul>" + "".join(
        f"<li>{link(root / 'report' / filename, root, label)}</li>" for filename, label in available_csv
    ) + "</ul>"
    raw_resources = (
        ("evaluation/episodes.csv", "エピソード別の生集計"), ("evaluation/phase_rewards.csv", "報酬区間と位置"),
        ("evaluation/matched_stop_rewards.csv", "同じ経路位置・物理領域での停止と移動"),
        ("evaluation/checkpoint_comparisons.csv", "学習途中と後段の走行差"),
        ("geometry/summary.csv", "車線と道路幾何"), ("route_analysis/boundaries.csv", "道路境界の遷移"),
    )
    resources += "<ul>" + "".join(
        f"<li>{link(path, root, label)}</li>" for filename, label in raw_resources
        if (path := local_path(root, filename))
    ) + "</ul>"
    sections = (
        section("design", "背景と実験構成", design),
        settings_section(root, audits, config, profile),
        section("training", "9学習条件の設定・進捗・PPO指標", learning),
        geometry_section(root, geometry),
        section("pretraining", "SCS事前学習結果",
                "<h3>学習済み道路</h3>" + summary_table([row for row in pretraining_rows if row["classification"] == "seen"])
                + "<h3>未学習道路</h3>" + summary_table([row for row in pretraining_rows if row["classification"] == "unseen"])
                + checkpoint_comparisons_table([pair for pair in pairs if pair["map"] == "SCS"])),
        section("sxs", "SXSの8条件・初速と事前学習の効果", comparison),
        section("retention", "ファインチューニング後のSCS走行と汎化", retention),
        section("lane-stop", "指定車線維持と停止の評価", definition
                + summary_table([*pretraining_rows, *sxs_rows, *retention_rows], (
                    "strict_success_rate", "turn_stop_rate", "timeout_rate", "lateral_offset_rmse_m", "turn_enter_speed_kmh", "turn_min_speed_kmh",
                )) + "<h3>旋回前後の速度変化</h3>"
                + summary_table([*pretraining_rows, *sxs_rows, *retention_rows], (
                    "approach_speed_delta_kmh", "turn_enter_speed_kmh", "turn_min_speed_kmh",
                    "turn_mean_speed_kmh", "turn_exit_speed_kmh", "recovery_speed_delta_kmh",
                ))),
        section("controls", "操作と道路逸脱の実測", behavior_section(root, final)),
        rewards_section(root, phases, stops, plots, config),
        section("conclusion", "実測結果・考察・未解決事項", notes),
        section("csv", "集計データ", resources),
        section("reproduction", "再現方法と走行GIF", reproduction_steps(root, profile)),
    )
    navigation = (
        ("design", "実験構成"), ("settings", "実効設定"), ("training", "進捗"), ("geometry", "道路"),
        ("pretraining", "事前学習"), ("sxs", "SXS比較"), ("retention", "SCS再評価"),
        ("controls", "操作"), ("rewards", "報酬"), ("conclusion", "考察"), ("csv", "データ"), ("reproduction", "再現"),
    )
    return page(root, "MetaDrive × PPO SCS事前学習とSXS転移", REPORT, "".join(sections), progress, navigation)


def command_starts(path: Path) -> list[datetime]:
    if not path.is_file():
        return []
    # The orchestrator writes the ISO-8601 timestamp before each invocation.
    started = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            timestamp = line.strip().partition("  ")[0]
            try:
                moment = datetime.fromisoformat(timestamp)
            except ValueError:
                continue
            if moment.tzinfo is not None:
                started.append(moment)
    return started


def elapsed_workflow(root: Path) -> float | None:
    timestamps = command_starts(root / "commands/preflight.log")
    if not timestamps:
        return None
    started = min(timestamps)
    return (datetime.now(started.tzinfo) - started).total_seconds()


class LocalLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.anchors: set[str] = set()
        self.urls: list[str] = []
        self.gifs_by_case: dict[str, set[str]] = defaultdict(set)
        self.current_case: str | None = None
        self.base = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"):
            self.anchors.add(values["id"])
        if tag == "article":
            self.current_case = values.get("data-case-id")
        elif tag == "base":
            self.base = values.get("href", "")
        elif tag == "a" and values.get("href"):
            self.urls.append(values["href"])
        elif tag == "img" and values.get("src"):
            source = values["src"]
            self.urls.append(source)
            if self.current_case and source.lower().endswith(".gif"):
                self.gifs_by_case[self.current_case].add(source)

    def handle_endtag(self, tag: str) -> None:
        if tag == "article":
            self.current_case = None


def broken_links(root: Path, pages: list[Path], final_gifs: dict[str, str]) -> list[str]:
    parsed = {}
    for path in pages:
        page_parser = LocalLinks()
        page_parser.feed(path.read_text(encoding="utf-8"))
        parsed[path] = page_parser
    broken = set()
    for path, page_parser in parsed.items():
        base = urljoin(path.as_uri(), page_parser.base)
        for url in page_parser.urls:
            source = urlsplit(url)
            if source.scheme in {"http", "https"}:
                continue
            target = urlsplit(urljoin(base, url))
            local = Path(unquote(target.path))
            if target.scheme != "file" or _safe_relative(local, root) is None or not local.is_file():
                broken.add(f"{path.name} → {url}")
            elif target.fragment and local in parsed and unquote(target.fragment) not in parsed[local].anchors:
                broken.add(f"{path.name} → {url}")
    gallery = parsed[root / GALLERY]
    for identifier, expected in final_gifs.items():
        if expected not in gallery.gifs_by_case.get(identifier, set()):
            broken.add(f"{GALLERY}: {identifier} → {expected}")
    return sorted(broken)


def _usable_gif(root: Path, result: dict) -> str | None:
    path = local_path(root, result.get("gif"))
    if path is None or path.suffix.lower() != ".gif":
        return None
    from PIL import Image
    try:
        with Image.open(path) as image:
            if image.format != "GIF":
                return None
            image.load()
            image.verify()
    except (OSError, SyntaxError, ValueError):
        return None
    return _safe_relative(path, root)


def _completion_problems(
    root: Path, summaries: dict[str, dict], final: dict[str, dict], geometry: list[dict], gifs: dict[str, str],
) -> list[str]:
    problems = []
    preflight = read_json(root / "preflight" / "preflight.json")
    if preflight.get("status") != "passed":
        problems.append("Preflight has not passed")
    expected_geometry = {("SCS", str(seed)) for seed in SCS_SEEDS} | {("SXS", "0"), ("SXS", "1")}
    actual_geometry = {(row["map_name"], row["map_seed"]) for row in geometry}
    if actual_geometry != expected_geometry or any(
        not local_path(root, row.get("diagram")) or not local_path(root, row.get("geometry")) for row in geometry
    ):
        problems.append("Missing one or more road geometry diagrams")
    for model, summary in summaries.items():
        stage_steps = summary.get("actual_stage_timesteps") or 0
        target = 150_000 if model in C_IDS else 600_000
        if summary.get("status") != "success" or stage_steps < target or summary.get("smoke"):
            problems.append(f"Training incomplete: {model}")
        if not local_path(root, f"{model}/final.zip"):
            problems.append(f"Final model missing: {model}")
    for identifier, specification in expected_cases().items():
        result = final.get(identifier)
        if not result or result.get("status") != "success":
            problems.append(f"Final evaluation incomplete: {identifier}")
            continue
        model = specification["experiment_id"]
        if result.get("evaluation_episodes") != 1 or result.get("deterministic") is not True:
            problems.append(f"Expected one deterministic evaluation episode: {identifier}")
        if result.get("checkpoint") != f"{model}/final.zip":
            problems.append(f"Final evaluation did not use {model}/final.zip: {identifier}")
        if result.get("model_sha256") != summaries[model].get("model_sha256"):
            problems.append(f"Final evaluation model SHA differs from training output: {identifier}")
        for asset in ("trajectory_plot", "timeseries_plot", "step_trace"):
            if not local_path(root, result.get(asset)):
                problems.append(f"Missing {asset}: {identifier}")
        if identifier not in gifs:
            problems.append(f"Representative GIF absent or invalid: {identifier}")
    if len(set(gifs.values())) != len(gifs):
        problems.append("One or more final conditions refer to the same GIF file")
    return problems


def render_audits(markdown_files: list[Path]) -> list[Path]:
    if not markdown_files:
        return []
    from markdown import markdown

    pages = []
    for source in markdown_files:
        contents = source.read_text(encoding="utf-8")
        title = contents.splitlines()[0].removeprefix("# ")
        body = markdown(contents, extensions=("tables", "fenced_code"))
        destination = source.with_suffix(".html")
        _write_text(destination, f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escaped(title)}</title><style>{CSS}</style></head><body class="audit">
<header><nav><a href="analysis.html">分析レポート</a><a href="gifs.html">走行GIF比較</a>
<a href="{escaped(source.name)}">Markdown原本</a></nav></header>
<main>{body}</main></body></html>
""")
        pages.append(destination)
    return pages


def build_report(root: Path) -> dict:
    root = root.resolve()
    directory = root / "report"
    directory.mkdir(parents=True, exist_ok=True)
    final, diagnostics = evaluation_results(root)
    from .route_analysis import analyze as analyze_routes
    analyze_routes(root)
    summaries = {model: read_json(root / model / "training_summary.json") for model in MODEL_IDS}
    geometry = read_csv(root / "geometry" / "summary.csv")
    updates = [row for model in MODEL_IDS for row in read_csv(root / model / "ppo_updates.csv")]
    metric_names = metrics([*final.values(), *diagnostics])
    groups = rate_groups(final, metric_names)
    deltas = delta_table(final, diagnostics, metric_names)
    phases, stops = phase_comparisons([*final.values(), *diagnostics])
    reasons = training_termination_counts(root)
    config = stored_config(root)
    profile = archive_profile(root, config)
    audit_markdown, source_evidence = copy_audits(directory, config, profile)
    audits = render_audits(audit_markdown)
    write_report_csvs(directory, final, diagnostics, updates, groups, deltas, phases, stops, reasons)
    plots = build_plots(directory, updates, final, diagnostics, groups, phases)
    gifs = {identifier: path for identifier, result in final.items() if (path := _usable_gif(root, result))}
    trained = [
        model for model, summary in summaries.items()
        if summary.get("status") == "success" and not summary.get("smoke") and local_path(root, f"{model}/final.zip")
    ]
    progress = f"学習 {len(trained)}/9条件 · 最終評価 {len(final)}/33条件 · 走行GIF {len(gifs)}/33条件"
    environment = config.get("environment", {})
    mode = action_mode(environment)
    prediction_weight = environment.get("lookahead", {}).get("prediction_reward_weight")
    if prediction_weight is not None:
        progress = f"先読み誤差重み {prediction_weight} · " + progress
    if mode is not None:
        progress = f"{mode} · " + progress
    if any(summary.get("smoke") for summary in summaries.values()):
        progress = "短時間確認の出力 · " + progress
    pages = [root / REPORT, root / GALLERY]
    _write_text(pages[0], analysis_html(root, final, diagnostics, summaries, groups, deltas, phases, stops,
                                       geometry, plots, audits, progress, config, profile))
    _write_text(pages[1], gallery_html(root, final, diagnostics, progress))
    linked_pages = [*pages, *audits, *source_evidence]
    for relative in (WALKTHROUGH, WEIGHT_COMPARISON, ACTION_COMPARISON):
        if local_path(root, relative):
            linked_pages.append(root / relative)
    if geometry:
        linked_pages.append(root / "route_analysis/index.html")
    missing_links = broken_links(root, linked_pages, gifs)
    problems = _completion_problems(root, summaries, final, geometry, gifs)
    state = {
        "status": "complete" if not problems and not missing_links else "incomplete",
        "generated_at": datetime.now().astimezone().isoformat(),
        "completed_training_ids": trained, "expected_training_ids": list(MODEL_IDS),
        "evaluated_final_case_ids": sorted(final), "expected_final_case_ids": sorted(expected_cases()),
        "final_gifs": gifs, "diagnostic_evaluations": len(diagnostics),
        "broken_local_links": missing_links, "remaining": problems,
        "analysis_html": REPORT, "gif_gallery_html": GALLERY,
        "action_space": environment.get("action_space"),
        "prediction_reward_weight": prediction_weight,
        "profile_sha256": environment.get("source", {}).get("sha256"),
        "profile_toml": _safe_relative(profile, root) if profile is not None else None,
    }
    _write_text(directory / "report_status.json", json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--require-complete", action="store_true", help="Require all final runs and local media")
    args = parser.parse_args()
    status = build_report(args.output_root)
    print(json.dumps({key: status[key] for key in ("status", "analysis_html", "gif_gallery_html", "broken_local_links")}, ensure_ascii=False))
    if status["broken_local_links"]:
        parser.exit(1, "\n".join(status["broken_local_links"]) + "\n")
    if args.require_complete and status["status"] != "complete":
        parser.exit(1, "\n".join(status["remaining"]) + "\n")


if __name__ == "__main__":
    main()
