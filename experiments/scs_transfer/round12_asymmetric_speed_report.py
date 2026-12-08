"""Compare the Round 12 combined controls with asymmetric speed reward."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from html import escape
from itertools import product
from math import degrees, fsum, isclose, isfinite
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import median
from urllib.parse import quote

from input_attribution.reporting import _write_text
from project_paths import OUTPUT_DIR, PROJECT_ROOT

from .report_assets import write_csv
from .round8_settings import CHECKPOINTS, MAP_SEEDS
from .round12_combined_report import (
    CSS, DESTINATION as CONTROL_ROOT, DIRECTIONS, LABELS, MEDIA_TYPES, ORDINARY,
    _ImageSources, _digests, _gif_size, _matches_file, _ordinary_fields, _relative,
)
from .round12_comparison import OUTER_BY_EXIT, OUTER_BY_EXIT_DISTANCE, OUTER_BY_EXIT_STEP, OUTER_DISTANCE
from .round12_export import CONDITIONS, KEY, TRIALS, _gif_digest, _index, _read_csv, _read_json, _sha256
from .round12_report import EVENTS, VALUES


OUTPUT = OUTPUT_DIR / "round12_asymmetric_speed"
TREATMENT_DIR = "fixed15_heading_asymmetric"
TREATMENT_MODE = "roach_asymmetric"
CONTROL = "control"
TREATMENT = "treatment"
ARMS = {CONTROL: "①＋② 対称型", TREATMENT: "①＋②＋③ 非対称型"}
RUN_KEYS = tuple(product(CONDITIONS, TRIALS, MAP_SEEDS))
EPISODE_KEYS = tuple((*key, step) for key, step in product(RUN_KEYS, CHECKPOINTS))
PERIODS = {"final": "最終", "intermediate": "途中18時点"}
TURN_PASS = "turn_passed_in_target_lane"
ENTRY = "turn_entered"
OVERSPEED = "approach_10m_overspeed_kmh"
ENTRY_ERROR = "entry_signed_error_kmh"
STOP = "stopped_until_timeout"
DECEL = "first_deceleration_before_entry_distance_m"
CURVE_HEADING = "moving_on_curve_median_abs_heading_error_deg"
LINK_COLUMNS = ("ordinary_result", "step_trace", "effective_config", "gif_href")


@dataclass(frozen=True)
class Run:
    treatment: Path
    output: Path
    condition: str
    trial: str
    direction: str
    lambda_over: float


def _load_controls(root: Path, output: Path) -> list[dict]:
    path = root / "data/episodes.csv"
    indexed = _index(
        [row for row in _read_csv(path) if row["arm"] == "fixed15_heading"],
        KEY, {(*key[:3], str(key[3])) for key in EPISODE_KEYS}, path,
    )
    numbers = (*VALUES, "first_deceleration_distance_m", OUTER_DISTANCE, OUTER_BY_EXIT_DISTANCE, OUTER_BY_EXIT_STEP)
    episodes = []
    normalized_text = set()
    for key, archived in indexed.items():
        row = dict(archived)
        if (row["controller"] != ORDINARY or row["route_points"] != "15"
                or row["heading_reward_enabled"] != "True"
                or (row["is_final"] == "True") != (int(key[3]) == CHECKPOINTS[-1])):
            raise ValueError(f"{path}, {key}: expected the ordinary PPO control with 15 points and heading reward")
        for field in (*EVENTS, OUTER_BY_EXIT, "is_final", "goal", "heading_reward_enabled"):
            if row[field] not in ("True", "False", ""):
                raise ValueError(f"{path}, {key}: expected a boolean or a missing value for {field}")
            row[field] = None if row[field] == "" else row[field] == "True"
        for field in (*numbers, CURVE_HEADING):
            row[field] = float(row[field]) if row[field] else None
        for field in LINK_COLUMNS:
            link = (root / row[field]).resolve()
            if not link.is_file():
                raise FileNotFoundError(link)
            digest = row["gif_sha256" if field == "gif_href" else f"{field}_sha256"]
            if not _matches_file(link, digest, normalized_text):
                raise ValueError(f"{link}: archived evidence differs from its published digest")
            row[field] = _relative(link, output)
        row.update(phase="asymmetric_speed", arm=CONTROL, x_timesteps=int(key[3]), source_origin="archived",
                   route_points=15, speed_reward_mode="roach", speed_reward_lambda_over=0.0)
        episodes.append(row)
    return episodes


def _check_speed_terms(rows: list[dict], result: dict, config: dict, path: Path, lambda_over: float) -> dict:
    env = config["environment"]
    vmax = env["speed_reward_reference_kmh"] / 3.6
    weight = env["host"]["speed_reward"]
    if not isfinite(vmax) or vmax <= 0:
        raise ValueError(f"{path}: expected positive normalization speed")
    deltas = []
    for row in rows[1:]:
        details = row["speed_reward_details"]
        target = details["desired_speed_mps"]
        if target is None:
            if details["skip_reason"] is None or details["weighted_reward"] != 0 or row["reward_speed"] != 0:
                raise ValueError(f"{path}, step {row['step']}: expected a skipped speed term")
            continue
        error = details["actual_speed_mps"] - target
        base = weight * (1 - abs(error) / vmax)
        additional = -weight * lambda_over * max(error, 0) / vmax
        expected = base + additional
        if not all(isclose(value, expected, rel_tol=0, abs_tol=1e-8)
                   for value in (details["weighted_reward"], row["reward_speed"])):
            raise ValueError(f"{path}, step {row['step']}: speed term differs from the asymmetric formula")
        deltas.append(additional)
    applied = [row["reward_speed"] for row in rows[1:]]
    if not isclose(fsum(applied), result["episodes"][0]["reward_speed"], rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"{path}: speed term totals differ between the trace and evaluation")
    return {"speed_reward_samples": len(deltas), "additional_overspeed_penalty_points": fsum(deltas)}


def _collect_treatment(run: Run) -> list[dict]:
    from .from_rest_budget_evaluate import _initial_policy_digest
    from .round12_branch_frames import course_geometry, render_trace
    from .round12_comparison import Source, _audit_heading_trace, _load_ordinary, _metrics_with_outer_departure
    from .run_round9 import TARGET_LANES

    trial = run.treatment / run.condition / run.trial
    episodes = []
    for step in CHECKPOINTS:
        source = Source(trial, trial, run.condition, run.trial, run.direction, step, 15, "new",
                        speed_reward_mode=TREATMENT_MODE, speed_reward_lambda_over=run.lambda_over)
        config = source.run / "effective_config.json"
        result, rows = _load_ordinary(source)
        trace = trial / result["step_trace"]
        heading = _audit_heading_trace(rows, result, trace, enabled=True)
        curve_errors = [degrees(abs(row["heading_reward_details"]["heading_error_rad"])) for row in rows[1:]
                        if row["heading_reward_details"]["applied"] and row["turn_footprint"] and row["speed_kmh"] > 1]
        speed = _check_speed_terms(rows, result, _read_json(config), trace, run.lambda_over)
        metrics = _metrics_with_outer_departure(rows, result, source)
        if result["gif"]:
            gif, kind = trial / result["gif"], "metadrive_render"
        else:
            gif = (run.output / "media"
                   / f"{run.condition}-{run.trial}-{run.direction}-{step:08d}-{_sha256(trace)[:16]}.gif")
            if not gif.is_file():
                geometry = course_geometry(source.profile, source.run / "final.zip", run.direction,
                                           MAP_SEEDS[run.direction], TARGET_LANES[run.direction])
                temporary = gif.with_name(f".{gif.stem}-{os.getpid()}.tmp.gif")
                label = f"{run.condition}  {run.trial}  {run.direction}  {step:,} steps  |  Asymmetric speed"
                try:
                    render_trace(temporary, rows, geometry, dt=result["control_dt_s"], label=label)
                    temporary.replace(gif)
                finally:
                    temporary.unlink(missing_ok=True)
            kind = "measured_trace"
        record = {
            "phase": "asymmetric_speed", "arm": TREATMENT, "condition": run.condition, "trial": run.trial,
            "direction": run.direction, "x_timesteps": step, "is_final": step == CHECKPOINTS[-1],
            "case_id": result["case_id"],
            "route_points": 15, "source_origin": "new", "heading_reward_enabled": True, "controller": ORDINARY,
            "speed_reward_mode": TREATMENT_MODE, "speed_reward_lambda_over": run.lambda_over,
            "checkpoint_zip_sha256": result["model_sha256"], "profile_sha256": result["profile_sha256"],
            "ordinary_result": _relative(source.result, run.output), "step_trace": _relative(trace, run.output),
            "effective_config": _relative(config, run.output), "effective_config_sha256": _sha256(config),
            "initial_policy_sha256": _initial_policy_digest(source.initialization),
            "gif_href": _relative(gif, run.output), "gif_kind": kind,
            "moving_on_curve_samples": len(curve_errors),
            CURVE_HEADING: median(curve_errors) if curve_errors else None,
            **_ordinary_fields(rows), **metrics, **heading, **speed,
        }
        episodes.append(_digests(record, source.result, trace, gif))
    return episodes


def _audit_configs(groups: dict, output: Path) -> list[dict]:
    from .compare_weights import _different_fields

    audits = []
    for key in RUN_KEYS:
        paired = groups[(*key, CHECKPOINTS[-1])]
        before, after = (paired[arm] for arm in ARMS)
        configs = []
        for row in (before, after):
            path = (output / row["effective_config"]).resolve()
            # _read_json caches the result for other checks.
            saved = _read_json(path)
            env = saved["environment"]
            if env["speed_reward_mode"] != row["speed_reward_mode"]:
                raise ValueError(f"{path}: unexpected speed mode")
            configs.append({
                **{field: value for field, value in saved.items() if field not in ("profile", "environment")},
                "environment": {
                    **{field: value for field, value in env.items()
                       if field not in ("source", "speed_reward_mode", "speed_reward_lambda_over")},
                    "source": {field: value for field, value in env["source"].items() if field != "path"},
                },
            })
        differences = _different_fields(*configs)
        if differences:
            raise ValueError(f"{key}: effective configurations differ beyond speed reward: {', '.join(differences)}")
        audits.append({
            **dict(zip(KEY[:3], key, strict=True)),
            "control_effective_config": before["effective_config"],
            "treatment_effective_config": after["effective_config"],
            "control_initial_policy_sha256": before["initial_policy_sha256"],
            "treatment_initial_policy_sha256": after["initial_policy_sha256"],
            "initial_policy_sha256_matches": before["initial_policy_sha256"] == after["initial_policy_sha256"],
        })
    return audits


def _gallery(groups: dict, output: Path) -> str:
    title = "Round 12③ 速度超過の追加減点・走行GIF"
    overview = quote(_relative(PROJECT_ROOT / "docs/round12_report.html", output), safe="/._-")
    html = [f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>{CSS}
.cards{{grid-template-columns:repeat(2,minmax(0,1fr))}}
.group h4{{font-size:1rem;margin:0 0 6px}}
.overview{{border-collapse:collapse;margin:.75rem 0;text-align:left}}
.overview caption{{text-align:left;font-weight:700}}
.overview th,.overview td{{border-bottom:1px solid #d5dce5;padding:.35rem .6rem}}
.overview td{{white-space:nowrap}}
@media(max-width:520px){{.cards{{grid-template-columns:minmax(0,1fr)}}}}
</style></head><body>
<header><h1>{title}</h1>
<p>両方とも固定距離の経路点15点と向き報酬を使う。同じ試験、方向、学習時点の対称型と非対称型を順に並べた。</p>
<p>PPOが操舵とペダルを操作した。各条件名に示す重みは予測位置ペナルティの係数である。</p>
<nav><a href="#final">最終方策</a><a href="#intermediate">学習途中</a>
<a href="{overview}">Round 12総括</a><a href="report.md">③の結果レポート</a><a href="data/episodes.csv">走行別データ</a></nav>
<table class="overview"><caption>指定車線を保ったカーブ出口通過（対称型 → 非対称型）</caption>
<thead><tr><th scope="col">時間先読み</th><th scope="col">最終</th><th scope="col">学習途中</th></tr></thead><tbody>"""]
    for condition in CONDITIONS:
        cutoffs = []
        for steps in (CHECKPOINTS[-1:], CHECKPOINTS[:-1]):
            rows = [groups[(condition, *key)] for key in product(TRIALS, MAP_SEEDS, steps)]
            cutoffs.append(" → ".join(f"{sum(r[arm][TURN_PASS] for r in rows)}/{len(rows)}" for arm in ARMS))
        html.append(f'<tr><th scope="row">{LABELS[condition]}</th><td>{cutoffs[0]}</td><td>{cutoffs[1]}</td></tr>')
    html.append("</tbody></table></header><main>")
    for period, steps in (("final", CHECKPOINTS[-1:]), ("intermediate", CHECKPOINTS[:-1])):
        html.append(f'<section id="{period}"><h2>{PERIODS[period]}</h2>')
        html.append('<nav>' + "".join(f'<a href="#{period}-{condition}">{LABELS[condition]}</a>'
                                    for condition in CONDITIONS) + "</nav>")
        for condition in CONDITIONS:
            html.append(f'<section id="{period}-{condition}"><h3>{LABELS[condition]}</h3>')
            for trial, direction, step in product(TRIALS, MAP_SEEDS, steps):
                label = f"試験{trial}・{DIRECTIONS[direction]}　学習{step:,}ステップ"
                html.append(f'<section class="group"><h4>{label}</h4><div class="cards">')
                for arm, arm_label in ARMS.items():
                    row = groups[(condition, trial, direction, step)][arm]
                    href = quote(row["gif_href"], safe="/._-")
                    width, height = _gif_size(output / row["gif_href"])
                    passed = row[TURN_PASS]
                    outcome = "指定車線を維持してカーブ出口を通過" if passed else "指定車線を維持した出口通過なし"
                    state = "pass" if passed else "outcome"
                    alt = escape(f"{LABELS[condition]}　{label}　{arm_label}　{outcome}", quote=True)
                    details = [
                        f"10 m手前の目標超過 {_measurement(row[OVERSPEED])} km/h" if row[OVERSPEED] is not None
                        else "10 m手前の超過量は計測なし",
                        "停止時間切れ" if row[STOP] else "ゴール到達" if row["goal"] else None,
                        MEDIA_TYPES[row["gif_kind"]],
                    ]
                    html.append(f'<figure data-arm="{arm}" data-step="{step}">'
                                f'<a class="shot" href="{href}"><img src="{href}" width="{width}" height="{height}" '
                                f'loading="lazy" alt="{alt}"></a><figcaption><strong>{arm_label}</strong>'
                                f'<span class="{state}">{outcome}</span>'
                                f'<small>{" ／ ".join(text for text in details if text)}</small></figcaption></figure>')
                html.append("</div></section>")
            html.append("</section>")
        html.append("</section>")
    html.append("</main></body></html>")
    return "\n".join(html) + "\n"


def _measurement(value: float | None, count: int | None = None) -> str:
    if value is None:
        return "—"
    number = f"{value:.1f}"
    return number if count is None else f"{number}（{count}件）"


def _findings(pairs: list[dict]) -> str:
    lines = []
    paired_medians = []
    for period, label in PERIODS.items():
        cohort = [row for row in pairs if row["period"] == period]
        stops = [sum(row[f"{STOP}_{arm}"] for row in cohort) for arm in ARMS]
        entrances = [sum(row[f"{ENTRY}_{arm}"] for row in cohort) for arm in ARMS]
        overspeeds = [[row[f"{OVERSPEED}_{arm}"] for row in cohort
                       if row[f"{OVERSPEED}_{arm}"] is not None] for arm in ARMS]
        speed = " → ".join(_measurement(median(group), len(group)) if group else "—" for group in overspeeds)
        lines.append(
            f"- {label}の全{len(cohort)}走行では、入口に到達した走行が{entrances[0]} → {entrances[1]}件、"
            f"停止時間切れが{stops[0]} → {stops[1]}件だった。計測できた走行での"
            f"入口10 m手前の超過量中央値は {speed} km/h だった。"
        )
        differences = [row[f"{OVERSPEED}_delta"] for row in cohort if row[f"{OVERSPEED}_delta"] is not None]
        paired_medians.append((median(differences) if differences else None, len(differences)))
    if all(value is not None for value, _ in paired_medians):
        (final_change, final_n), (intermediate_change, intermediate_n) = paired_medians
        lines.append(
            "- 両設定で入口10 m手前まで届いた組での超過量の差は、中央値で"
            f"最終 {final_change:+.2f} km/h（{final_n}組）、途中 {intermediate_change:+.2f} km/h（{intermediate_n}組）だった。"
            + ("最終では超過量が減った。途中は逆に増えた。"
               if final_change < 0 < intermediate_change else "")
        )
    final = [r for r in pairs if r["period"] == "final" and r[f"{TURN_PASS}_treatment"]]
    if final:
        checkpoints = "、".join(f"{LABELS[r['condition']]}の試験{r['trial']}・{DIRECTIONS[r['direction']]}" for r in final)
        lines.append(f"- 非対称型の最終方策で指定車線を維持した通過を確認したのは、{checkpoints}だった。")
    success_directions = {row["direction"] for row in pairs if row[f"{TURN_PASS}_treatment"]}
    if len(success_directions) == 1:
        direction, = success_directions
        lines.append(f"- 非対称型の車線維持通過は、最終と途中を合わせて{DIRECTIONS[direction]}に限られた。")
    angles = []
    for direction in MAP_SEEDS:
        cohorts = [
            [row[f"{CURVE_HEADING}_{arm}"] for row in pairs if row["period"] == "final"
             and row["direction"] == direction and row[f"{CURVE_HEADING}_{arm}"] is not None]
            for arm in ARMS
        ]
        measured = " → ".join(_measurement(median(group), len(group)) if group else "—" for group in cohorts)
        angles.append(f"{DIRECTIONS[direction]}で {measured} 度")
    lines.append("- 最終方策で曲線上を1 km/h超で走っている間の、車体と経路接線の向きのずれは、"
                 + "、".join(angles) + "だった。各走行の誤差の中央値から、計測できた走行間の中央値を求めた。")
    return "\n".join(lines)


def _report(summary: list[dict], audits: list[dict], pairs: list[dict], lambda_over: float) -> str:
    from .round12_report import _table

    summary_by_key = {(r["condition"], r["period"], r["direction"], r["arm"]): r for r in summary if not r["trial"]}
    counts_table = []
    approach_table = []
    for condition, period in product(CONDITIONS, PERIODS):
        for direction in (None, *MAP_SEEDS):
            c, t = (summary_by_key[condition, period, direction, arm] for arm in ARMS)
            def arrow(field: str) -> str:
                return f"{c[field]} → {t[field]}"

            label = (LABELS[condition], PERIODS[period], DIRECTIONS.get(direction, "右左折計"), c["episodes"])
            counts_table.append((*label, arrow(TURN_PASS), arrow(ENTRY), arrow("goal"),
                                 arrow("first_departure_outer"), arrow(STOP)))
            approach_table.append((
                *label, arrow("reached_10m"),
                " → ".join(f"{r['approach_10m_overspeed']}/{r['reached_10m']}" if r["reached_10m"] else "—"
                           for r in (c, t)),
                *(" → ".join(_measurement(r[f"{field}_median"], r[f"{field}_n"]) for r in (c, t))
                  for field in (OVERSPEED, "entry_speed_kmh", ENTRY_ERROR, DECEL)),
            ))
    paired_table = []
    for condition, period in product(CONDITIONS, PERIODS):
        cohort = [r for r in pairs if r["condition"] == condition and r["period"] == period]
        differences = [r[f"{OVERSPEED}_delta"] for r in cohort if r[f"{OVERSPEED}_delta"] is not None]
        paired_table.append((LABELS[condition], PERIODS[period], len(differences),
                             _measurement(median(differences) if differences else None),
                             sum(r[f"{TURN_PASS}_treatment"] and not r[f"{TURN_PASS}_control"] for r in cohort),
                             sum(r[f"{TURN_PASS}_control"] and not r[f"{TURN_PASS}_treatment"] for r in cohort)))
    final_pass, intermediate_pass = [
        " → ".join(str(sum(summary_by_key[condition, period, None, arm][TURN_PASS] for condition in CONDITIONS))
                   for arm in ARMS) for period in PERIODS
    ]
    same = sum(row["initial_policy_sha256_matches"] for row in audits)
    initialization = (
        f"保存した実効設定で速度報酬以外の学習設定を照合した。初期方策の重みが一致した組は {same}/{len(audits)} 組だった。"
    )
    if same < len(audits):
        initialization += "比較には初期重みの違いも含まれる。"
    return "\n\n".join((
        "# Round 12③　速度超過の追加減点",
        f"指定車線を維持したカーブ出口通過は、対称型から非対称型に変えると、"
        f"最終12走行で **{final_pass}件**、途中216走行で **{intermediate_pass}件**だった。"
        "停止や入口未達を含む全評価走行を分母とした。[比較GIF一覧](gifs.html)",
        "## 実験条件",
        "Round 12①＋②で使った固定距離の経路点15点と向きの減点を両方とも使った。"
        "向きの減点は、車体と経路接線の向きが1 radずれるごとに0.05点である。"
        "速度報酬の超過側だけを変えて、PPOが減速を学ぶと車線維持通過が増えるかを調べた。"
        "各条件で試験A・Dと右折・左折の組み合わせを各622,592ステップ学習した。"
        "対称型には、既報の①＋②を使った学習と評価を再利用した。"
        "最終方策と途中18時点で、初速0 km/hから決定論的に1走行ずつ評価した。"
        "PPOの入力には実速度を含む。現在位置の目標速度は速度報酬で使う。"
        "ゴールへの到達報酬はMetaDrive標準の＋10点である。"
        "評価ではすべてPPOがアクセル・ブレーキ・操舵を操作した。",
        "各表の時間先読み欄に示す重みは予測位置ペナルティの係数である。",
        "速度報酬の式は、実速度を $v$、現行の目標速度を $v_{\\rm ref}$、差を $e=v-v_{\\rm ref}$ とすると、"
        f"$0.1[1-(|e|+{lambda_over:g}\\max(e,0))/60]$ 点である。速度はすべて km/h で表す。"
        "分母の60 km/hは速度差の正規化に使う。",
        f"今回の追加係数は {lambda_over:g} で、速度差1 km/hあたりの減点は超過側で不足側の {1 + lambda_over:g} 倍となる。"
        f"目標より10 km/h速いときの追加減点は1ステップで {0.1 * lambda_over * 10 / 60:.4f} 点になる。"
        "目標速度以下の点数は対称型と同じである。",
        "係数1を既報の対照ログに当てはめると、実速が1 km/hを超え、かつ目標速度を超えたステップでの"
        "追加減点の中央値は、1秒先で0.0220点、5秒先で0.0277点、1〜5秒先で0.0340点だった。"
        "実速が1 km/hを超えたすべてのステップでの進捗点の中央値は、同じ順で0.1086点、0.0721点、0.0701点だった。"
        "超過側の減点を2倍にしたときも、3条件で追加減点の中央値が進捗点の中央値を下回るため、係数1を選んだ。"
        "処置後も停止中に正の速度点が残る場合があるため、入口への到達と停止時間切れも確認した。",
        initialization +
        "途中の走行は同じ学習の保存時点を使った。方向ごとの評価コースは各1本である。"
        "[学習設定と初期重みの照合](data/config_comparison.csv)",
        _table(("設定例", "speed_reward_mode", "speed_reward_lambda_over"), (
            ("既存の対照", "`roach`", "省略"),
            ("新しい式の対称型（対照と同値）", "`roach_asymmetric`", "`0`"),
            ("今回の非対称型", "`roach_asymmetric`", f"`{lambda_over:g}`"),
        )),
        "## 通過・逸脱・停止",
        "各値は対称型 → 非対称型を示す。「初回外側逸脱」は、カーブ出口までの最初の車線逸脱が"
        "曲がる方向の外側に出た走行を数える。出口未通過の走行は終了までを確認した。",
        _table(("時間先読み", "時点", "方向", "各設定の走行数", "車線維持通過", "入口到達", "ゴール到達",
                "初回外側逸脱", "停止時間切れ"), counts_table),
        "## 進入前の減速と速度",
        "速度は km/h、減速位置は入口までの経路に沿った距離を m で示す。速度と距離は中央値を示す。"
        "括弧内は計測できた走行数である。10 m手前の超過量には超過しなかった走行の 0 km/h も入る。"
        "入口での速度差は実速度から目標速度を引いた値である。初減速位置は入口前に最初の減速を確認した走行で求めた。",
        _table(("時間先読み", "時点", "方向", "各設定の走行数", "10 m手前到達", "10 m手前の超過/到達",
                "10 m手前の超過量", "入口の実速度", "入口の速度差", "入口前の初減速位置"), approach_table),
        "## 同じ試験・方向・学習時点の比較",
        "速度の差は、両方で10 m手前に到達した組に限り、非対称型の超過量から対称型の超過量を引いた。"
        "通過の増減には、片方または両方で入口に到達しなかった組も含めた。",
        _table(("時間先読み", "時点", "両方到達した組", "超過量の差の中央値（km/h）",
                "新たに通過した組", "通過しなくなった組"), paired_table),
        "## 到達・速度・停止を合わせた結果",
        _findings(pairs),
        "速度の中央値は計測できた走行の値である。カーブ手前で止まった走行は、全走行の通過件数と停止時間切れの件数に反映する。",
        "[走行別データ](data/episodes.csv) ／ [集計](data/summary.csv) ／ [組ごとの差](data/paired.csv)",
    )) + "\n"


def build(control: Path, output: Path, *, lambda_over: float, jobs: int) -> int:
    from .round12_comparison import _summarize

    if not isfinite(lambda_over) or lambda_over <= 0:
        raise ValueError("The treatment requires a positive and finite lambda_over.")
    if output.is_relative_to(control) or control.is_relative_to(output):
        raise ValueError("The report output and the control archive must use separate directories.")
    (output / "media").mkdir(parents=True, exist_ok=True)
    controls = _load_controls(control, output)
    runs = [Run(output / TREATMENT_DIR, output, *key, lambda_over) for key in RUN_KEYS]
    episodes = list(controls)
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        for completed, rows in enumerate(pool.map(_collect_treatment, runs), start=1):
            episodes.extend(rows)
            print(f"Verified and rendered {completed}/{len(runs)} training runs", flush=True)
    indexed = _index(episodes, (*KEY, "arm"), {(*key, arm) for key, arm in product(EPISODE_KEYS, ARMS)}, output)
    groups = {key: {arm: indexed[(*key, arm)] for arm in ARMS} for key in EPISODE_KEYS}
    audits = _audit_configs(groups, output)
    summary = _summarize(episodes)
    for row in summary:
        row["goal"] = sum(r["goal"] for r in episodes if r["arm"] == row["arm"]
                          and r["condition"] == row["condition"]
                          and (row["trial"] is None or row["trial"] == r["trial"])
                          and (row["direction"] is None or row["direction"] == r["direction"])
                          and (row["period"] == "all" or r["is_final"] == (row["period"] == "final")))
    pairs = []
    for key, pair in groups.items():
        c, t = pair[CONTROL], pair[TREATMENT]
        delta = None if c[OVERSPEED] is None or t[OVERSPEED] is None else t[OVERSPEED] - c[OVERSPEED]
        pairs.append({
            **dict(zip(KEY, key, strict=True)), "period": "final" if c["is_final"] else "intermediate",
            **{f"{field}_{arm}": r[field] for arm, r in pair.items()
               for field in (TURN_PASS, ENTRY, "goal", "reached_10m", OVERSPEED, ENTRY_ERROR,
                             "first_deceleration_distance_m", "first_departure_outer", STOP, CURVE_HEADING)},
            f"{OVERSPEED}_delta": delta,
        })
    gallery = _gallery(groups, output)
    parser = _ImageSources()
    parser.feed(gallery)
    expected = Counter(quote(row["gif_href"], safe="/._-") for row in episodes)
    if parser.sources != expected:
        raise ValueError("The GIF gallery differs from the saved comparisons.")
    for row in episodes:
        if _gif_digest(output / row["gif_href"]) != row["gif_sha256"]:
            raise ValueError(f"{row['gif_href']}: the GIF differs from the recorded digest.")
    write_csv(output / "data/episodes.csv", episodes, (*KEY, "arm", "is_final", TURN_PASS))
    write_csv(output / "data/summary.csv", summary, ("condition", "arm", "period", "trial", "direction", "episodes"))
    write_csv(output / "data/paired.csv", pairs, KEY)
    write_csv(output / "data/config_comparison.csv", audits, KEY[:3])
    _write_text(output / "report.md", _report(summary, audits, pairs, lambda_over))
    _write_text(output / "gifs.html", gallery)
    return len(episodes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=CONTROL_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--lambda-over", type=float, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1")
    count = build(args.control.resolve(), args.output.resolve(), lambda_over=args.lambda_over, jobs=args.jobs)
    print(f"Verified {count} evaluations and wrote {args.output / 'gifs.html'}")


if __name__ == "__main__":
    main()
