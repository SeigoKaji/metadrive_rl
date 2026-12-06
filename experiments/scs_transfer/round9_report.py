"""Render a standalone HTML comparison from the saved Round 9 evaluations."""

from __future__ import annotations

import argparse
from base64 import b64encode
import csv
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from itertools import takewhile
import json
import math
import os
from pathlib import Path
from statistics import fmean
from urllib.parse import quote

from input_attribution.reporting import _write_text

from .compare_weights import _trace
from .report import CSS, REASONS, escaped, local_path, paragraph, section, table
from .report_assets import PROJECT, read_json
from .round8_settings import CHECKPOINTS, MAP_SEEDS, REQUESTED_TIMESTEPS
from .run_round9 import DEFAULT_OUTPUT, NO_LATERAL_OUTPUT, _evaluations_complete
from .telemetry import REWARD_TERMS, STOP_SECONDS, STOP_SPEED_KMH, _turn_crossing


DEFAULT_HTML = PROJECT / "docs/round9_report.html"
DEFAULT_GIFS = PROJECT / "docs/round9_gifs.html"
MODES = {"legacy": "従来の速度報酬", "roach": "Roach"}
DIRECTIONS = {"X-R": "右折 X-R", "X-L": "左折 X-L"}
ROUTE_POINTS = [5, 25, 50, 75, 100]
ROUND8_SPEED_REWARD_WEIGHT = 0.1
CONTROLLERS = {"stopped": "停止", "tracking_15_kmh": "経路追従・目標15 km/h"}


@dataclass
class Evaluation:
    filename: Path
    result: dict
    rows: list[dict]

    @property
    def episode(self) -> dict:
        return self.result["episodes"][0]

    @property
    def progress(self) -> float:
        before_departure = takewhile(lambda row: row["in_target_lane"], self.rows)
        return max(row["route_s_m"] for row in before_departure) - self.rows[0]["route_s_m"]

    @property
    def peak_speed(self) -> float:
        return max(row["speed_kmh"] for row in self.rows)

    @property
    def outcome(self) -> str:
        reason = self.episode["termination_reason"]
        if self.episode["stopped_until_timeout"]:
            return "停止したまま時間切れ"
        return "ゴール到達" if reason == "success" else REASONS.get(reason, reason)


@dataclass
class Run:
    mode: str
    direction: str
    directory: Path
    config: dict
    summary: dict
    evaluations: dict[int, Evaluation]
    no_lateral: bool = False

    @property
    def final(self) -> Evaluation | None:
        return self.evaluations.get(CHECKPOINTS[-1])

    @property
    def root(self) -> Path:
        return self.directory.parents[1]

    @property
    def label(self) -> str:
        if self.mode == "legacy":
            return MODES[self.mode]
        return "Roach（横加速度ペナルティなし）" if self.no_lateral else "Roach（横加速度ペナルティあり）"


def _load_run(root: Path, mode: str, direction: str, *, no_lateral: bool = False) -> Run:
    seed = MAP_SEEDS[direction]
    directory = root / mode / direction
    config = read_json(directory / "effective_config.json")
    summary = read_json(directory / "training_summary.json")
    run = Run(mode, direction, directory, config, summary, {}, no_lateral)
    if not config:
        return run
    env = config["environment"]
    start_lane = env.get("start_lane_observation", False)
    observation_size = 280 if start_lane else 277
    lateral_weight = 0.0 if no_lateral else 0.1
    if (
        config["smoke"] or config["requested_total_timesteps"] != REQUESTED_TIMESTEPS
        or env["speed_reward_mode"] != mode or env["spawn_speed_kmh"] != 0
        or env["road_speed_limit_kmh"] != 60 or env["speed_reward_reference_kmh"] != 60
        or env["host"]["vehicle_config"]["max_speed_km_h"] != 80
        or env["host"]["speed_reward"] != ROUND8_SPEED_REWARD_WEIGHT
        or env["lookahead"]["lateral_accel_weight"] != lateral_weight
        or env["lookahead"]["max_lateral_accel"] != 0.8
        or env["observation_space"]["shape"] != [observation_size]
        or env["route_points"]["distances_m"] != ROUTE_POINTS or env["scenario_seeds"] != [seed]
        or config["transfer"]["source_model_sha256"] is not None
    ):
        raise ValueError(f"{directory}: Round 9の実行時設定が比較条件と一致しません")
    for step in CHECKPOINTS:
        suffix = "" if step == CHECKPOINTS[-1] else f"-{step:08d}"
        case = f"{direction}-X-{seed}-{mode}{suffix}"
        path = root / "evaluation" / case / "result.json"
        result = read_json(path)
        if not result:
            continue
        rows = _trace(root, result)
        if (
            not rows or len(rows) < 2 or rows[0]["speed_kmh"] != 0 or not rows[0]["in_target_lane"]
            or result["status"] != "success" or result["case_id"] != case or result["map_seed"] != seed
            or result["speed_reward_mode"] != mode or result["x_timesteps"] != step
            or result["profile_sha256"] != env["source"]["sha256"]
            or result["evaluation_episodes"] != 1 or result["deterministic"] is not True
            or result["road_speed_limit_kmh"] != 60 or result["speed_reward_reference_kmh"] != 60
            or result["vehicle_max_speed_kmh"] != 80
            or result.get("start_lane_observation", False) != start_lane
            or no_lateral and any(row["reward_lateral_accel"] not in (None, 0.0) for row in rows)
            or any((row["road_speed_limit_kmh"], row["vehicle_max_speed_kmh"]) != (60, 80) for row in rows)
            or step == CHECKPOINTS[-1] and result["model_sha256"] != summary.get("model_sha256")
            or len(result["initial_observation"]) != observation_size
        ):
            raise ValueError(f"{path}: 評価結果が学習条件または実測の初期状態と一致しません")
        ledger = read_json(directory / "checkpoints" / f"{step:08d}.json")
        if result["model_sha256"] != ledger.get("model_sha256"):
            raise ValueError(f"{path}: 評価に使用したチェックポイントが一致しません")
        run.evaluations[step] = Evaluation(path, result, rows)
    return run


def _check_pair(first: Run, second: Run) -> None:
    if not (first.config and second.config):
        return
    configs = []
    initializations = []
    for run in (first, second):
        config = deepcopy(run.config)
        config.pop("profile")
        env = config["environment"]
        env["source"].pop("path")
        if second.no_lateral:
            env["source"].pop("sha256")
            env["lookahead"].pop("lateral_accel_weight")
        else:
            env.pop("speed_reward_mode")
        configs.append(config)
        initializations.append(read_json(run.directory / "initialization.json"))
        if run.summary.get("status") == "success" and (
            run.summary["actual_stage_timesteps"] != CHECKPOINTS[-1]
            or run.summary["checkpoints"] != list(CHECKPOINTS)
        ):
            raise ValueError(f"{run.directory}: 学習遷移数または評価時点が一致しません")
    if configs[0] != configs[1]:
        raise ValueError(f"{first.direction}: 比較対象の実行時設定が一致しません")
    if not all(initializations) or initializations[0] != initializations[1]:
        raise ValueError(f"{first.direction}: 両条件の初期方策が異なります")
    for step in first.evaluations.keys() & second.evaluations.keys():
        columns = ("initial_observation", "evaluation_seed", "target_lane_number", "control_dt_s")
        if any(first.evaluations[step].result[key] != second.evaluations[step].result[key] for key in columns):
            raise ValueError(f"{first.direction} step {step}: 両条件の評価初期状態が異なります")


def _values(*items) -> list[str]:
    return [escaped("未確認" if item is None else item) for item in items]


def _number(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:,.{digits}f}"


def _page_link(destination: Path, path: Path, label: str) -> str:
    relative = quote(Path(os.path.relpath(path, destination.parent)).as_posix())
    return f'<a href="{escaped(relative)}">{escaped(label)}</a>'


def _link(destination: Path, path: Path, label: str) -> str:
    return _page_link(destination, path, label) if path.is_file() else ""


def _milestones(evaluation: Evaluation) -> tuple[str, str, str]:
    full_entry, full_passage = _turn_crossing(evaluation.rows)
    entry, passage = _turn_crossing(list(takewhile(lambda row: row["in_target_lane"], evaluation.rows)))
    episode = evaluation.episode
    return tuple("車線維持" if within else "達成" if overall else "未達" for within, overall in (
        (entry is not None, full_entry is not None), (passage is not None, full_passage is not None),
        (episode["success"] and not episode["lane_departure"], episode["success"]),
    ))


def _final_table(destination: Path, runs: list[Run]) -> str:
    rows = []
    for run in runs:
        labels = _values(DIRECTIONS[run.direction], run.label)
        evaluation = run.final
        if evaluation is None:
            rows.append(labels + _values(*([None] * 9), ""))
            continue
        episode = evaluation.episode
        final_links = [_link(destination, evaluation.filename, "評価JSON")]
        for key, name in (("gif", "走行GIF"), ("timeseries_plot", "速度・操作"), ("trajectory_plot", "軌跡"),
                          ("step_trace", "ステップ記録")):
            if filename := evaluation.result.get(key):
                final_links.append(_link(destination, run.root / filename, name))
        rows.append(labels + _values(
            _number(evaluation.progress), f"{evaluation.rows[1]['requested_action'][0]:+.3f}",
            _number(evaluation.peak_speed), *_milestones(evaluation),
            "あり" if episode["lane_departure"] else "なし",
            _number(episode["episode_time_s"], 1), evaluation.outcome,
        ) + [" · ".join(filter(None, final_links))])
    return table(("コース", "条件", "車線内進捗 (m)", "初回操舵", "最高速度 (km/h)", "旋回進入", "旋回通過",
                  "ゴール", "車線逸脱", "走行時間 (秒)", "終了理由", "記録"), rows)


def _checkpoints(destination: Path, groups: list[tuple[Run, ...]]) -> str:
    panels = []
    for group in groups:
        rows = []
        for step in CHECKPOINTS:
            evaluations = [run.evaluations.get(step) for run in group]
            if not any(evaluations):
                continue
            cells = _values(f"{step:,}")
            for value in evaluations:
                cells.extend(
                    _values(None, None) if value is None else [
                        _link(destination, value.filename, _number(value.progress)), escaped(value.outcome),
                    ]
                )
            rows.append(cells)
        title = escaped(DIRECTIONS[group[0].direction])
        count = len(set.intersection(*(set(run.evaluations) for run in group)))
        headers = ("学習遷移数", *(column for run in group for column in (f"{run.label}の進捗 (m)", "終了理由")))
        panels.append(f"<details><summary>{title}の途中・最終評価（対応 {count}/{len(CHECKPOINTS)} 時点）</summary>"
                      + table(headers, rows) + "</details>")
    return "".join(panels)


def _milestone_counts(runs: list[Run]) -> str:
    rows = []
    for run in runs:
        values = list(run.evaluations.values())
        if not values:
            continue
        entries = [item.episode["turn_enter_speed_kmh"] is not None for item in values]
        in_lane = [_milestones(item)[0] == "車線維持" for item in values]
        rows.append(_values(
            DIRECTIONS[run.direction], run.label, f"{len(values)}/{len(CHECKPOINTS)}", sum(entries), sum(in_lane),
            sum(item.episode["turn_pass"] for item in values), sum(item.episode["success"] for item in values),
            _number(max(item.progress for item in values)),
        ))
    return table(("コース", "条件", "評価数", "旋回進入", "車線維持で進入", "旋回通過", "ゴール",
                  "最長の車線内進捗 (m)"), rows)


def _average(rows: list[dict], field: str) -> float | None:
    values = [row[field] for row in rows if row.get(field) is not None]
    return fmean(values) if values else None


def _reward_breakdown(runs: list[Run]) -> str:
    rows = []
    for run in runs:
        if (evaluation := run.final) is None:
            continue
        gamma = run.config["ppo"]["gamma"]
        discounted = math.fsum(gamma**index * row["reward_total"] for index, row in enumerate(evaluation.rows[1:]))
        rows.append(_values(DIRECTIONS[run.direction], run.label, *(
            _number(evaluation.episode[f"reward_{term}"]) for term in REWARD_TERMS if term != "total"
        ), _number(evaluation.episode["total_reward"]), _number(discounted)))
    return table(("コース", "条件", "進捗", "速度", "横加速度", "先読み", "終端", "総報酬", "割引報酬"), rows)


def _target_speed(run: Run) -> str:
    if run.mode == "legacy" or (evaluation := run.final) is None:
        return ""
    label = f"{DIRECTIONS[run.direction]}の{run.label}"
    samples = [row for row in evaluation.rows[1:] if row["speed_reward_details"]["desired_speed_mps"] is not None]
    if not samples:
        return paragraph(f"{label}では目標速度を算出できたステップが0件でした。")
    speeds = [3.6 * row["speed_reward_details"]["desired_speed_mps"] for row in samples]
    errors = [abs(row["speed_kmh"] - target) for row, target in zip(samples, speeds, strict=True)]
    return paragraph(f"{label}の目標速度は {min(speeds):.2f}～{max(speeds):.2f} km/h、"
                     f"実車速との平均絶対誤差は {fmean(errors):.2f} km/h"
                     f"（目標を算出できた {len(samples)}/{len(evaluation.rows) - 1} ステップ）。")


def _stop_rewards(run: Run) -> list[list[str]]:
    if (final := run.final) is None:
        return []
    # Match positions and physical regions using the same reward mode and direction.
    # Include intermediate policies to find moving samples if the final policy stays stopped.
    moving = [row for item in run.evaluations.values() for row in item.rows[1:]
              if row["speed_kmh"] >= STOP_SPEED_KMH and row["in_target_lane"] and row["on_route_road"]
              and not row["terminated"] and not row["truncated"]]
    rows = []
    for stop in final.episode["stops"]:
        stopped = final.rows[max(1, stop["first_step"]):stop["last_step"] + 1]
        valid = [row for row in stopped if row["in_target_lane"] and row["on_route_road"]
                 and not row["terminated"] and not row["truncated"]]
        if not valid:
            continue
        low = min(row["route_s_m"] for row in valid) - 2.5
        high = max(row["route_s_m"] for row in valid) + 2.5
        matched = [row for row in moving if row["region"] == valid[0]["region"] and low <= row["route_s_m"] <= high]
        offset = stop["route_s_m"] - final.rows[0]["route_s_m"]
        for label, sample in (("停止中", valid), ("近傍の走行中", matched)):
            rows.append(_values(DIRECTIONS[run.direction], run.label, _number(offset), label, len(sample), *(
                _number(_average(sample, f"reward_{term}"), 4) for term in ("speed", "progress", "total")
            )))
    return rows


def _control_rewards(root: Path, destination: Path) -> str:
    path = root / "controls.json"
    if not path.is_file():
        return ""
    controls = json.loads(path.read_text(encoding="utf-8"))
    if len(controls) != len(DIRECTIONS) * len(MODES) * len(CONTROLLERS):
        raise ValueError(f"{path}: 停止・経路追従の全参照走行が揃っていません")
    rows = []
    comparisons = []
    higher_return_finishes = 0
    for direction, label in DIRECTIONS.items():
        for mode, mode_label in MODES.items():
            reference = {row["controller"]: row for row in controls
                         if row["direction"] == direction and row["mode"] == mode}
            for controller, controller_label in CONTROLLERS.items():
                if (row := reference.get(controller)) is None:
                    continue
                reward = row["discounted"]
                outcome = "ゴール到達" if row["success"] else REASONS.get(row["termination_reason"], row["termination_reason"])
                rows.append(_values(label, mode_label, controller_label, outcome, row["episode_steps"], *(
                    _number(reward[term], 3) for term in REWARD_TERMS
                )))
            if mode == "roach" and "stopped" in reference and (tracking := reference.get("tracking_15_kmh")):
                difference = tracking["discounted"]["total"] - reference["stopped"]["discounted"]["total"]
                if tracking["success"]:
                    higher_return_finishes += int(difference > 0)
                    comparisons.append(
                        f"{label}のRoach条件では、停止に対する低速ゴールの割引報酬差は {difference:+.3f} でした。"
                    )
    if higher_return_finishes == len(DIRECTIONS):
        comparisons.append("現行係数0.1では、両コースとも15 km/hの経路追従でゴールした方が停止より高い報酬を得ました。")
    return (
        '<h3>停止と経路追従の参照走行</h3>'
        + paragraph(f"操作を固定した参照走行の割引報酬（γ={controls[0]['gamma']:g}）です。" + "".join(comparisons))
        + table(("コース", "速度報酬", "操作", "終了理由", "ステップ数", "進捗", "速度", "横加速度", "先読み",
                 "終端", "合計"), rows)
        + f'<p class="note">{_link(destination, path, "参照走行の実測JSON")}</p>'
    )


def _training_outcomes(runs: list[Run]) -> str:
    rows = []
    total_goals = 0
    total_completed = 0
    for run in runs:
        path = run.directory / "training_episodes.csv"
        if run.summary.get("status") != "success" or not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as stream:
            outcomes = Counter(row["termination_reason"] for row in csv.DictReader(stream))
        total = outcomes.total()
        goals, departures, timeouts = (outcomes[key] for key in ("success", "out_of_road", "max_step_truncation"))
        total_goals += goals
        total_completed += total
        rows.append(_values(DIRECTIONS[run.direction], run.label, f"{total:,}", goals, departures, timeouts,
                            total - goals - departures - timeouts))
    if not rows:
        return ""
    note = f"探索を含む学習で終了した {total_completed:,} エピソード中、ゴールは {total_goals:,} 件でした。"
    if not total_goals:
        note += "学習中にゴールへ至る操作列を経験していません。"
    return ("<h3>学習中の終了理由</h3>" + paragraph(note)
            + table(("コース", "条件", "終了エピソード", "ゴール", "道路逸脱", "時間切れ", "その他"), rows))


def _summary(runs: list[Run]) -> str:
    assessments = []
    if all(len(run.evaluations) == len(CHECKPOINTS) for run in runs):
        episodes = [item.episode for run in runs for item in run.evaluations.values()]
        entries = sum(ep["turn_enter_speed_kmh"] is not None for ep in episodes)
        passages = sum(ep["turn_pass"] for ep in episodes)
        goals = sum(ep["success"] for ep in episodes)
        assessments.append(paragraph(f"途中と最終を合わせた{len(episodes)}走行で、旋回進入は{entries}件、"
                                     f"旋回通過は{passages}件、ゴールは{goals}件でした。"))
        finals = [run.final.episode for run in runs]
        if not entries and all(ep["out_of_road"] for ep in finals):
            times = [ep["episode_time_s"] for ep in finals]
            assessments.append(paragraph(f"最終の{len(finals)}モデルはいずれも道路逸脱で終了しました。"
                                         f"発進地点から終了までの時間は{min(times):.1f}～{max(times):.1f}秒でした。"))
    return "".join(assessments)


def _settings(destination: Path, runs: list[Run]) -> str:
    rows = []
    for run in runs:
        if not run.config:
            continue
        env, ppo = run.config["environment"], run.config["ppo"]
        steps = run.summary.get("actual_stage_timesteps")
        links = _link(destination, run.directory / "effective_config.json", "実効設定")
        if summary := _link(destination, run.directory / "training_summary.json", "学習記録"):
            links += " · " + summary
        learning_rate = f"{ppo['learning_rate']:g}"
        if ppo["learning_rate_final"] != ppo["learning_rate"]:
            learning_rate += f" → {ppo['learning_rate_final']:g}"
        rows.append(_values(
            DIRECTIONS[run.direction], run.label, env["spawn_speed_kmh"], env["road_speed_limit_kmh"],
            env["host"]["vehicle_config"]["max_speed_km_h"], env["host"]["speed_reward"],
            env["lookahead"]["lateral_accel_weight"], env["observation_space"]["shape"][0],
            run.config["trial"], learning_rate, f"{steps:,}" if steps else None,
        ) + [links])
    return table(("コース", "条件", "初速 (km/h)", "制限速度 (km/h)", "車両最高速度 (km/h)", "速度報酬の重み",
                  "横加速度ペナルティの重み", "入力次元", "PPO試行", "学習率", "実学習遷移", "記録"), rows)


def _input_description(runs: list[Run]) -> str:
    environments = [run.config["environment"] for run in runs if run.config]
    sizes = {env["observation_space"]["shape"][0] for env in environments}
    if len(sizes) > 1:
        raise ValueError("比較する学習の入力次元が一致しません")
    if not sizes:
        return ""
    size = sizes.pop()
    lane = ("、出発車線を基準にした横ずれ・向きの差・基準車線の有効フラグ3成分" if size == 280 else "")
    return (f"入力は{size}次元です。標準259成分{lane}、速度×1秒先の注視点3成分、"
            "5・25・50・75・100 m先の経路点15成分を使います。")


def _lane_input_details(runs: list[Run]) -> str:
    if not any(run.config and run.config["environment"].get("start_lane_observation") for run in runs):
        return ""
    return paragraph(
        "入力259〜261（0始まり）は、出発車線を基準にした横ずれ、方位差、有効フラグの順で、"
        "基準車線が無効なときは (0, 0, 0) です。横ずれは右が正、左が負で、現在車線幅の半分で割って"
        "−1〜1に収め、方位差は車線の接線角から自車方位角を引いて±πに折り返し、πで割ります。",
        note=True,
    )


def _gif_figure(run: Run, label: str) -> str:
    if run.final is None:
        return f'<figure><figcaption>{escaped(label)}</figcaption>{paragraph("走行GIFを取得待ち")}</figure>'
    gif_path = local_path(run.root, run.final.result.get("gif"))
    if gif_path is None:
        raise ValueError(f"{run.final.filename}: 最終モデルの走行GIFが見つかりません")
    gif = gif_path.read_bytes()
    if not gif.startswith((b"GIF87a", b"GIF89a")):
        raise ValueError(f"{gif_path}: 走行GIFの形式が正しくありません")
    description = escaped(f"{DIRECTIONS[run.direction]} {label}")
    return (f'<figure><figcaption>{escaped(label)} · {escaped(run.final.outcome)}</figcaption>'
            f'<img alt="{description}" src="data:image/gif;base64,{b64encode(gif).decode("ascii")}"></figure>')


def _write_gif_gallery(destination: Path, report: Path, groups: list[tuple[Run, ...]]) -> None:
    panels = []
    for group in groups:
        direction = group[0].direction
        gallery = '<div class="media-grid">' + "".join(_gif_figure(run, run.label) for run in group) + "</div>"
        panels.append(section(direction.lower(), DIRECTIONS[direction], gallery))
    description = _input_description([run for group in groups for run in group])
    _write_text(destination, f"""<!doctype html>
<html lang="ja"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Round 9 | 最終モデルの走行GIF</title>
<style>{CSS}
.media-grid {{ grid-template-columns: repeat(auto-fit, minmax(min(100%, 24rem), 1fr)); }}
</style>
</head><body>
<header><h1>Round 9　最終モデルの走行GIF</h1>
<p>{escaped(description)}</p>
<p>初速 0 km/h · 道路の制限速度 60 km/h · 車両最高速度 80 km/h</p>
<nav>{_page_link(destination, report, "全条件の比較結果")}</nav>
</header>
<main>{"".join(panels)}</main>
</body></html>
""")


def build_report(root: Path, destination: Path, *, partial: bool = False,
                 lateral_root: Path | None = None, gifs: Path | None = None) -> None:
    groups = []
    for direction in DIRECTIONS:
        legacy, roach = (_load_run(root, mode, direction) for mode in MODES)
        _check_pair(legacy, roach)
        group = (legacy, roach)
        if lateral_root is not None:
            no_lateral = _load_run(lateral_root, "roach", direction, no_lateral=True)
            _check_pair(roach, no_lateral)
            group += (no_lateral,)
        groups.append(group)
    runs = [run for group in groups for run in group]
    complete = all(run.summary.get("status") == "success" and len(run.evaluations) == len(CHECKPOINTS) for run in runs)
    if not complete and not partial:
        raise ValueError(f"{root}: 全{len(runs)}条件の学習・評価が揃っていません。途中出力には --partial を使えます。")
    final_report = _summary(runs) + _final_table(destination, runs)
    final_report += paragraph("車線内進捗は発進地点から最初の指定車線逸脱までに進んだ最大距離です。"
                              "初回操舵の正は左、負は右です。", note=True)
    check_count = sum(len(run.evaluations) for run in runs)
    status = f"評価 {check_count}/{len(runs) * len(CHECKPOINTS)} 件" if complete else f"途中経過 · 評価 {check_count} 件"
    common = ("道路の制限速度 60 km/h　·　車両最高速度 80 km/h　·　初速 0 km/h"
              f"　·　速度報酬の重み {ROUND8_SPEED_REWARD_WEIGHT:g}")
    navigation = []
    if gifs is not None:
        _write_gif_gallery(gifs, destination, groups)
        navigation.append(_page_link(destination, gifs, "最終モデルの走行GIFを並べて見る"))
    if lateral_root is not None:
        navigation.append(_link(destination, destination.with_name("round9_no_lateral.html"),
                                "横加速度ペナルティの比較詳細"))
    links = " · ".join(filter(None, navigation))
    diagnostics = _reward_breakdown(runs) + "".join(_target_speed(run) for run in runs)
    stops = [row for run in runs for row in _stop_rewards(run)]
    if stops:
        diagnostics += paragraph(
            f"最終方策の持続停止（{STOP_SPEED_KMH:g} km/h未満が{STOP_SECONDS:g}秒以上）と、同条件・同区間で"
            "停止位置の前後2.5 mを走った途中・最終方策の報酬を比較します。値は1ステップ当たりの実測平均です。",
            note=True,
        ) + table(("コース", "条件", "停止位置 (m)", "走行状態", "測定数", "速度報酬", "進捗報酬", "総報酬"), stops)
    diagnostics += _control_rewards(root, destination) + _training_outcomes(runs)
    settings = _settings(destination, runs) + paragraph(
        f"各方策で {REQUESTED_TIMESTEPS:,} 遷移を指定。PPOの収集単位は {CHECKPOINTS[0]:,} 遷移です。"
        "各条件を新規学習し、学習seedは0です。各時点で固定コースを決定論的に1走行しました。"
        "学習は独立した2モデルを同時実行し、1モデル内の32環境並列を維持しました。", note=True,
    )
    settings += paragraph("従来・Roachとも速度報酬の基準は60 km/hです。Roachの最大目標速度も60 km/hです。"
                          "Roachの目標速度を計算する横加速度基準は0.8 m/s²です。", note=True)
    settings += _lane_input_details(runs)
    page = f"""<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Round 9 | 速度報酬の比較</title>
  <style>{CSS}
  details {{ margin: .75rem 0; }}
  details .table-wrap {{ margin-top: .5rem; }}
  summary {{ cursor: pointer; font-weight: 600; }}
  #final td:last-child {{ min-width: 9rem; white-space: normal; }}
  #final td:last-child a {{ white-space: nowrap; }}
  </style>
</head>
<body>
  <header><h1>Round 9　走行結果の比較</h1><p>{escaped(common)}</p>
  {paragraph(_input_description(runs), note=True)}<p class="note">{escaped(status)}</p>
  {f'<nav>{links}</nav>' if links else ''}</header>
  <main>
  {section('final', '最終モデルの評価', final_report)}
  {section('checkpoints', '全学習時点の比較', _milestone_counts(runs) + _checkpoints(destination, groups))}
  <details><summary>報酬と速度の実測値</summary>{diagnostics}</details>
  <details><summary>実行時の設定</summary>{settings}</details>
  </main>
</body>
</html>
"""
    _write_text(destination, page)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--lateral-root", type=Path, nargs="?", const=NO_LATERAL_OUTPUT,
                        help="Include the Roach runs with zero lateral acceleration weight")
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--gifs", type=Path, nargs="?", const=DEFAULT_GIFS, help="Write a standalone GIF gallery")
    parser.add_argument("--partial", action="store_true", help="Generate an explicitly incomplete comparison")
    args = parser.parse_args()
    root = args.output_root.resolve()
    destination = args.html.resolve()
    lateral_root = args.lateral_root.resolve() if args.lateral_root else None
    gifs = args.gifs.resolve() if args.gifs else None
    if (
        not args.partial and root == DEFAULT_OUTPUT.resolve() and destination == DEFAULT_HTML.resolve()
        and lateral_root is None and gifs in (None, DEFAULT_GIFS.resolve())
        and _evaluations_complete(NO_LATERAL_OUTPUT, ("roach",))
    ):
        lateral_root = NO_LATERAL_OUTPUT.resolve()
        gifs = DEFAULT_GIFS.resolve()
    build_report(root, destination, partial=args.partial, lateral_root=lateral_root, gifs=gifs)


if __name__ == "__main__":
    main()
