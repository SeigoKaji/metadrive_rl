"""Build a short, offline walkthrough from the selected experiment's own outputs."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluation_visualization import TELEMETRY_PANEL_WIDTH, decode_discrete_action
from input_attribution.reporting import _write_text

from .report import ACTION_COMPARISON, REASONS, checkpoint_pairs, escaped, paragraph, section, table
from .report_assets import C_IDS, REWARD_TERMS, SCS_SEEDS, action_mode, evaluation_results, expected_cases, read_csv, read_json


REWARD_LABELS = ("進捗", "速度", "必要横加速度", "先読み", "終端", "合計")
STOP_LABELS = {"initial": "発進地点", "before": "旋回の手前", "turn": "旋回区間内", "after": "旋回通過後"}
NAVIGATION = (("start", "発進と右カーブ"), ("sxs", "交差点への転移"), ("retention", "カーブを再評価"))
CSS = """
:root{color-scheme:light;background:#f3f6f5;color:#172831;font: 16px/1.65 Inter,"Yu Gothic","Meiryo",sans-serif;
  --ink:#142c37;--teal:#006862;--line:#d4e1dd;--muted:#485c62}
*{box-sizing:border-box}
body{margin:auto;max-width:1150px;padding:0 clamp(18px,4vw,54px) 48px}
header{padding:clamp(22px,5vw,54px) 0 18px;border-bottom:1px solid var(--line)}
h1,h2,h3{line-height:1.35;color:var(--ink)}
h1{font-size:clamp(1.8rem,4vw,3.15rem);margin:.2em 0 .4em;letter-spacing:-.035em}
h2{font-size:clamp(1.25rem,2.7vw,1.75rem);margin:0 0 .65em}
h3{font-size:1.12rem;margin:.2em 0 .7em}
p{margin:.55rem 0}
small,.note{color:var(--muted)}
nav{display:flex;flex-wrap:wrap;gap:.3rem 1.1rem;margin-top:.8rem}
a{color:var(--teal);text-underline-offset:.22em}
section{margin-top:2.4rem;scroll-margin-top:1rem}
.summary{margin:1.2rem 0;padding:.7rem 1rem;border-left:3px solid var(--teal);background:#e5f1ed}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:14px;margin:14px 0}
article,details{background:#fff;border:1px solid var(--line);border-radius:10px;padding:clamp(10px,2vw,18px)}
article img{display:block;width:100%;height:auto;border:1px solid var(--line);border-radius:5px}
.digest{max-width:800px}.digest img{display:block;width:100%;height:auto;border-radius:10px}
article ol{padding-left:1.4rem;margin:.65rem 0}
article li+li{margin-top:.3rem}
article p,article li,th,td{font-variant-numeric:tabular-nums}
summary{cursor:pointer;color:var(--teal);font-weight:600}
details{margin:.75rem 0}
.table-wrap{overflow-x:auto;margin:.7rem 0}
table{border-collapse:collapse;width:100%;background:#fff}
th,td{padding:.45rem .7rem;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{background:#e5f1ed}
footer{margin-top:2.1rem;border-top:1px solid var(--line);padding-top:.9rem}
"""


def asset(root: Path, reference: str | None) -> str | None:
    """Return a URL relative to the HTML's report directory."""
    if not reference:
        return None
    path = (root / reference).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        return None
    return "../" + quote(path.relative_to(root).as_posix())


def source_link(root: Path, reference: str | None, title: str) -> str:
    url = asset(root, reference)
    return f'<a href="{escaped(url)}">{escaped(title)}</a>' if url else ""


def fmt(value: float | None, places: int = 1) -> str:
    if value is None:
        return "—"
    if value != 0 and abs(value) < 10 ** -places:
        return f"{value:.2g}"
    return f"{value:.{places}f}"


def finish_label(episode: dict) -> str:
    reason = episode["termination_reason"]
    return "ゴール到達" if episode["success"] else REASONS.get(reason, reason)


def count_label(results: list[dict], field: str) -> str:
    return f"{sum(row[field] > 0 for row in results)}/{len(results)}" if results else "評価待ち"


@dataclass(frozen=True)
class Drive:
    result: dict
    rows: list[dict]

    @property
    def episode(self) -> dict:
        return self.result["episodes"][0]

    @property
    def end(self) -> dict:
        return self.rows[-1]

    @property
    def steps(self) -> list[dict]:
        return self.rows[1:]

    @property
    def top_speed(self) -> float:
        return max(row["speed_kmh"] for row in self.rows)

    @property
    def route_gain(self) -> float:
        return self.end["route_s_m"] - self.rows[0]["route_s_m"]

    @property
    def entry(self) -> dict | None:
        # Use the same directed turn footprint as telemetry._turn_crossing.
        return next((current for previous, current in zip(self.rows, self.rows[1:])
                     if previous["turn_phase"] == "before" and current["turn_footprint"]), None)

    @property
    def exit(self) -> dict | None:
        entered = False
        for previous, current in zip(self.rows, self.rows[1:]):
            if previous["turn_phase"] == "before" and current["turn_footprint"]:
                entered = True
            if entered and previous["turn_footprint"] and not current["turn_footprint"]:
                if current["turn_phase"] == "after" and current["on_route_road"]:
                    return current
                entered = False
        return None


def read_drive(root: Path, result: dict) -> Drive:
    trace = asset(root, result["step_trace"])
    if trace is None:
        raise ValueError(f'{result["case_id"]}: missing or out-of-root trace')
    with gzip.open(root / result["step_trace"], "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    episode = result["episodes"][0]
    if (len(rows) != episode["episode_length"] + 1
            or any(row["step"] != step for step, row in enumerate(rows))
            or not math.isclose(rows[-1]["time_s"], episode["episode_time_s"], abs_tol=1e-8)):
        raise ValueError(f'{result["case_id"]}: trace does not match the evaluated episode')
    return Drive(result, rows)


def media_card(root: Path, drive: Drive, title: str, events: list[str], *, anchor_prefix: str = "") -> str:
    result, episode = drive.result, drive.episode
    gif = asset(root, result.get("gif"))
    label = (f'{result["experiment_id"]} · {result["map"]}シード{result["map_seed"]} · '
             f'初速 {episode["initial_speed_kmh"]:.0f} km/h · {finish_label(episode)}')
    preview = (f'<a href="{escaped(gif)}"><img loading="lazy" src="{escaped(gif)}" alt="{escaped(label)}"></a>'
               if gif else paragraph("このチェックポイントは走行ログで比較します。", note=True))
    milestones = "".join(f"<li>{escaped(text)}</li>" for text in events)
    files = (
        source_link(root, result.get("gif"), "走行GIFを単独で開く"),
        source_link(root, result.get("timeseries_plot"), "速度・操作・報酬の時系列"),
        source_link(root, result.get("trajectory_plot"), "走行軌跡"),
        source_link(root, result.get("step_trace"), "実測ログ"),
    )
    return (f'<article id="{escaped(anchor_prefix + result["case_id"])}"><h3>{escaped(title)}</h3>'
            f'{paragraph(label, note=True)}{preview}<ol>{milestones}</ol>'
            f'<nav aria-label="この走行の資料">{"".join(files)}</nav></article>')


def count_controls(rows: list[dict]) -> str:
    right = sum(row["steering"] < 0 for row in rows)
    left = sum(row["steering"] > 0 for row in rows)
    brake = sum(row["brake"] > 0 for row in rows)
    throttle = sum(row["accelerator"] > 0 for row in rows)
    return f"{len(rows)}操作中、操舵は右{right}・左{left}、アクセル{throttle}、ブレーキ{brake}"


def applied_controls(row: dict, precision: int, separator: str = "、") -> str:
    return separator.join((
        f'操舵 {row["steering"]:+.{precision}f}',
        f'アクセル {row["accelerator"]:.{precision}f}',
        f'ブレーキ {row["brake"]:.{precision}f}',
    ))


def episode_events(drive: Drive) -> list[str]:
    episode = drive.episode
    entry, exit = drive.entry, drive.exit
    events = []
    if entry:
        place = "カーブ" if drive.result["map"] == "SCS" else "指定旋回区間"
        events.append(f'{entry["time_s"]:.1f}秒に{place}へ進入。{entry["speed_kmh"]:.1f} km/h。')
    else:
        events.append("指定旋回区間への進入なし。")
    if exit:
        events.append(f'{exit["time_s"]:.1f}秒に通過。出口速度 {exit["speed_kmh"]:.1f} km/h。')
    for stop in episode["stops"][:2]:
        row = drive.rows[stop["first_step"]]
        region = STOP_LABELS.get(stop["region"], stop["region"])
        after = "その後に再発進。" if stop["restarted"] else ""
        events.append(f'{row["time_s"]:.1f}秒から{region}で{stop["duration_s"]:.1f}秒間の停止。{after}')
    events.append(f'{drive.end["time_s"]:.1f}秒で{finish_label(episode)}。'
                  f'走行中の指定車線逸脱{"あり" if episode["lane_departure"] else "なし"}。')
    return events


def reward_table(drive: Drive) -> str:
    windows = (
        ("発進から2秒", [row for row in drive.steps if row["time_s"] <= 2]),
        ("入口までの残り0〜10 m", [row for row in drive.steps
                             if row["region"] == "before"
                             and 0 <= row["turn_start_s_m"] - row["route_s_m"] <= 10]),
        ("旋回区間", [row for row in drive.steps if row["region"] == "turn"]),
        ("走行全体", drive.steps),
    )
    rows = []
    for label, sample in windows:
        if not sample:
            continue
        totals = [math.fsum(row[f"reward_{term}"] for row in sample) for term in REWARD_TERMS]
        rows.append((label, str(len(sample)), *(fmt(value, 3) for value in totals)))
    return (paragraph("各報酬の合計です。最初の2秒は進入前など他の区間と重なる場合があります。", note=True)
            + table(("区間", "操作数", *REWARD_LABELS), rows))


def initial_policy_note(root: Path, drive: Drive) -> str:
    result = drive.result
    checkpoint = root / "P/final.zip"
    if (result.get("checkpoint") != "P/final.zip" or result.get("initial_observation") is None
            or not asset(root, "P/final.zip") or not result.get("model_sha256")):
        return ""
    with checkpoint.open("rb") as archive:
        if hashlib.file_digest(archive, "sha256").hexdigest() != result["model_sha256"]:
            return ""
        archive.seek(0)
        import torch
        from gymnasium.spaces import Box
        from stable_baselines3 import PPO

        model = PPO.load(archive, device="cpu")
    model.policy.set_training_mode(False)
    observation = np.asarray(result["initial_observation"], dtype=np.float32)
    with torch.no_grad():
        tensor, _ = model.policy.obs_to_tensor(observation)
        distribution = model.policy.get_distribution(tensor).distribution
    if isinstance(model.action_space, Box):
        mean = distribution.mean.cpu().numpy()[0]
        low, high = model.action_space.low, model.action_space.high
        predicted = np.clip(mean, low, high)
        logged = np.asarray(drive.steps[0]["requested_action"], dtype=np.float32)
        if not np.array_equal(predicted, logged):
            raise ValueError(f'{result["case_id"]}: 初期行動の連続値が評価ログと一致しません。')
        command_note = f"シード5の初期指令は操舵 {predicted[0]:+.4f}、ペダル {predicted[1]:+.4f} でした。"
        if not np.array_equal(mean, predicted):
            command_note += f"クリップ前の平均は操舵 {mean[0]:+.4f}、ペダル {mean[1]:+.4f} です。"
        return paragraph(
            "決定論的な連続行動では、PPOが各操作の正規分布に出す平均を −1～+1 に収めて使います。"
            + command_note + "ペダル指令は正で加速、負で制動です。"
        )
    probabilities = distribution.probs.cpu().numpy()
    if probabilities.shape != (1, 9) or not np.isfinite(probabilities).all():
        raise ValueError(f'{result["case_id"]}: 初期行動の確率が期待した9値と一致しません。')
    probabilities = probabilities[0]
    action = int(probabilities.argmax())
    if action != drive.steps[0]["action_id"]:
        raise ValueError(f'{result["case_id"]}: 初期行動の最大確率と評価ログが一致しません。')
    host = read_json(root / "P/effective_config.json")["environment"]["host"]
    decoded = decode_discrete_action(action, host)
    if decoded.steering == decoded.throttle_brake == 0:
        label = "中立"
    else:
        steering = "左折操作" if decoded.steering > 0 else "右折操作" if decoded.steering < 0 else "直進"
        pedal = "・全加速" if decoded.throttle_brake > 0 else "・制動" if decoded.throttle_brake < 0 else ""
        label = steering + pedal
    return paragraph(
        "この決定論的評価では、その時点でモデルが最も高い確率を付けた操作を選びます。"
        f"シード5の初期観測では、最高が{label}（ID {action}、{probabilities[action]:.3%}）、"
        f"直進・全加速（ID 7）は {probabilities[7]:.3%} でした。"
    )


def pretraining_history_note(root: Path, diagnostics: list[dict]) -> str:
    completed = read_csv(root / "P/training_episodes.csv")
    reasons = Counter(row["termination_reason"] for row in completed)
    observations = [row["episodes"][0] for row in diagnostics if
                    row["experiment_id"] == "P" and row["map"] == "SCS" and row["map_seed"] == 5]
    training = ""
    if completed:
        training = (f'Pの全学習シードを合わせた完了エピソード {len(completed):,} 件のうち'
                    f'ゴール到達 {reasons["success"]:,} 件、時間切れ {reasons["max_step_truncation"]:,} 件、'
                    f'道路逸脱 {reasons["out_of_road"]:,} 件')
    evaluations = ""
    if observations:
        stopped = sum(episode["start_stop"] for episode in observations)
        evaluations = f'シード5の途中チェックポイントでは {len(observations)} 件中 {stopped} 件が発進地点で停止'
    if not training and not evaluations:
        return ""
    study = (training + "で、" if training and evaluations else training) + evaluations
    return paragraph(study + ("しました。" if evaluations else "でした。"))


def seed_five(root: Path, final: dict[str, dict], diagnostics: list[dict]) -> str:
    focus = final.get("P-SCS-5")
    if focus is None:
        return paragraph("Pのシード5の評価を待っています。")
    drive = read_drive(root, focus)
    moving = next((row for row in drive.steps if row["speed_kmh"] >= 1.0), None)
    first = drive.steps[0]
    continuous = first["action_id"] is None
    commands = applied_controls(first, 4 if continuous else 0)
    start = f'初速は {drive.rows[0]["speed_kmh"]:.1f} km/h。'
    if not continuous and all(row["action_id"] == first["action_id"] for row in drive.steps):
        start += f'全{len(drive.steps)}操作がID {first["action_id"]}（{commands}）。'
    else:
        start += f"最初の操作は{commands}。"
    if moving:
        start += f'{moving["time_s"]:.1f}秒で初めて 1 km/h に達しました。'
    else:
        start += (f"発進できず、最高速度は {drive.top_speed:.3f} km/h でした。"
                  f"終了時の基準経路上の進みは {fmt(drive.route_gain, 5)} m です。")
    start10 = drive.episode.get("approach_speed_10m_kmh")
    if start10 is not None:
        start += f"入口の約10 m手前では {start10:.1f} km/h でした。"
    controls = []
    approach = [row for row in drive.steps if row["region"] == "before"]
    turn = [row for row in drive.steps if row["region"] == "turn"]
    if approach:
        controls.append(f"進入前は{count_controls(approach)}。")
    if turn:
        controls.append(f"旋回区間では{count_controls(turn)}。")
    first_steer = next((row for row in drive.steps if row["steering"] != 0), None)
    if first_steer:
        side = "右" if first_steer["steering"] < 0 else "左"
        controls.append(f'最初の操舵は{first_steer["time_s"]:.1f}秒に{side}。')
    geometry = read_json(root / "geometry/SCS_5.json")
    if geometry:
        direction = "右" if geometry["turn_direction"] == "right" else "左"
        context = (f'シード5はPの学習に使用した道路です。{direction}カーブの半径は'
                   f'{geometry["turn_radius_m"]:.1f} m、発進地点から入口までは'
                   f'{geometry["distance_to_turn_m"]:.1f} m。')
    else:
        context = "シード5はPの学習に使用した道路です。"
    outside = next((row for row in drive.steps if not row["in_target_lane"]), None)
    if outside:
        controls.append(f'車体中心が初めて指定車線を外れたのは{outside["time_s"]:.1f}秒。')
    error_max = drive.episode["prediction_error_max_m"]
    extra = (f"先読みの位置誤差は最大 {error_max:.2f} m でした。" if error_max is not None else
             f'先読み誤差の算出は0回。先読み報酬の合計は {fmt(drive.episode["reward_prediction"], 3)} です。')
    return (paragraph(context) + '<div class="cards">'
            + media_card(root, drive, "Pの最終モデル", [start, *controls, *episode_events(drive)])
            + "</div>" + initial_policy_note(root, drive) + pretraining_history_note(root, diagnostics)
            + '<details open><summary>シード5の報酬を操作区間ごとに読む</summary>'
            + paragraph(extra) + reward_table(drive) + "</details>")


def outcome(result: dict | None) -> str:
    if result is None:
        return "評価待ち"
    episode = result["episodes"][0]
    labels = [finish_label(episode)]
    if episode["turn_pass"]:
        labels.append("旋回通過")
    for key, text in (("start_stop", "発進地点で停止"), ("pre_turn_stop", "旋回手前で停止"),
                      ("turn_stop", "旋回内停止")):
        if episode[key]:
            labels.append(text)
    return "・".join(labels)


def quality(result: dict) -> tuple:
    episode = result["episodes"][0]
    return (episode["strict_success"], episode["success"], episode["turn_pass"],
            not episode["turn_stop"], episode["time_in_target_lane_ratio"])


def same_budget(a: dict | None, c: dict | None, diagnostics: list[dict]) -> dict | None:
    if a is None or c is None:
        return None
    return next((row for row in diagnostics
                 if row["experiment_id"] == a["experiment_id"]
                 and row["map"] == "SXS"
                 and row["map_seed"] == a["map_seed"]
                 and row["sxs_timesteps"] == c["sxs_timesteps"]), None)


def sxs_pairs(final: dict[str, dict]) -> list[tuple[dict | None, dict | None]]:
    return [(final.get(f"A-{number:02d}-SXS-{(number - 1) // 2}"),
             final.get(f"C-{number:02d}-SXS-{(number - 1) // 2}"))
            for number in range(1, 5)]


def select_sxs_pair(pairings: list[tuple[dict | None, dict | None]]) -> tuple[dict, dict] | None:
    comparable = [(a, c) for a, c in pairings if a is not None and c is not None]
    return max(comparable, default=None, key=lambda pair: (
        quality(pair[0])[:4] != quality(pair[1])[:4],
        outcome(pair[0]) != outcome(pair[1]),
        pair[0]["evaluation_initial_speed_kmh"] == 30,
        quality(pair[0])[4] != quality(pair[1])[4],
    ))


def sxs(root: Path, pairings: list[tuple[dict | None, dict | None]], diagnostics: list[dict]) -> str:
    matrix = table(("シード", "初速 [km/h]", "A 最終", "A 同予算", "C 最終"), (
        (str(number // 2), str((number % 2) * 30), escaped(outcome(a)),
         escaped(outcome(same_budget(a, c, diagnostics))), escaped(outcome(c)))
        for number, (a, c) in enumerate(pairings)
    ))
    sample_pair = select_sxs_pair(pairings)
    if not sample_pair:
        return matrix
    a, c = sample_pair
    baseline = same_budget(a, c, diagnostics)
    cards = []
    for row, title in ((a, "A　SXSだけで学習"), (c, "C　SCS事前学習後にSXSで追加学習")):
        drive = read_drive(root, row)
        note = f'SXSで {row["sxs_timesteps"]:,} 遷移を学習。{count_controls(drive.steps)}。'
        cards.append(media_card(root, drive, title, [note, *episode_events(drive)]))
    details = ""
    if baseline:
        details = paragraph(
            f'この組のSXS学習を {c["sxs_timesteps"]:,} 遷移で揃えると、'
            f'Aは「{outcome(baseline)}」、Cは「{outcome(c)}」です。'
        )
    return (paragraph("SXSは交差点付きの道路です。AとCを、同じシード・初速の組ごとに比較しました。"
                      "表の「A 同予算」は、Cと同じ数のSXS遷移を学習した時点です。")
            + matrix + details
            + paragraph(f'映像はシード{a["map_seed"]}・初速 {a["evaluation_initial_speed_kmh"]} km/h'
                        "の最終モデルです。")
            + f'<div class="cards">{"".join(cards)}</div>')


def retention_counts(final: dict[str, dict], experiment: str) -> tuple[str, ...]:
    results = [final[f"{experiment}-SCS-{seed}"] for seed in SCS_SEEDS
               if f"{experiment}-SCS-{seed}" in final]
    if not results:
        return ()
    groups = [[row for row in results if row["classification"] == seen] for seen in ("seen", "unseen")]
    return tuple(count_label(group, metric) for metric in ("turn_pass_rate", "success_rate") for group in groups)


def select_retention_pair(final: dict[str, dict]) -> tuple[dict, dict] | None:
    baseline = final.get("P-SCS-5")
    after = [final[f"{experiment}-SCS-5"] for experiment in C_IDS if f"{experiment}-SCS-5" in final]
    if not after or not baseline:
        return None
    candidate = max(after, key=lambda result: (
        quality(result)[:4] != quality(baseline)[:4],
        abs(quality(result)[4] - quality(baseline)[4]),
    ))
    return baseline, candidate


def retention(root: Path, final: dict[str, dict]) -> str:
    cells = table(("モデル", "学習済みSCS・旋回通過", "未学習SCS・旋回通過",
                   "学習済みSCS・ゴール", "未学習SCS・ゴール"), (
        (escaped(experiment), *values) for experiment in ("P", *C_IDS)
        if (values := retention_counts(final, experiment))
    ))
    pair = select_retention_pair(final)
    if not pair:
        return cells + paragraph("シード5でPと比較できるCの再評価を待っています。")
    baseline, candidate = pair
    drive = read_drive(root, candidate)
    original = read_drive(root, baseline)
    original_link = source_link(root, baseline.get("gif"), "比較元のP・シード5のGIF")
    p_speed = original.episode["turn_enter_speed_kmh"]
    c_speed = drive.episode["turn_enter_speed_kmh"]
    speeds = ""
    if p_speed is not None and c_speed is not None:
        speeds = f"入口速度はP {p_speed:.1f}、{candidate['experiment_id']} {c_speed:.1f} km/h。"
    cards = [media_card(root, drive, f'{candidate["experiment_id"]}　同じカーブに戻る', episode_events(drive))]
    other = [row for row in final.values() if row["stage"] == "retention_scs"
             and row["map_seed"] != 5 and row["episodes"][0]["turn_pass"]]
    if other and not (original.episode["turn_pass"] and drive.episode["turn_pass"]):
        best = max(other, key=quality)
        group = "学習済み" if best["classification"] == "seen" else "未学習"
        example = read_drive(root, best)
        cards.append(media_card(root, example, f'{group}シード{best["map_seed"]}の通過例',
                                episode_events(example)))
    return (paragraph("CのSCS再評価はPと同じ道路・初速0 km/hで行いました。"
                      "表の分母は実際に評価できた道路数です。")
            + cells
            + paragraph(f'学習済みシード5ではPが「{outcome(baseline)}」、'
                        f'{candidate["experiment_id"]}が「{outcome(candidate)}」。{speeds}')
            + f'<p>{original_link}</p><div class="cards">'
            + "".join(cards) + "</div>")


def selected_checkpoints(root: Path, final: dict[str, dict], diagnostics: list[dict],
                         sample_pair: tuple[dict, dict] | None) -> tuple[dict, dict] | None:
    pairs = checkpoint_pairs(root, final, diagnostics)
    if not pairs:
        return None
    model_set = {row["experiment_id"] for row in sample_pair} if sample_pair else set()
    match = max(pairs, key=lambda pair: (
        pair["experiment_id"] == "P" and pair["comparison_kind"] == "turn_entry_to_pre_turn_out_of_road",
        pair["experiment_id"] in model_set and pair["map"] == "SXS",
        pair["comparison_kind"] == "turn_pass_to_turn_stop",
        pair["map"] == "SXS",
        pair["map_seed"] == "5",
    ))
    available = {**final, **{row["case_id"]: row for row in diagnostics}}
    return available[match["before_case_id"]], available[match["after_case_id"]]


def checkpoint_section(root: Path, pair: tuple[dict, dict]) -> str:
    before, after = pair
    earlier, later = (read_drive(root, result) for result in pair)
    cards = []
    later_title = "その後のチェックポイント" if after["stage"] == "diagnostics" else "最終モデル"
    for drive, title in ((earlier, "学習途中"), (later, later_title)):
        result = drive.result
        timesteps = result["sxs_timesteps"] if result["map"] == "SXS" else result["scs_timesteps"]
        cards.append(media_card(root, drive, title,
                                [f'{result["map"]}で {timesteps:,} 遷移の時点。', *episode_events(drive)],
                                anchor_prefix="checkpoint-"))
    evidence = ""
    if earlier.entry and not later.entry and later.episode["termination_reason"] == "out_of_road":
        place = "カーブ" if before["map"] == "SCS" else "指定旋回区間"
        movement = f"{place}を通過" if earlier.exit else f"{place}に進入"
        evidence = paragraph(f"学習途中は{movement}し、終了理由は「{finish_label(earlier.episode)}」でした。"
                             f"{later_title}は進入する前に道路逸脱で終了しました。")
    gallery = ""
    if asset(root, "report/gifs.html"):
        gallery = '<p><a href="gifs.html#diagnostics">この組とほかの途中評価のGIFを見比べる</a></p>'
    return (paragraph(f'同じ{before["experiment_id"]}の別の学習時点を、'
                      f'{before["map"]}シード{before["map_seed"]}で見比べます。')
            + evidence + f'<div class="cards">{"".join(cards)}</div>' + gallery)


@dataclass(frozen=True)
class Clip:
    drive: Drive
    topic: str
    title: str


def clip_list(root: Path, final: dict[str, dict], sxs_sample: tuple[dict, dict] | None,
              checkpoints: tuple[dict, dict] | None) -> list[Clip]:
    clips = []
    checkpoint_ids = {result["case_id"] for result in checkpoints or ()}
    if "P-SCS-5" in final and "P-SCS-5" not in checkpoint_ids:
        clips.append((final["P-SCS-5"], "SCS事前学習", "学習済みシード5で評価"))
    if sxs_sample:
        clips.extend((result, "同じ交差点・同じ初速", headline) for result, headline in zip(
            sxs_sample, ("事前学習なし", "事前学習あり"),
        ))
    if checkpoints:
        before, after = checkpoints
        topic = "同じ条件で学習途中と後を比較"
        later_title = "その後のチェックポイント" if after["stage"] == "diagnostics" else "最終モデル"
        clips.extend(((before, topic, "学習途中のチェックポイント"), (after, topic, later_title)))
    if retained := select_retention_pair(final):
        clips.append((retained[1], "SCSに戻して評価", "Pと同じ学習済みシード5"))
    return [Clip(read_drive(root, result), topic, headline)
            for result, topic, headline in clips if asset(root, result.get("gif"))]


def clip_timesteps(drive: Drive) -> tuple[dict[int, str], list[int]]:
    speed = drive.episode["initial_speed_kmh"]
    events = {0: f"初速 {speed:.0f} km/h で走行を開始。"}
    if speed < 1:
        launched = next((row for row in drive.steps if row["speed_kmh"] >= 1), None)
        if launched:
            events[launched["step"]] = f'{launched["time_s"]:.1f}秒で 1 km/h に到達。'
    if entry := drive.entry:
        events[entry["step"]] = f'{entry["time_s"]:.1f}秒に進入。{entry["speed_kmh"]:.1f} km/h。'
    first_steer = next((row for row in drive.steps if row["steering"] != 0), None)
    if first_steer and drive.result["case_id"] == "P-SCS-5":
        side = "右" if first_steer["steering"] < 0 else "左"
        events.setdefault(first_steer["step"], f'{first_steer["time_s"]:.1f}秒に初めて{side}へ操舵。')
    if exit := drive.exit:
        events[exit["step"]] = f'{exit["time_s"]:.1f}秒に指定の旋回区間を通過。'
    if stops := drive.episode["stops"]:
        stop = stops[0]
        first = max(1, stop["first_step"])
        region = STOP_LABELS.get(stop["region"], stop["region"])
        events[first] = f'{region}で {stop["duration_s"]:.1f} 秒間停止。'
        if stop["region"] == "initial" and drive.top_speed < 1:
            events[first] = f"発進できず。最高 {drive.top_speed:.3f} km/h。"
    end = drive.end["step"]
    reward = drive.episode["total_reward"]
    # Replay the approach to a terminal stop, then show the measured terminal frame.
    terminal_stop = next((stop for stop in drive.episode["stops"] if stop["last_step"] == end), None)
    active_end = max(1, terminal_stop["first_step"]) if terminal_stop else end
    finish = f'{finish_label(drive.episode)}。'
    if drive.top_speed < 1 and drive.episode["timeout"]:
        finish = "発進せず時間切れ。"
    events[end] = f"{finish}総報酬 {reward:+.2f}。"
    if active_end < end:
        events[end] += f'\n{drive.rows[active_end]["time_s"]:.1f}〜{drive.end["time_s"]:.1f}秒の停止を省略。'
    regular = {round(active_end * point / 20) for point in range(21)}
    return events, sorted(regular | set(events))


@lru_cache(maxsize=8)
def japanese_font(size: int) -> ImageFont.FreeTypeFont:
    for path in (
        "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "C:/Windows/Fonts/meiryo.ttc",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    raise ValueError("字幕GIFを生成するには日本語フォント（IPAゴシック、Noto Sans CJK、メイリオ）が必要です。")


def draw_block(pen: ImageDraw.ImageDraw, text: str, x: int, y: int, *, size: int, color: str,
               width: int = 382) -> None:
    font = japanese_font(size)
    lines = []
    for raw_line in text.splitlines():
        active = ""
        for character in raw_line:
            if active and pen.textlength(active + character, font=font) > width:
                lines.append(active)
                active = ""
            active += character
        lines.append(active)
    for line in lines:
        pen.text((x, y), line, font=font, fill=color, anchor="lt")
        y += size + 7


def ego_outline(map_image: Image.Image) -> tuple[float, float] | None:
    # The recorded ego car has a compact dark contour over the map. When its outline
    # is ambiguous after GIF palette quantization, retain the original frame as-is.
    pixels = np.asarray(map_image)
    yy, xx = np.nonzero(np.all((pixels >= 52) & (pixels <= 69), axis=2))
    if not 12 <= len(xx) <= 130 or np.ptp(xx) > 24 or np.ptp(yy) > 24:
        return None
    return float((xx.min() + xx.max()) / 2), float((yy.min() + yy.max()) / 2)


def draw_clip(clip: Clip, map_image: Image.Image, step: int, caption: str) -> Image.Image:
    row = clip.drive.rows[step]
    canvas = Image.new("RGB", (800, 450), "#14242e")
    pen = ImageDraw.Draw(canvas)
    image_left, image_top = 18, 47
    scale = min(350 / map_image.width, 370 / map_image.height)
    scaled = map_image.resize((round(map_image.width * scale), round(map_image.height * scale)),
                              Image.Resampling.LANCZOS)
    canvas.paste(scaled, (image_left, image_top))
    draw_block(pen, clip.topic, 18, 14, size=21, color="#a9dce1", width=730)
    right = 388
    title = f'{clip.drive.result["experiment_id"]}　{clip.title}'
    draw_block(pen, title, right, 58, size=22, color="#ffffff")
    result, episode = clip.drive.result, clip.drive.episode
    step_tag = "SXS" if result["map"] == "SXS" or result["stage"] == "retention_scs" else "SCS"
    steps = result[f"{step_tag.lower()}_timesteps"]
    details = (f'{result["map"]}シード{result["map_seed"]}   初速 {episode["initial_speed_kmh"]:.0f} km/h'
               f'   {step_tag} {steps:,}遷移')
    draw_block(pen, details, right, 104, size=15, color="#b7cad3")
    pen.line((right, 141, 779, 141), fill="#57717e")
    clock = f'{row["time_s"]:.1f} 秒　　{row["speed_kmh"]:.1f} km/h'
    draw_block(pen, clock, right, 160, size=29, color="#ffffff")
    if step:
        commands = applied_controls(row, 2 if row["action_id"] is None else 0, separator="　")
        draw_block(pen, commands, right, 217, size=16, color="#d3e4ea")
    pen.rounded_rectangle((right, 260, 779, 387), radius=10, fill="#213946")
    draw_block(pen, caption, right + 15, 279, size=22, color="#fcdfab", width=354)
    draw_block(pen, "走行の抜粋　表示時刻は実測値", right, 419, size=15, color="#d3e4ea")
    draw_block(pen, "青緑の線  指定経路　 紫印  自車の目印", 18, 426, size=15, color="#ffffff")
    indexed = canvas.quantize(colors=96)
    if center := ego_outline(map_image):
        x, y = image_left + center[0] * scale, image_top + center[1] * scale
        palette = list(indexed.getpalette())
        palette.extend([0] * (768 - len(palette)))
        marker_index = 110
        palette[marker_index * 3:marker_index * 3 + 3] = [154, 35, 179]
        indexed.putpalette(palette)
        marker = ImageDraw.Draw(indexed)
        marker.ellipse((x - 8, y - 8, x + 8, y + 8), outline=marker_index, width=2)
        marker.polygon(((x - 6, y - 18), (x + 6, y - 18), (x, y - 10)), fill=marker_index)
    return indexed


def make_digest(root: Path, clips: list[Clip], destination: Path) -> int:
    frames, durations = [], []
    for clip in clips:
        drive = clip.drive
        events, indices = clip_timesteps(drive)
        with Image.open(root / drive.result["gif"]) as source:
            if source.n_frames != len(drive.rows) or source.width <= TELEMETRY_PANEL_WIDTH:
                raise ValueError(f'{drive.result["case_id"]}: 動画フレームと操作ログが対応していません。')
            for step in indices:
                source.seek(step)
                expected_ms = round(drive.result["control_dt_s"] * 1000)
                if source.info.get("duration") != expected_ms:
                    raise ValueError(f'{drive.result["case_id"]}: GIFフレームと操作周期が対応していません。')
                view = source.convert("RGB").crop((0, 0, source.width - TELEMETRY_PANEL_WIDTH, source.height))
                caption = events[max(event for event in events if event <= step)]
                frames.append(draw_clip(clip, view, step, caption))
                if step == drive.end["step"]:
                    durations.append(2100 if drive.top_speed < 1 else 1350)
                else:
                    durations.append(650 if step in events else 130)
    with NamedTemporaryFile(prefix=destination.stem, suffix=".gif", dir=destination.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        frames[0].save(temporary, save_all=True, append_images=frames[1:], duration=durations,
                       optimize=True, disposal=1, loop=0)
        with Image.open(temporary) as check:
            rendered_ms = 0
            for index in range(check.n_frames):
                check.seek(index)
                check.load()
                rendered_ms += check.info["duration"]
        if rendered_ms != sum(durations):
            raise ValueError("ダイジェストの再生時間が予定と一致しません。")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return rendered_ms


def build_walkthrough(output_root: Path, *, require_complete: bool = False) -> Path:
    root = output_root.resolve()
    configuration = read_json(root / "P/effective_config.json")
    if not configuration:
        raise ValueError(f"{root}: Pの実効設定が見つかりません。")
    environment = configuration["environment"]
    weight = environment["lookahead"]["prediction_reward_weight"]
    mode = action_mode(environment)
    final, diagnostics = evaluation_results(root)
    expected = expected_cases()
    pending = [identifier for identifier in expected if identifier not in final
               or not asset(root, final[identifier].get("gif"))]
    if require_complete and pending:
        raise ValueError(f"{root}: 最終評価またはGIFの待機中 {', '.join(pending)}")
    a = [row for row in final.values() if row["stage"] == "comparison_sxs" and row["experiment_id"].startswith("A-")]
    c = [row for row in final.values() if row["stage"] == "comparison_sxs" and row["experiment_id"].startswith("C-")]
    baseline = [row for row in final.values() if row["stage"] == "pretraining_scs"]
    inventory = f"最終評価・GIFは {len(expected) - len(pending)}/{len(expected)} 件。"
    if mode is not None:
        inventory = f"{mode} · {inventory}"
    overview = (f"PのSCS旋回通過 {count_label(baseline, 'turn_pass_rate')}。"
                f"SXSのゴール到達は、A {count_label(a, 'success_rate')}、"
                f"C {count_label(c, 'success_rate')}。")
    path = root / "report/driving_walkthrough.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    pairings = sxs_pairs(final)
    sample_pair = select_sxs_pair(pairings)
    checkpoints = selected_checkpoints(root, final, diagnostics, sample_pair)
    clips = clip_list(root, final, sample_pair, checkpoints)
    digest = ""
    if clips:
        digest_name = "driving_walkthrough.gif"
        rendered_ms = make_digest(root, clips, path.with_name(digest_name))
        digest = (f'<div class="digest"><a href="{digest_name}"><img src="{digest_name}"'
                  ' alt="代表走行の字幕付きダイジェスト">'
                  f'</a><p><a href="{digest_name}">字幕付きGIFを開く（約 {round(rendered_ms / 1000)} 秒）'
                  '</a></p></div>')
    links = "".join((
        source_link(root, "report/analysis.html", "詳しい分析レポート"),
        source_link(root, "report/gifs.html", "すべての走行GIF"),
        source_link(root, "report/weight_comparison.html", "先読み重みの比較"),
        source_link(root, ACTION_COMPARISON, "離散行動と連続行動の比較"),
    ))
    navigation = list(NAVIGATION)
    sections = [
        section("start", "学習済みシード5で発進から右カーブへ", seed_five(root, final, diagnostics)),
        section("sxs", "交差点で事前学習の効果を見る", sxs(root, pairings, diagnostics)),
    ]
    if checkpoints:
        navigation.insert(2, ("checkpoints", "学習途中とその後"))
        sections.append(section("checkpoints", "学習途中とその後を比べる", checkpoint_section(root, checkpoints)))
    sections.append(section("retention", "追加学習のあと、SCSに戻す", retention(root, final)))
    navigation_html = "".join(f'<a href="#{name}">{label}</a>' for name, label in navigation)
    document = f"""<!doctype html>
<html lang="ja"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MetaDrive × PPO 代表走行の解説</title><style>{CSS}</style></head>
<body><header><small>先読み誤差の報酬重み {escaped(weight)} · {escaped(inventory)}</small>
<h1>MetaDrive × PPO 代表走行の解説</h1>
<nav aria-label="目次">{navigation_html}</nav></header>
<main><p class="summary">{escaped(overview)}</p>
{digest}
{paragraph("GIFの時刻はシミュレーション内の時刻です。青緑の線が指定経路、緑の軌跡の先に自車があります。"
           "停止は 1 km/h 未満が2秒以上続いた区間です。", note=True)}
{"".join(sections)}
<footer>{paragraph("各数値は固定条件で1回ずつ決定論的に走らせた評価です。"
                     "報酬の観測差から操作選択の原因までは特定できません。", note=True)}
<nav aria-label="関連レポート">{links}</nav></footer>
</main></body></html>
"""
    _write_text(path, document)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--require-complete", action="store_true")
    options = parser.parse_args(argv)
    try:
        result = build_walkthrough(options.output_root, require_complete=options.require_complete)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
