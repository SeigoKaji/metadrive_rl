"""Render the independent Round 10 runs for both PPO trials, directions, and budgets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from input_attribution.reporting import _write_text

from .compare_weights import _trace
from .report import paragraph, section, table
from .report_assets import PROJECT, read_csv, read_json
from .round6_settings import INITIAL_LEARNING_RATE, N_STEPS, NUM_ENVS, TRIALS
from .round8_settings import CHECKPOINTS, MAP_SEEDS, ROLLOUT_SIZE
from .round9_report import DIRECTIONS, Evaluation, _number, _values
from .round10_assets import DEFAULT_ASSETS, MATRIX_ASSETS, ORIGINAL_ASSETS, ReportAssets
from .round10_report import (
    _entry_speeds, _outcome_flags, _page, _require_archived_arrival_reward, _require_archived_output_roots,
)
from .run_round9 import TARGET_LANES
from .telemetry import STOP_SPEED_KMH


DEFAULT_ROOT = PROJECT / "outputs/ppo_round10_matrix"
DEFAULT_EXISTING = PROJECT / "outputs/ppo_round10"
DEFAULT_HTML = PROJECT / "docs/round10_matrix.html"
BUDGET_LABELS = {600_000: "60万", 1_200_000: "120万"}
EXISTING_RUNS = {(600_000, "A", "X-L"), (600_000, "D", "X-R")}


@dataclass(frozen=True)
class Run:
    budget: int
    trial: str
    direction: str
    root: Path
    evaluations: dict[int, Evaluation]
    training_status: str | None
    training_steps: int | None
    reused: bool

    @property
    def directory(self) -> Path:
        return self.root / "roach" / self.direction

    @property
    def rollouts(self) -> int:
        return (self.budget + ROLLOUT_SIZE - 1) // ROLLOUT_SIZE

    @property
    def final(self) -> Evaluation | None:
        return self.evaluations.get(self.rollouts * ROLLOUT_SIZE)

    @property
    def label(self) -> list[str]:
        return _values(f"試験{self.trial}", DIRECTIONS[self.direction], BUDGET_LABELS[self.budget])


def _load_run(root: Path, existing: Path, budget: int, trial: str, direction: str) -> Run:
    reused = (budget, trial, direction) in EXISTING_RUNS
    run_root = existing if reused else root / str(budget) / trial
    directory = run_root / "roach" / direction
    config = read_json(directory / "effective_config.json")
    summary = read_json(directory / "training_summary.json")
    status = summary.get("status")
    steps = summary.get("actual_stage_timesteps")
    trained = status == "success"
    run = Run(budget, trial, direction, run_root, {}, status, steps, reused)
    if not config:
        return run

    seed = MAP_SEEDS[direction]
    env, ppo = config["environment"], config["ppo"]
    _require_archived_arrival_reward(directory / "effective_config.json", env)
    host = env["host"]
    trial_settings = TRIALS[trial]
    if (
        config["trial"] != trial or config["smoke"] or config["requested_total_timesteps"] != budget
        or config["transfer"]["source_model_sha256"] is not None
        or env["map_name"] != "X" or env["scenario_seeds"] != [seed] or env["spawn_speed_kmh"] != 0
        or env["progress_reward_mode"] != "target_route" or env["speed_reward_mode"] != "roach"
        or env["road_speed_limit_kmh"] != 60 or host["vehicle_config"]["max_speed_km_h"] != 80
        or host["speed_reward"] != 0.1 or env["lookahead"]["lateral_accel_weight"] != 0.1
        or env["lookahead"]["lookahead_time_s"] != 1.0 or env["route_points"]["distances_m"] != [5, 25, 50, 75, 100]
        or env["observation_space"]["shape"] != [280] or not env["start_lane_observation"]
        or ppo["rl_seed"] != 0 or (ppo["num_envs"], ppo["n_steps"]) != (NUM_ENVS, N_STEPS)
        or ppo["batch_size"] != trial_settings.batch_size or ppo["n_epochs"] != trial_settings.n_epochs
        or ppo["learning_rate"] != INITIAL_LEARNING_RATE or ppo["learning_rate_final"] != trial_settings.final_learning_rate
        or ppo["planned_rollouts"] != run.rollouts
        or ppo["learning_rate_schedule"] != ("linear_by_rollout" if trial == "D" else "constant")
        or trained and (steps != run.rollouts * ROLLOUT_SIZE or summary["trial"] != trial)
    ):
        raise ValueError(f"{directory}: Round 10再試験の設定または学習記録が一致しません")
    initial = read_json(directory / "initialization.json")
    if trained and (
        not initial or initial["timesteps"] != 0 or initial["optimizer_state_entries"] != 0
        or initial["rl_seed"] != 0 or initial["source_model_sha256"] is not None
    ):
        raise ValueError(f"{directory}: 新規初期化の記録が一致しません")
    for rollout in range(1, run.rollouts + 1):
        step = rollout * ROLLOUT_SIZE
        suffix = "" if rollout == run.rollouts else f"-{step:08d}"
        case_id = f"{direction}-X-{seed}-roach{suffix}"
        path = run_root / "evaluation" / case_id / "result.json"
        result = read_json(path)
        if not result or result.get("status") != "success":
            continue
        _require_archived_arrival_reward(path, result)
        rows = _trace(run_root, result)
        ledger = read_json(directory / "checkpoints" / f"{step:08d}.json")
        if (
            not rows or len(rows) < 2 or rows[0]["speed_kmh"] != 0 or not rows[0]["in_target_lane"]
            or result["case_id"] != case_id or result["x_timesteps"] != step or result["map_seed"] != seed
            or result["target_lane_number"] != TARGET_LANES[direction]
            or result["deterministic"] is not True or result["evaluation_episodes"] != 1
            or result["progress_reward_mode"] != "target_route" or result["speed_reward_mode"] != "roach"
            or result["profile_sha256"] != env["source"]["sha256"]
            or result["model_sha256"] != ledger.get("model_sha256")
            or rollout == run.rollouts and result["model_sha256"] != summary.get("model_sha256")
            or not reused and (result["trial"], result["requested_total_timesteps"]) != (trial, budget)
        ):
            raise ValueError(f"{path}: 評価時の条件またはチェックポイントが一致しません")
        run.evaluations[step] = Evaluation(path, result, rows)
    return run


def _goal_in_lane(evaluation: Evaluation) -> bool:
    return evaluation.episode["success"] and not evaluation.episode["lane_departure"]


def _turn_marker(achieved: bool, in_lane: bool) -> str:
    return "車線維持" if in_lane else "車線逸脱あり" if achieved else "未達"


def _brake_before_entry(evaluation: Evaluation, *, moving_only: bool = False) -> bool | None:
    rows = evaluation.rows
    first_entry = next((index for index, row in enumerate(rows)
                        if row["route_s_m"] >= row["turn_start_s_m"]), None)
    if first_entry is None:
        return None
    # Each row logs the action applied to the preceding state and the position after it.
    return any(row["requested_action"][1] < 0 and (not moving_only or before["speed_kmh"] >= STOP_SPEED_KMH)
               for before, row in zip(rows[:first_entry], rows[1:first_entry + 1]))


def _final_rows(runs: list[Run], assets: ReportAssets) -> list[list[str]]:
    rows = []
    for run in runs:
        config_link = assets.link(run.directory / "effective_config.json", "設定")
        origin = "既存結果" if run.reused else "新規学習"
        training_path = run.directory / "training_episodes.csv"
        episodes = read_csv(training_path) if run.training_status == "success" else []
        training_goals = "—"
        if episodes:
            goals = sum(episode["goal_reached"] == "True" for episode in episodes)
            training_goals = assets.link(training_path, f"{goals:,}/{len(episodes):,}")
        if (evaluation := run.final) is None:
            state = {
                "running": "学習中",
                "success": "最終評価待ち",
                "interrupted": "学習中断",
                "failed": "学習エラー",
            }.get(run.training_status, "学習開始待ち")
            if run.training_steps is not None:
                state += f"（{run.training_steps:,} 遷移）"
            rows.append(run.label + _values(origin, state, "—", "—", "—", "—", "—") + [training_goals, config_link])
            continue
        flags = _outcome_flags(evaluation)
        actual, target = _entry_speeds(evaluation)
        links = [config_link, *assets.evaluation_links(run, evaluation)]
        rows.append(run.label + _values(
            origin, evaluation.outcome, _turn_marker(flags.entry, flags.in_lane_entry),
            _turn_marker(flags.passage, flags.in_lane_passage), "達成" if _goal_in_lane(evaluation) else "未達",
            f"{_number(actual)} / {_number(target)}" if actual is not None else "—",
            _number(evaluation.progress),
        ) + [training_goals, " · ".join(filter(None, links))])
    return rows


def _checkpoint_rows(runs: list[Run], assets: ReportAssets) -> list[list[str]]:
    rows = []
    for run in runs:
        windows = [("60万時点まで", CHECKPOINTS[-1])]
        if run.budget == 1_200_000:
            windows.append(("全時点", run.rollouts * ROLLOUT_SIZE))
        for label, limit in windows:
            evaluations = [evaluation for step, evaluation in run.evaluations.items() if step <= limit]
            counted = len(evaluations)
            flags = [_outcome_flags(evaluation) for evaluation in evaluations]
            counts = (
                sum(flag.entry for flag in flags), sum(flag.in_lane_entry for flag in flags),
                sum(flag.passage for flag in flags), sum(flag.in_lane_passage for flag in flags),
                sum(_goal_in_lane(evaluation) for evaluation in evaluations),
                sum(flag.stopped_until_timeout for flag in flags),
            )
            outcomes = [f"{value}/{counted}" if counted else "—" for value in counts]
            entry_brakes = [_brake_before_entry(evaluation) for evaluation in evaluations]
            entered = sum(value is not None for value in entry_brakes)
            moving = sum(_brake_before_entry(evaluation, moving_only=True) is True for evaluation in evaluations)
            braking = f"{moving}/{entered}（停止中も含む指令 {entry_brakes.count(True)}件）" if entered else "—"
            linked = ""
            if evaluations:
                latest = evaluations[-1]
                linked = assets.link(latest.filename, f"{latest.result['x_timesteps']:,}")
            rows.append(run.label + _values(label, f"{counted}/{limit // ROLLOUT_SIZE}", *outcomes, braking) + [linked])
    return rows


def write_report(root: Path, destination: Path, existing: Path = DEFAULT_EXISTING, *, assets_dir: Path | None = None) -> None:
    _require_archived_output_roots(root, existing)
    if assets_dir is None and (root, destination, existing) == (DEFAULT_ROOT, DEFAULT_HTML, DEFAULT_EXISTING):
        assets_dir = DEFAULT_ASSETS
    assets = ReportAssets(destination, assets_dir, {existing: ORIGINAL_ASSETS, root: MATRIX_ASSETS})
    runs = [_load_run(root, existing, budget, trial, direction)
            for trial in ("A", "D") for direction in DIRECTIONS for budget in BUDGET_LABELS]
    assets.publish_profiles(existing)
    for run in runs:
        assets.publish_run(run)
    complete = sum(run.final is not None and len(run.evaluations) == run.rollouts for run in runs)
    status = paragraph(f"学習と全時点の評価が完了した条件は {complete}/{len(runs)} 件です。")
    final = section("final", "最終モデル", table(
        ("学習設定", "コース", "指定ステップ", "学習記録", "終了理由", "旋回進入", "旋回通過",
         "車線維持でゴール", "進入速度 / 目標 (km/h)", "車線内進捗 (m)",
         "学習中のゴール / 終了エピソード", "記録"),
        _final_rows(runs, assets),
    ) + paragraph(
        "「学習中のゴール」は、PPOが探索しながら走行データを集めた際に終了したエピソードの集計です。"
        "最終モデルの評価は固定コースで決定論的に1走行しました。"
        "車線内進捗は、出発から最初に指定車線を外れるまでの最大距離です。", note=True,
    ))
    checkpoints = section("checkpoints", "途中・最終モデルの評価", table(
        ("学習設定", "コース", "指定ステップ", "集計範囲", "評価済み時点", "旋回進入", "車線維持で進入",
         "旋回通過", "車線維持で通過", "車線維持でゴール", "停止したまま時間切れ", "走行中の入口前ブレーキ / 入口到達",
         "直近の評価 (遷移数)"),
        _checkpoint_rows(runs, assets),
    ) + paragraph(
        "各時点で固定コースを決定論的に1走行しました。同じ学習から保存したモデルの集計です。"
        "60万時点までの比較は622,592遷移までの19時点を対象とします。", note=True,
    ) + paragraph(
        "ブレーキの分母は、指定経路に投影した位置が旋回の開始位置に達した走行数です。"
        "分子は、入口に達する前に車速1 km/h以上で負のペダル指令を出した走行数です。"
        "括弧内は発進時などの1 km/h未満も含めた走行数です。", note=True,
    ))
    conditions = section("conditions", "学習条件", paragraph(
        "試験A・Dのそれぞれに右折と左折の条件を設けています。"
        "60万の右折D・左折Aには既存のRound 10の学習・評価結果を使います。"
        "すべてのモデルを学習シード0で初期化しています。"
        "初速0 km/h、制限速度60 km/h、車両最高速度80 km/h、入力280次元です。"
        "先読みの入力は1秒先の1点と、経路に沿って5・25・50・75・100 m先に置いた5点です。"
        "進捗報酬は指定経路を基準とし、Roach速度報酬と横加速度ペナルティの重みは各0.1です。"
        "1モデルあたり32環境で各1,024ステップを集めます。"
        "実学習量は60万指定で622,592遷移、120万指定で1,212,416遷移です。"
    ) + table(
        ("試験", "1回の更新に使う遷移数", "収集データの学習回数", "学習率"),
        [_values("A", 64, 10, "0.0003で固定"), _values("D", 256, 5, "0.0003 → 0.00003")],
    ) + paragraph(
        "試験Dは総学習量に合わせて学習率を線形に下げます。"
        "622,592遷移時点の学習率は60万版が0.00003、120万版が0.000165です。"
        "試験Dの予算比較には学習率の下がり方の差も含まれます。", note=True,
    ))
    navigation = " · ".join(filter(None, (
        assets.link(PROJECT / "docs/experiment_dashboard.html", "実験ダッシュボード"),
        '<a href="#final">最終モデル</a>',
        '<a href="#checkpoints">各時点の評価</a>',
        '<a href="#conditions">学習条件</a>',
    )))
    _write_text(destination, _page("Round 10　左右・試験A/Dの60万・120万ステップ比較",
                                   navigation, final + checkpoints + conditions, status))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--existing-root", type=Path, default=DEFAULT_EXISTING)
    parser.add_argument("--assets-dir", type=Path, help="Publish files beside a custom HTML output")
    args = parser.parse_args()
    assets_dir = args.assets_dir.resolve() if args.assets_dir is not None else None
    write_report(args.root.resolve(), args.html.resolve(), args.existing_root.resolve(), assets_dir=assets_dir)


if __name__ == "__main__":
    main()
