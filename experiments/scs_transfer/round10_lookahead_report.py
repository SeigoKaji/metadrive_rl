"""Compare Round 10 policies trained with different prediction horizons."""

from __future__ import annotations

import argparse
from pathlib import Path

from input_attribution.reporting import _write_text

from .compare_weights import _trace
from .report import paragraph, section, table
from .report_assets import PROJECT, read_csv, read_json
from .round8_settings import CHECKPOINTS, MAP_SEEDS, REQUESTED_TIMESTEPS
from .round9_report import DIRECTIONS, Evaluation, _number, _values
from .round10_assets import DEFAULT_ASSETS, LOOKAHEAD_ASSETS, MATRIX_ASSETS, ORIGINAL_ASSETS, ReportAssets
from .round10_matrix_report import (
    DEFAULT_EXISTING, DEFAULT_ROOT as DEFAULT_MATRIX, Run, _brake_before_entry, _goal_in_lane,
    _load_run as _load_baseline, _turn_marker,
)
from .round10_report import (
    _entry_speeds, _outcome_flags, _page, _require_archived_arrival_reward, _require_archived_output_roots,
)
from .run_round9 import TARGET_LANES


DEFAULT_ROOT = PROJECT / "outputs/ppo_round10_time_lookahead"
DEFAULT_HTML = PROJECT / "docs/round10_lookahead.html"
HORIZONS = {"single_5s": [5.0], "multi_1to5s": [1.0, 2.0, 3.0, 4.0, 5.0]}
LABELS = {"baseline": "1秒先の1点（対照）", "single_5s": "5秒先の1点", "multi_1to5s": "1〜5秒先の5点"}


def _load_variant(root: Path, variant: str, trial: str, direction: str) -> Run:
    run_root = root / variant / trial
    directory = run_root / "roach" / direction
    config = read_json(directory / "effective_config.json")
    summary = read_json(directory / "training_summary.json")
    run = Run(REQUESTED_TIMESTEPS, trial, direction, run_root, {}, summary.get("status"),
              summary.get("actual_stage_timesteps"), False)
    if not config:
        return run

    horizons = HORIZONS[variant]
    observation_dim = 277 + 3 * len(horizons)
    env, ppo = config["environment"], config["ppo"]
    _require_archived_arrival_reward(directory / "effective_config.json", env)
    lookahead = env["lookahead"]
    seed = MAP_SEEDS[direction]
    if (
        config["trial"] != trial or config["smoke"] or config["requested_total_timesteps"] != REQUESTED_TIMESTEPS
        or config["transfer"]["source_model_sha256"] is not None
        or env["scenario_seeds"] != [seed] or env["observation_space"]["shape"] != [observation_dim]
        or not env["start_lane_observation"] or env["spawn_speed_kmh"] != 0
        or env["progress_reward_mode"] != "target_route" or env["speed_reward_mode"] != "roach"
        or env["road_speed_limit_kmh"] != 60 or env["host"]["vehicle_config"]["max_speed_km_h"] != 80
        or env["host"]["speed_reward"] != 0.1 or lookahead["lateral_accel_weight"] != 0.1
        or lookahead.get("lookahead_times_s", [lookahead["lookahead_time_s"]]) != horizons
        or lookahead["lookahead_time_s"] != horizons[-1] or lookahead["lateral_lookahead_s"] != 1.0
        or lookahead["observation_normalization_m"] != 100.0 or lookahead["prediction_reward_weight"] != 0.6
        or env["route_points"]["distances_m"] != [5, 25, 50, 75, 100]
        or ppo["rl_seed"] != 0 or ppo["device"].split(":")[0] != "cuda"
    ):
        raise ValueError(f"{directory}: 予測時点の比較条件と学習設定が一致しません")
    for step in CHECKPOINTS:
        final = step == CHECKPOINTS[-1]
        suffix = "" if final else f"-{step:08d}"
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
            or result["lookahead_variant"] != variant or result["prediction_horizons_s"] != horizons
            or result["training_device"] != "cuda" or result["evaluation_device"] != "cpu"
            or (result["trial"], result["requested_total_timesteps"]) != (trial, REQUESTED_TIMESTEPS)
            or result["case_id"] != case_id or result["x_timesteps"] != step or result["map_seed"] != seed
            or result["target_lane_number"] != TARGET_LANES[direction]
            or result["deterministic"] is not True or result["evaluation_episodes"] != 1
            or result["profile_sha256"] != env["source"]["sha256"]
            or result["model_sha256"] != ledger.get("model_sha256")
            or final and result["model_sha256"] != summary.get("model_sha256")
            or len(result["initial_observation"]) != observation_dim
            or any([point["time_s"] for point in row["prediction_horizons"]] != horizons for row in rows)
        ):
            raise ValueError(f"{path}: 評価記録が学習時の条件またはチェックポイントと一致しません")
        run.evaluations[step] = Evaluation(path, result, rows)
    return run


def _label(variant: str, run: Run) -> list[str]:
    return _values(f"試験{run.trial}", DIRECTIONS[run.direction], LABELS[variant])


def _final_row(variant: str, run: Run, assets: ReportAssets) -> list[str]:
    config = assets.link(run.directory / "effective_config.json", "設定")
    training_path = run.directory / "training_episodes.csv"
    training_episodes = read_csv(training_path)
    training_goals = "—"
    if training_episodes:
        goals = sum(episode["goal_reached"] == "True" for episode in training_episodes)
        count = f"{goals:,}/{len(training_episodes):,}"
        if run.training_status != "success":
            count += "（途中）"
        training_goals = assets.link(training_path, count)
    if (final := run.final) is None:
        status = {
            "running": "学習中", "success": "最終評価待ち", "interrupted": "学習中断", "failed": "学習エラー",
        }.get(run.training_status, "学習開始待ち")
        if run.training_steps is not None:
            status += f"（{run.training_steps:,} 遷移）"
        return _label(variant, run) + _values(status, "—", "—", "—", "—", "—") + [training_goals, config]

    flags = _outcome_flags(final)
    actual, target = _entry_speeds(final)
    links = [config, *assets.evaluation_links(run, final)]
    return _label(variant, run) + _values(
        final.outcome, _turn_marker(flags.entry, flags.in_lane_entry),
        _turn_marker(flags.passage, flags.in_lane_passage), "達成" if _goal_in_lane(final) else "未達",
        f"{_number(actual)} / {_number(target)}" if actual is not None else "—", _number(final.progress),
    ) + [training_goals, " · ".join(filter(None, links))]


def _checkpoint_row(variant: str, run: Run, assets: ReportAssets) -> list[str]:
    evaluations = list(run.evaluations.values())
    flags = [_outcome_flags(evaluation) for evaluation in evaluations]
    counts = (sum(flag.in_lane_entry for flag in flags), sum(flag.in_lane_passage for flag in flags),
              sum(_goal_in_lane(evaluation) for evaluation in evaluations), sum(flag.stopped_until_timeout for flag in flags))
    entered = [braked for evaluation in evaluations if (braked := _brake_before_entry(evaluation, moving_only=True)) is not None]
    braking = f"{entered.count(True)}/{len(entered)}" if entered else "—"
    latest = evaluations[-1] if evaluations else None
    return _label(variant, run) + _values(
        f"{len(evaluations)}/{len(CHECKPOINTS)}",
        *(f"{count}/{len(evaluations)}" if evaluations else "—" for count in counts), braking,
    ) + [assets.link(latest.filename, f"{latest.result['x_timesteps']:,}") if latest else ""]


def _overview(runs: list[tuple[str, Run]]) -> str:
    if any(len(run.evaluations) != len(CHECKPOINTS) for _, run in runs):
        return ""
    rows = []
    for variant, label in LABELS.items():
        flags = [_outcome_flags(evaluation) for key, run in runs if key == variant
                 for evaluation in run.evaluations.values()]
        counts = (sum(flag.in_lane_entry for flag in flags), sum(flag.in_lane_passage for flag in flags),
                  sum(flag.goal for flag in flags), sum(flag.stopped_until_timeout for flag in flags))
        rows.append(_values(label, *(f"{count}/{len(flags)}" for count in counts)))
    return section("overview", "先読み条件別の評価集計", table(
        ("先読み時点", "指定車線維持で旋回進入", "指定車線維持で旋回通過", "ゴール到達", "停止したまま時間切れ"),
        rows,
    ) + paragraph(
        "各条件は試験A・Dの右折・左折それぞれ19時点、計76走です。ゴール到達には途中で指定車線を外れた走行も含めます。",
        note=True,
    ))


def write_report(root: Path, destination: Path, matrix_root: Path = DEFAULT_MATRIX,
                 existing_root: Path = DEFAULT_EXISTING, *, assets_dir: Path | None = None) -> None:
    _require_archived_output_roots(root, matrix_root, existing_root)
    if assets_dir is None and (root, destination, matrix_root, existing_root) == (
        DEFAULT_ROOT, DEFAULT_HTML, DEFAULT_MATRIX, DEFAULT_EXISTING,
    ):
        assets_dir = DEFAULT_ASSETS
    assets = ReportAssets(destination, assets_dir, {
        existing_root: ORIGINAL_ASSETS, matrix_root: MATRIX_ASSETS, root: LOOKAHEAD_ASSETS,
    })
    runs = []
    for trial in ("A", "D"):
        for direction in DIRECTIONS:
            runs.append(("baseline", _load_baseline(matrix_root, existing_root, REQUESTED_TIMESTEPS, trial, direction)))
            runs.extend((variant, _load_variant(root, variant, trial, direction)) for variant in HORIZONS)
    assets.publish_profiles(existing_root, root, tuple(HORIZONS))
    for _, run in runs:
        assets.publish_run(run)

    complete = sum(variant != "baseline" and len(run.evaluations) == len(CHECKPOINTS) for variant, run in runs)
    status = paragraph(f"新規8条件のうち、学習と全19時点の評価が完了した条件は {complete}/8 件です。")
    final = section("final", "最終モデルの走行結果", table(
        ("学習設定", "コース", "先読み時点", "終了理由", "旋回進入", "旋回通過", "車線維持でゴール",
         "進入速度 / 目標 (km/h)", "車線内進捗 (m)", "学習中のゴール / 終了エピソード", "記録"),
        [_final_row(variant, run, assets) for variant, run in runs],
    ) + paragraph(
        "学習中のゴール数は、PPOが探索しながらデータを集めた際に終了した走行の集計です。"
        "最終モデルの評価は固定コースで決定論的に1走行です。"
        "車線内進捗は、出発から最初に指定車線を外れるまでに指定経路に沿って進んだ最大距離です。", note=True,
    ))
    checkpoints = section("checkpoints", "途中・最終モデルの評価", table(
        ("学習設定", "コース", "先読み時点", "評価済み時点", "車線維持で進入", "車線維持で通過",
         "車線維持でゴール", "停止したまま時間切れ", "入口前ブレーキ / 入口到達", "直近の評価 (遷移数)"),
        [_checkpoint_row(variant, run, assets) for variant, run in runs],
    ) + paragraph(
        "各時点で固定コースを決定論的に1走行しました。19時点は同じ学習の保存モデルです。"
        "入口前ブレーキは、指定経路に投影した位置が旋回入口に達した走行のうち、前もって速度1 km/h以上で"
        "負のペダル指令を出した走行を数えます。", note=True,
    ))
    conditions = section("conditions", "学習条件", table(
        ("先読み時点", "観測の次元数", "予測点の座標正規化", "学習デバイス", "評価デバイス"),
        [_values(LABELS["baseline"], 280, "±10 m", "CPU", "CPU"),
         _values(LABELS["single_5s"], 280, "±100 m", "GPU", "CPU"),
         _values(LABELS["multi_1to5s"], 292, "±100 m", "GPU", "CPU")],
    ) + paragraph(
        "初速0 km/h、制限速度60 km/h、車両最高速度80 km/h、学習seed 0で、各試験の右折・左折を独立に学習します。"
        "1モデルにつき32環境×1,024ステップを19回収集し、60万指定の実学習量は622,592遷移です。"
        "指定経路の進捗報酬とRoach速度報酬を使用します。弧長5・25・50・75・100 m先の経路点は全条件で±100 mで正規化します。"
    ) + paragraph(
        "各時点の予測ペナルティに同じ重み0.6を使用し、有効な時点のペナルティを算術平均します。"
        "全時点が無効なら予測ペナルティは0です。横加速度ペナルティは先読み1秒、重み0.1で各ステップ1回加わります。"
        "新条件のGIFには入力の5秒先の点を描きます。5点版の時系列図は、5秒先の予測誤差と"
        "有効時点の平均誤差を別の線で表示します。予測ペナルティは有効時点での平均です。", note=True,
    ) + paragraph(
        "1秒先の対照には保存済みのCPU学習結果を使用しています。"
        "対照との比較には、予測点の座標正規化と学習デバイスの違いも含まれます。", note=True,
    ))
    navigation = " · ".join(filter(None, (
        assets.link(PROJECT / "docs/experiment_dashboard.html", "実験ダッシュボード"),
        '<a href="#final">最終モデル</a>', '<a href="#checkpoints">各時点の評価</a>', '<a href="#conditions">学習条件</a>',
    )))
    body = _overview(runs) + final + checkpoints + conditions
    _write_text(destination, _page("Round 10　予測する時点を変えた比較", navigation, body, status))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--matrix-root", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--existing-root", type=Path, default=DEFAULT_EXISTING)
    parser.add_argument("--assets-dir", type=Path, help="Publish files beside a custom HTML output")
    args = parser.parse_args()
    assets_dir = args.assets_dir.resolve() if args.assets_dir is not None else None
    write_report(args.root.resolve(), args.html.resolve(), args.matrix_root.resolve(), args.existing_root.resolve(),
                 assets_dir=assets_dir)


if __name__ == "__main__":
    main()
