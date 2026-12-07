"""Report all 20 Round 10 and 11 models and their matched evaluations."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import file_digest, sha256
from math import ceil
from os.path import relpath
from pathlib import Path
from statistics import median
from urllib.parse import quote

from input_attribution.reporting import _write_text

from .compare_weights import _different_fields, _normalize_settings, _trace
from .report import escaped, local_path, paragraph, section, table
from .report_assets import PROJECT, read_csv, read_json
from .round6_settings import INITIAL_LEARNING_RATE, N_STEPS, NUM_ENVS, TRIALS
from .round8_settings import CHECKPOINTS, MAP_SEEDS, REQUESTED_TIMESTEPS
from .round9_report import DIRECTIONS, Evaluation, _number, _values
from .round10_assets import RUN_FILES, ReportAssets, _copy
from .round10_matrix_report import Run, _brake_before_entry, _goal_in_lane, _turn_marker
from .round10_report import _entry_speeds, _outcome_flags, _page
from .run_round9 import TARGET_LANES
from .run_round11 import CONDITIONS as TRAINING_CONDITIONS
from .run_round11 import CPU_LOOKAHEAD_OUTPUT, CPU_STANDARD_OUTPUT
from .run_round11 import LOOKAHEAD_OUTPUT as DEFAULT_ROOT
from .run_round11 import STANDARD_OUTPUT as DEFAULT_BASELINE
from .telemetry import STOP_SECONDS, STOP_SPEED_KMH


DEFAULT_HTML = PROJECT / "docs/round11_report.html"
DEFAULT_ASSETS = PROJECT / "docs/round11_artifacts"
CPU_HTML = PROJECT / "outputs/round11_metadrive_report.html"
CPU_PROGRESS_HTML = PROJECT / "outputs/round11_metadrive_progress.html"


@dataclass(frozen=True)
class Condition:
    name: str
    variant: str
    experiment_round: int
    horizons: tuple[float, ...]
    prediction_weight: float
    normalization_m: float
    observation_dim: int
    title: str

    @property
    def label(self) -> str:
        return f"{self.title} · 重み{self.prediction_weight:g}"


DISPLAY = {
    "standard_1s": ((1.0,), 10.0, "1秒先の1点"),
    "single_5s": ((5.0,), 100.0, "5秒先の1点"),
    "multi_1to5s": ((1.0, 2.0, 3.0, 4.0, 5.0), 100.0, "1〜5秒先の5点"),
}
CONDITIONS = tuple(
    Condition(name, variant, condition.experiment_round, horizons, condition.prediction_weight, normalization_m,
              condition.observation_dim, title)
    for variant, (horizons, normalization_m, title) in DISPLAY.items()
    for name, condition in TRAINING_CONDITIONS.items() if condition.variant == variant
)
PPO_TRIALS = ("A", "D")
METRIC_HEADERS = (
    "発進", "旋回進入", "車線維持で進入", "車線維持で通過", "指定車線でゴール（計）",
    "車線維持でゴール", "誤車線で到着", "停止・時間切れ", "車線外停止・時間切れ",
    "走行中の入口前負ペダル / 入口到達", "進入速度 / 目標（中央値、km/h）",
)
TRACE_FIELDS = (
    "speed_kmh", "in_target_lane", "route_s_m", "turn_start_s_m", "turn_footprint", "turn_phase",
    "on_route_road", "requested_action", "speed_reward_details",
)


@dataclass(frozen=True)
class Record:
    condition: Condition
    run: Run
    config: dict

    @property
    def label(self) -> str:
        return f"試験{self.run.trial} · {DIRECTIONS[self.run.direction]}"


def _require_fields(data: dict, expected: dict, path: Path) -> None:
    differences = [key for key, value in expected.items() if key not in data or data[key] != value]
    if differences:
        raise ValueError(f"{path}: 不一致の項目 {', '.join(differences)}")


def _require_arrival_settings(data: dict, path: Path, training_device: str) -> None:
    if training_device == "cpu":
        _require_fields(data, {"arrival_reward_mode": "metadrive"}, path)
        if data.get("arrival_reward_enabled", True) is not True:
            raise ValueError(f"{path}: MetaDrive標準の到達報酬が有効な設定が必要です")
    else:
        _require_fields(data, {"arrival_reward_enabled": False}, path)
        if data.get("arrival_reward_mode") is not None:
            raise ValueError(f"{path}: 到着報酬オフの設定が必要です")


def _load_record(root: Path, condition: Condition, trial: str, direction: str, training_device: str) -> Record:
    run_root = root / condition.name / trial
    directory = run_root / "roach" / direction
    path = directory / "effective_config.json"
    summary_path = directory / "training_summary.json"
    summary = read_json(summary_path)
    config = read_json(path)
    run = Run(REQUESTED_TIMESTEPS, trial, direction, run_root, {}, summary.get("status"),
              summary.get("actual_stage_timesteps"), False)
    record = Record(condition, run, config)
    if not config:
        return record

    env, ppo = config["environment"], config["ppo"]
    lookahead, host = env["lookahead"], env["host"]
    settings = TRIALS[trial]
    seed = MAP_SEEDS[direction]
    _require_fields(config, {"trial": trial, "smoke": False, "requested_total_timesteps": REQUESTED_TIMESTEPS}, path)
    _require_fields(config["transfer"], {"source_model_sha256": None}, path)
    _require_arrival_settings(env, path, training_device)
    _require_fields(env, {"map_name": "X", "scenario_seeds": [seed],
                          "spawn_speed_kmh": 0, "road_speed_limit_kmh": 60, "speed_reward_reference_kmh": 60,
                          "start_lane_observation": True, "progress_reward_mode": "target_route",
                          "speed_reward_mode": "roach"}, path)
    _require_fields(env["observation_space"], {"shape": [condition.observation_dim]}, path)
    _require_fields(env["route_points"], {"distances_m": [5, 25, 50, 75, 100]}, path)
    _require_fields(host, {"speed_reward": 0.1}, path)
    if training_device == "cpu":
        _require_fields(host, {"success_reward": 10.0, "out_of_road_penalty": 200.0}, path)
    _require_fields(host["vehicle_config"], {"max_speed_km_h": 80.0}, path)
    _require_fields(lookahead, {
        "lookahead_time_s": condition.horizons[-1], "prediction_reward_enabled": True,
        "prediction_reward_weight": condition.prediction_weight, "prediction_motion_model": "constant_acceleration",
        "lateral_accel_reward_enabled": True, "lateral_accel_weight": 0.1, "max_lateral_accel": 0.8,
    }, path)
    horizons = tuple(lookahead.get("lookahead_times_s", [lookahead["lookahead_time_s"]]))
    if (horizons != condition.horizons or lookahead.get("observation_normalization_m", 10) != condition.normalization_m
            or lookahead.get("lateral_lookahead_s", lookahead["lookahead_time_s"]) != 1):
        raise ValueError(f"{path}: 先読み時点・正規化幅・横加速度の先読みが実験条件と一致しません")
    _require_fields(ppo, {
        "rl_seed": 0, "num_envs": NUM_ENVS, "n_steps": N_STEPS, "vec_normalize": False,
        "batch_size": settings.batch_size, "n_epochs": settings.n_epochs, "learning_rate": INITIAL_LEARNING_RATE,
        "learning_rate_final": settings.final_learning_rate,
        "learning_rate_schedule": "linear_by_rollout" if trial == "D" else "constant",
    }, path)
    if ppo["device"].split(":")[0] != training_device:
        raise ValueError(f"{path}: 学習デバイスは {training_device} が必要です")
    profile = run_root / "input_profile.toml"
    if not profile.is_file():
        profile = run_root.parent / profile.name
    if sha256(profile.read_bytes()).hexdigest() != env["source"]["sha256"]:
        raise ValueError(f"{profile}: 実行時の入力プロファイルのハッシュが一致しません")
    if run.training_status == "success":
        _require_fields(summary, {"actual_stage_timesteps": CHECKPOINTS[-1], "checkpoints": list(CHECKPOINTS)},
                        summary_path)
        init_path = directory / "initialization.json"
        _require_fields(read_json(init_path), {"source_model_sha256": None, "rl_seed": 0, "timesteps": 0,
                                              "optimizer_state_entries": 0}, init_path)
        if training_device == "cuda":
            devices_path = directory / "training_devices.json"
            devices = read_json(devices_path)
            device = devices.get("policy_parameters", "")
            if (not device.startswith("cuda:") or devices.get("adam_moments") != [device]
                    or devices.get("sampled_rollout_batches", "").split(":")[0] != "cuda"):
                raise ValueError(f"{devices_path}: GPU上での学習を確認できません")

    for step in CHECKPOINTS:
        final = step == CHECKPOINTS[-1]
        suffix = "" if final else f"-{step:08d}"
        case_id = f"{direction}-X-{seed}-roach{suffix}"
        result_path = run_root / "evaluation" / case_id / "result.json"
        result = read_json(result_path)
        if not result:
            continue
        _require_arrival_settings(result, result_path, training_device)
        _require_fields(result, {
            "status": "success", "case_id": case_id, "x_timesteps": step, "trial": trial, "map_seed": seed,
            "target_lane_number": TARGET_LANES[direction], "evaluation_initial_speed_kmh": 0,
            "evaluation_episodes": 1, "deterministic": True,
            "requested_total_timesteps": REQUESTED_TIMESTEPS,
            "experiment_round": condition.experiment_round, "comparison_condition": condition.name,
            "lookahead_variant": condition.variant, "prediction_horizons_s": list(condition.horizons),
            "prediction_reward_weight": condition.prediction_weight, "training_device": training_device,
            "evaluation_device": "cpu", "profile_sha256": env["source"]["sha256"],
        }, result_path)
        ledger = read_json(directory / "checkpoints" / f"{step:08d}.json")
        rows = _trace(run_root, result)
        if (not rows or len(rows) < 2 or rows[0]["speed_kmh"] != 0 or not rows[0]["in_target_lane"]
                or result["model_sha256"] != ledger.get("model_sha256")
                or final and result["model_sha256"] != summary.get("model_sha256")
                or len(result["initial_observation"]) != condition.observation_dim
                or condition.variant != "standard_1s" and any(
                    tuple(point["time_s"] for point in row.get("prediction_horizons", [])) != condition.horizons
                    for row in rows
                )):
            raise ValueError(f"{result_path}: 評価ログが設定またはチェックポイントと一致しません")
        episode = result["episodes"][0]
        if training_device == "cpu" and episode["termination_reason"] in ("success", "wrong_lane_arrival"):
            _require_fields(rows[-1], {"reward_terminal": 10.0, "reward_total": 10.0}, result_path)
        measurements = [{key: row[key] for key in TRACE_FIELDS} for row in rows]
        run.evaluations[step] = Evaluation(result_path, result, measurements)
    return record


def _shared_settings(config: dict) -> dict:
    normalized = _normalize_settings(config)
    env = normalized["environment"]
    for key in ("lookahead_times_s", "lookahead_time_s", "observation_normalization_m", "lateral_lookahead_s"):
        env["lookahead"].pop(key, None)
    input_dim = env.pop("observation_space")["shape"][0]
    ppo = dict(normalized["ppo"])
    ppo.pop("observation_space")
    ppo["policy_architecture"] = ppo["policy_architecture"].replace(
        f"in_features={input_dim},", "in_features=observations,",
    )
    return {**normalized, "ppo": ppo}


def _check_settings(records: list[Record]) -> None:
    shared = {}
    for record in records:
        if record.config:
            key = (record.run.trial, record.run.direction)
            normalized = _shared_settings(record.config)
            baseline = shared.setdefault(key, normalized)
            if differences := _different_fields(baseline, normalized):
                raise ValueError(f"{record.run.directory}: 共通の学習設定に差があります ({', '.join(differences)})")


def _need_asset(run: Run, evaluation: Evaluation, key: str) -> Path:
    path = local_path(run.root, evaluation.result.get(key))
    if path is None:
        raise ValueError(f"{evaluation.filename}: {key} がありません")
    return path


def _check_complete(run: Run, training_device: str) -> None:
    if run.training_status != "success" or len(run.evaluations) != len(CHECKPOINTS) or run.final is None:
        raise ValueError(f"{run.directory}: 学習と全19時点の評価が必要です")
    for filename in RUN_FILES:
        if filename == "training_devices.json" and training_device == "cpu":
            continue
        if not (run.directory / filename).is_file():
            raise ValueError(f"{run.directory / filename}: 学習の記録がありません")
    for key in ("gif", "trajectory_plot", "timeseries_plot", "step_trace"):
        _need_asset(run, run.final, key)
    with (run.directory / "final.zip").open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != run.final.result["model_sha256"]:
            raise ValueError(f"{run.directory / 'final.zip'}: 最終評価のモデルと一致しません")


def _outside_lane_timeout(evaluation: Evaluation) -> bool:
    if not evaluation.episode["stopped_until_timeout"] or evaluation.episode["out_of_road"]:
        return False
    samples = ceil((STOP_SECONDS - 1e-9) / evaluation.result["control_dt_s"])
    executed = evaluation.rows[1:]
    return len(executed) >= samples and all(
        row["speed_kmh"] < STOP_SPEED_KMH and row["in_target_lane"] is False
        for row in executed[-samples:]
    )


def _metrics(evaluations: list[Evaluation]) -> list[str]:
    if not evaluations:
        return ["—"] * len(METRIC_HEADERS)
    size = len(evaluations)
    flags = [_outcome_flags(evaluation) for evaluation in evaluations]
    counts = [
        sum(evaluation.peak_speed >= STOP_SPEED_KMH for evaluation in evaluations),
        sum(flag.entry for flag in flags),
        sum(flag.in_lane_entry for flag in flags),
        sum(flag.in_lane_passage for flag in flags),
        sum(flag.goal for flag in flags),
        sum(_goal_in_lane(evaluation) for evaluation in evaluations),
        sum(evaluation.episode["termination_reason"] == "wrong_lane_arrival" for evaluation in evaluations),
        sum(flag.stopped_until_timeout for flag in flags),
        sum(_outside_lane_timeout(evaluation) for evaluation in evaluations),
    ]
    brakes = [_brake_before_entry(evaluation, moving_only=True) for evaluation in evaluations]
    reached = sum(value is not None for value in brakes)
    pairs = [_entry_speeds(evaluation) for evaluation in evaluations]
    actual = [speed for speed, target in pairs if speed is not None]
    desired = [target for speed, target in pairs if target is not None]
    speeds = "—"
    if actual:
        target_text = _number(median(desired), 1) if desired else "—"
        speeds = f"{_number(median(actual), 1)} / {target_text}"
    return [*(f"{count}/{size}" for count in counts), f"{brakes.count(True)}/{reached}" if reached else "—", speeds]


def _checkpoint_goal_gifs(records: list[Record], assets: ReportAssets) -> str:
    links = []
    for record in records:
        for step, evaluation in record.run.evaluations.items():
            if step == CHECKPOINTS[-1] or not evaluation.episode["success"]:
                continue
            gif = local_path(record.run.root, evaluation.result.get("gif"))
            if gif is not None:
                label = f"{record.condition.label} · {record.label} · {step:,}遷移"
                links.append(f"<li>{assets.link(gif, label)}</li>")
    if not links:
        return ""
    return "<h3>学習途中で指定車線にゴールした走行</h3><ul>" + "".join(links) + "</ul>"


def _gif_gallery(records: list[Record], assets: ReportAssets, *, include_checkpoint_goals: bool = False) -> str:
    parts = []
    for condition in CONDITIONS:
        cards = []
        for record in records:
            final = record.run.final
            if record.condition != condition or final is None:
                continue
            gif = _need_asset(record.run, final, "gif")
            source = quote(Path(relpath(assets._published_path(gif), assets.html.parent)).as_posix())
            speed, _ = _entry_speeds(final)
            speed_text = f"進入速度 {_number(speed, 1)} km/h" if speed is not None else "旋回進入なし"
            caption = f"<strong>{escaped(record.label)}</strong><br>{escaped(speed_text)} · {escaped(final.outcome)}"
            alt = escaped(f"{condition.label}、{record.label}の最終評価")
            cards.append(
                f'<figure><figcaption>{caption}</figcaption><a href="{source}">'
                f'<img src="{source}" width="840" height="570" loading="lazy" alt="{alt}"></a></figure>'
            )
        heading = f'<h3 id="gif-{condition.name}">{escaped(condition.label)}</h3>'
        cards_html = '<div class="media-grid">' + "".join(cards) + '</div>' if cards else paragraph("最終評価待ち")
        parts.append(heading + cards_html)
    selectors = " · ".join(f'<a href="#gif-{c.name}">{escaped(c.label)}</a>' for c in CONDITIONS)
    checkpoint_goals = _checkpoint_goal_gifs(records, assets) if include_checkpoint_goals else ""
    title = "走行GIF" if checkpoint_goals else "最終モデルの走行GIF"
    return section("gifs", title, checkpoint_goals + paragraph(
        "各組み合わせの最終評価を掲載します。画像を選ぶと元のGIFを開けます。"
    ) + f'<nav aria-label="先読み条件でGIFを選ぶ">{selectors}</nav>' + "".join(parts))


def _final_row(record: Record, assets: ReportAssets) -> list[str]:
    run = record.run
    cells = _values(record.condition.label, record.label)
    training_csv = run.directory / "training_episodes.csv"
    episodes = read_csv(training_csv)
    training = "—"
    if episodes:
        goals = sum(row["goal_reached"] == "True" for row in episodes)
        training = assets.link(training_csv, f"{goals:,}/{len(episodes):,}")
    config = assets.link(run.directory / "effective_config.json", "設定")
    if (final := run.final) is None:
        return cells + _values("評価待ち", "—", "—", "—", "—") + [training, config]
    flags = _outcome_flags(final)
    actual, target = _entry_speeds(final)
    speed = f"{_number(actual, 1)} / {_number(target, 1)}" if actual is not None else "—"
    links = [config, assets.link(run.directory / "final.zip", "最終モデル"), *assets.evaluation_links(run, final)]
    return cells + _values(
        final.outcome, _turn_marker(flags.entry, flags.in_lane_entry), _turn_marker(flags.passage, flags.in_lane_passage),
        speed, _number(final.progress, 3),
    ) + [training, " · ".join(filter(None, links))]


def _evaluation_tables(records: list[Record]) -> str:
    summary = []
    for condition in CONDITIONS:
        evaluations = [e for record in records if record.condition == condition for e in record.run.evaluations.values()]
        expected = len(CHECKPOINTS) * len(PPO_TRIALS) * len(DIRECTIONS)
        summary.append(_values(f"Round {condition.experiment_round}", condition.label,
                               f"{len(evaluations)}/{expected}", *_metrics(evaluations)))
    return section("overview", "条件別の評価結果", table(
        ("ラウンド", "先読みと重み", "評価数", *METRIC_HEADERS), summary,
    ) + paragraph(
        "各条件は試験A・Dと右折・左折の計4モデルです。各モデルから19時点を保存し、各時点を決定論的に1走行しています。",
        note=True,
    ) + paragraph(
        "発進は走行中に一度でも1 km/hに達した場合です。車線維持は出発から進入・通過・ゴールまで指定車線を保ったことを指します。"
        "「指定車線でゴール（計）」には、途中で車線を外れた後に指定車線へ戻ってゴールした走行も含みます。"
        "「誤車線で到着」は、指定車線以外で到着して終了した走行です。"
        "停止・時間切れは1 km/h未満の状態が2秒以上続いて時間切れになった走行です。"
        "うち、最後の2秒間を道路上の指定車線外で停止した走行を車線外停止として数えます。",
        note=True,
    ) + paragraph(
        "負ペダル指令の分母は経路に投影した位置が旋回入口に達した走行数です。"
        "分子は入口の手前で時速1 km/h以上の状態から負のペダルを指令した走行数です。"
        "進入速度の中央値は旋回区間に実際に入った走行で集計します。",
        note=True,
    )) + section("trials", "試験・コース別の評価結果", table(
        ("先読みと重み", "試験・方向", "評価数", *METRIC_HEADERS),
        [
            _values(record.condition.label, record.label, f"{len(record.run.evaluations)}/{len(CHECKPOINTS)}",
                    *_metrics(list(record.run.evaluations.values())))
            for record in records
        ],
    ))


def _logs(records: list[Record], assets: ReportAssets) -> str:
    parts = []
    for record in records:
        rows = [
            _values(f"{step:,}", evaluation.outcome) + [
                assets.link(evaluation.filename, "評価JSON") + " · "
                + assets.link(_need_asset(record.run, evaluation, "step_trace"), "ステップログ")
            ]
            for step, evaluation in record.run.evaluations.items()
        ]
        content = table(("遷移数", "終了理由", "記録"), rows) if rows else paragraph("評価待ち")
        title = escaped(f"{record.condition.label} · {record.label}")
        parts.append(f"<details><summary>{title}</summary>{content}</details>")
    return section("logs", "各時点の評価ログ", "".join(parts))


def _settings(records: list[Record], assets: ReportAssets, training_device: str) -> str:
    rows = []
    for condition in CONDITIONS:
        root = next(record.run.root.parent for record in records if record.condition == condition)
        profile_path = root / "input_profile.toml" if assets.directory is not None else _profile_path(root)
        profile = assets.link(profile_path, "入力TOML")
        rows.append(_values(
            f"Round {condition.experiment_round}", condition.title, condition.prediction_weight,
            condition.observation_dim, f"±{condition.normalization_m:g} m",
        ) + [profile])
    if training_device == "cpu":
        training_settings = (
            "MetaDrive標準の到達報酬を使用します。衝突や道路逸脱を伴わない到達は車線を問わず+10、道路逸脱は−200です。"
            "初速0 km/h、学習シード0から個別に学習します。"
            "指定60万ステップに対し実学習量は各622,592遷移です。学習と評価はCPUで行います。"
        )
    else:
        training_settings = (
            "全モデルで到着報酬を無効にし、初速0 km/h、学習シード0から個別に学習しました。"
            "指定60万ステップに対し実学習量は各622,592遷移です。学習はGPU、評価はCPUで行いました。"
        )
    return section("conditions", "実験条件", table(
        ("ラウンド", "先読み", "予測報酬の重み", "入力次元", "時間先読み点の正規化幅", "設定"), rows,
    ) + paragraph(
        training_settings +
        "制限速度は60 km/h、車両最高速度は80 km/hです。Roach速度報酬と横加速度ペナルティの重みは各0.1です。"
        "横加速度ペナルティは1秒先を参照し、5点版の予測報酬は有効な時点の平均を使います。"
    ) + paragraph(
        "予測報酬の重みだけの差は、同じ先読みの重み0.6と0.02（5秒先の1点）、"
        "または0.6と0.05（1〜5秒先の5点）で比較できます。"
        "1秒版との比較には時間先読み点の正規化幅の差も含まれます。",
        note=True,
    ))


def _profile_path(root: Path) -> Path:
    profiles = [path for trial in PPO_TRIALS if (path := root / trial / "input_profile.toml").is_file()]
    if not profiles:
        return root / "input_profile.toml"
    first, *others = profiles
    profile = first.read_bytes()
    if any(path.read_bytes() != profile for path in others):
        raise ValueError(f"{root}: 試験A・Dのプロファイルが異なります")
    return first


def _publish(records: list[Record], assets: ReportAssets) -> None:
    for record in records:
        assets.publish_run(record.run)
    for condition in CONDITIONS:
        run_root = next(record.run.root.parent for record in records if record.condition == condition)
        _copy(_profile_path(run_root), assets._published_path(run_root / "input_profile.toml"))


def write_report(
    root: Path, baseline_root: Path, destination: Path, assets_dir: Path | None, *,
    partial: bool = False, training_device: str = "cuda",
) -> None:
    if assets_dir is not None and assets_dir.parent != destination.parent:
        raise ValueError("公開用フォルダーはHTMLと同じフォルダー内に置いてください")
    if (partial or training_device == "cpu") and (destination == DEFAULT_HTML or assets_dir == DEFAULT_ASSETS):
        raise ValueError("途中経過やCPU版には公開済みのGPU版と別の出力先を指定してください")
    roots = (baseline_root, root)
    records = [
        _load_record(baseline_root if condition.experiment_round == 10 else root, condition, trial, direction, training_device)
        for condition in CONDITIONS for trial in PPO_TRIALS for direction in DIRECTIONS
    ]
    _check_settings(records)
    if not partial:
        for record in records:
            _check_complete(record.run, training_device)

    assets = ReportAssets(destination, assets_dir, dict.fromkeys(roots, ""))
    if assets_dir is not None:
        _publish(records, assets)
    completed = sum(len(record.run.evaluations) == len(CHECKPOINTS) for record in records)
    evaluated = sum(len(record.run.evaluations) for record in records)
    status = paragraph(f"全{len(records)}モデルのうち{completed}モデルの評価が完了。決定論評価は{evaluated}/{len(records) * len(CHECKPOINTS)}走です。")
    nav = (
        '<a href="#gifs">全モデルの走行GIF</a> · <a href="#overview">条件別の結果</a> · '
        '<a href="#trials">試験・コース別の結果</a> · <a href="#logs">評価ログ</a> · <a href="#conditions">実験条件</a>'
    )
    final = section("final", "最終モデルの評価", table(
        ("先読みと重み", "試験・方向", "終了理由", "旋回進入", "旋回通過", "進入速度 / 目標（km/h）",
         "車線内進捗（m）", "学習中のゴール / 終了走行数", "記録"),
        [_final_row(record, assets) for record in records],
    ) + paragraph(
        "車線内進捗は出発から最初に指定車線を外れるまでの、経路に沿った最大前進距離です。"
        "学習中のゴールは、PPOが探索しながら集めた走行での集計です。",
        note=True,
    ))
    body = _gif_gallery(records, assets, include_checkpoint_goals=training_device == "cpu")
    body += _evaluation_tables(records) + final
    body += _settings(records, assets, training_device) + _logs(records, assets)
    title = "Round 10・11　時間先読みと予測報酬の比較"
    if training_device == "cpu":
        title += "（MetaDrive標準の到達報酬・CPU）"
    _write_text(destination, _page(title, nav, body, status))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Select the training collection")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--assets-dir", type=Path, help="Set the folder beside the report for published assets")
    parser.add_argument("--partial", action="store_true", help="Show in-progress evaluations")
    args = parser.parse_args()
    if args.device == "cpu":
        root, baseline = CPU_LOOKAHEAD_OUTPUT, CPU_STANDARD_OUTPUT
        html = CPU_PROGRESS_HTML if args.partial else CPU_HTML
    else:
        root, baseline, html = DEFAULT_ROOT, DEFAULT_BASELINE, DEFAULT_HTML
    destination = (args.html or html).resolve()
    assets = args.assets_dir
    if assets is None and args.device == "cuda":
        assets = destination.parent / DEFAULT_ASSETS.name
    write_report((args.root or root).resolve(), (args.baseline_root or baseline).resolve(), destination,
                 assets.resolve() if assets is not None else None, partial=args.partial, training_device=args.device)


if __name__ == "__main__":
    main()
