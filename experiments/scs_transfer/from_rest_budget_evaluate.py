"""Evaluate independent standing-start Round 8 PPO runs at two training budgets."""

from __future__ import annotations

import argparse
from dataclasses import replace
import fcntl
import json
import math
import os
from pathlib import Path
from zipfile import ZipFile

from evaluation_results import _termination_reason
from input_attribution.reporting import _write_text
from lookahead_learning.checkpoint import route_points_spec

from .from_rest_budget_train import BUDGETS, DEFAULT_OUTPUT, TRIALS
from .report import CSS, escaped, fmt, paragraph, section, table
from .report_assets import write_csv
from .round6_report import _asset, _reason_name, _require_fields, _sha256, _url
from .round6_settings import INITIAL_LEARNING_RATE, N_STEPS, NUM_ENVS, TRIALS as PPO_TRIALS, LinearRolloutLearningRate
from .round7_report import Spec, _metrics, _point_counts
from .round8_settings import MAP_SEEDS, POINTS_VARIANT, ROLLOUT_SIZE
from .sac_report import _check_trace
from .telemetry import STOP_SPEED_KMH, _turn_crossing


SPAWN_SPEED_KMH = 0
STEPS = {budget: ((budget + ROLLOUT_SIZE - 1) // ROLLOUT_SIZE) * ROLLOUT_SIZE for budget in BUDGETS}
LANES = {"X-R": 2, "X-L": 0}
MEDIA_LABELS = {"gif": "走行GIF", "trajectory_plot": "軌跡", "timeseries_plot": "操作・速度・報酬"}
ROW_FIELDS = (
    "direction", "trial", "requested_total_timesteps", "transitions", "stage", "map_seed", "target_lane_number",
    "training_seed", "evaluation_seed", "deterministic", "evaluation_episodes", "training_initial_speed_kmh",
    "evaluation_initial_speed_kmh", "actual_reset_speed_kmh", "action_space_type", "pretrained",
    "learning_rate", "gradient_updates", "turn_entry_distance_m", "started", "first_start_time_s", "peak_speed_kmh",
    "in_lane_progress_m", "maximum_route_progress_m", "first_lane_departure_time_s", "lane_departure",
    "time_in_target_lane_ratio", "stopped_until_timeout", "intersection_entered", "intersection_entry_without_departure",
    "turn_entered", "turn_entry_without_departure", "turn_pass", "turn_pass_without_departure",
    "success", "goal_without_departure", "strict_success", "termination_reason", "episode_length", "total_reward",
    "model_sha256", "profile_sha256", "initial_policy_sha256", "initialization", "model_zip",
    "effective_config", "training_summary", "checkpoint_ledger",
    "evaluation_json", "step_trace", *MEDIA_LABELS,
)


def _config(directory: Path, direction: str, budget: int, profile_sha: str) -> dict:
    from .environment import base_selection, env_description

    path = directory / "effective_config.json"
    config = _read_json(path)
    seed = MAP_SEEDS[direction]
    trial = TRIALS[direction]
    settings = PPO_TRIALS[trial]
    width = POINTS_VARIANT.hidden_width
    arch = {head: [width, width] for head in ("pi", "vf")}
    points = route_points_spec()
    size = 262 + len(points["distances_m"]) * len(points["feature_order"])
    _require_fields(config, {"trial": trial, "smoke": False, "requested_total_timesteps": budget}, path)
    _require_fields(config["condition"], {
        "id": direction, "map_name": "X", "map_seeds": [seed], "speed_kmh": SPAWN_SPEED_KMH,
        "pretrained": False, "requested_total_timesteps": budget,
    }, path)
    _require_fields(config["transfer"], {
        "actor_and_critic": "fresh initialization", "optimizer": "fresh Adam with empty moment state",
        "source": None, "source_model_sha256": None, "scs_source_timesteps": 0, "x_counter": "stage starts at 0",
    }, path)
    if config["transfer"]["source"] is not None or config["transfer"]["source_model_sha256"] is not None:
        raise ValueError(f"{path}: a fresh run must have no source weight file")

    environment = config["environment"]
    vehicle_limit = environment["host"]["vehicle_config"]["max_speed_km_h"]
    runtime = env_description("X", (seed,), SPAWN_SPEED_KMH, vehicle_max_speed_kmh=vehicle_limit)
    runtime["source"]["path"] = environment["source"]["path"]
    _require_fields({"speed_reward_reference_kmh": vehicle_limit, **environment}, runtime, path)
    _require_fields(environment, {"spawn_speed_kmh": SPAWN_SPEED_KMH, "route_points": points}, path)
    _require_fields(environment["action_space"], {"type": "Box", "shape": [2], "low": [-1.0, -1.0],
                                                 "high": [1.0, 1.0]}, path)
    _require_fields(environment["observation_space"], {"type": "Box", "shape": [size]}, path)
    _require_fields(environment["host"], {
        "agent_policy": "metadrive.policy.env_input_policy.EnvInputPolicy", "discrete_action": False,
        "manual_control": False,
    }, path)
    _require_fields(environment["host"]["agent_configs"]["default_agent"], {
        "spawn_lane_index": [">", ">>", LANES[direction]], "spawn_velocity": [0.0, 0.0],
    }, path)
    if environment["source"]["sha256"] != profile_sha or base_selection().source_sha256 != profile_sha:
        raise ValueError(f"{path}: training did not use the archived input profile")
    _require_fields(config["ppo"], {
        "rl_seed": 0, "vec_normalize": False, "n_steps": N_STEPS, "num_envs": NUM_ENVS,
        "batch_size": settings.batch_size, "n_epochs": settings.n_epochs, "net_arch": arch,
        "policy_kwargs": {"net_arch": arch}, "learning_rate": INITIAL_LEARNING_RATE,
        "learning_rate_final": settings.final_learning_rate,
        "learning_rate_schedule": "linear_by_rollout" if trial == "D" else "constant",
        "planned_rollouts": STEPS[budget] // ROLLOUT_SIZE, "checkpoint_interval_transitions": ROLLOUT_SIZE,
    }, path)
    _require_fields(config["evaluation"], {"deterministic": True, "episodes_per_condition": 1}, path)
    return config


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _initial_policy_digest(path: Path) -> str:
    initial = _read_json(path)
    _require_fields(initial, {
        "source_model_sha256": None, "rl_seed": 0, "timesteps": 0, "optimizer": "Adam",
        "optimizer_state_entries": 0, "steer_std": 1.0, "pedal_std": 1.0, "log_std_trainable": True,
        "action_low": [-1.0, -1.0], "action_high": [1.0, 1.0],
    }, path)
    digest = initial["policy_sha256"]
    if initial["source_model_sha256"] is not None or len(bytes.fromhex(digest)) != 32:
        raise ValueError(f"{path}: unexpected source weights or initial policy SHA-256")
    return digest


def _checkpoint(
    directory: Path, direction: str, step: int, summary: dict, config: dict,
) -> tuple[Path, Path, dict]:
    checkpoint = directory / "checkpoints" / f"{step:08d}.zip"
    ledger_path = checkpoint.with_suffix(".json")
    ledger = _read_json(ledger_path)
    ppo = config["ppo"]
    rollout_size = ppo["checkpoint_interval_transitions"]
    final_step = ppo["planned_rollouts"] * rollout_size
    update = ledger["update"]
    _require_fields(update, {
        "experiment_id": direction, "stage_timesteps": step, "scs_timesteps": 0, "sxs_timesteps": 0,
        "rollout_updates": step // rollout_size,
        "gradient_updates": step // ppo["batch_size"] * ppo["n_epochs"],
    }, ledger_path)
    expected_lr = INITIAL_LEARNING_RATE
    if ppo["learning_rate_schedule"] == "linear_by_rollout":
        schedule = LinearRolloutLearningRate(ppo["learning_rate_final"], ppo["planned_rollouts"])
        expected_lr = schedule(1.0 - step / final_step)
    if not math.isclose(update["learning_rate"], expected_lr, rel_tol=1e-12):
        raise ValueError(f"{ledger_path}: learning rate differs from the planned run schedule")
    expected_usage = {(rank, MAP_SEEDS[direction], step // NUM_ENVS) for rank in range(NUM_ENVS)}
    actual_usage = {(row["worker"], row["env_seed"], row["steps"]) for row in ledger["seed_usage"]}
    if len(ledger["seed_usage"]) != NUM_ENVS or actual_usage != expected_usage:
        raise ValueError(f"{ledger_path}: unexpected training road or transition counts")
    if step == final_step:
        if _sha256(checkpoint) != ledger["model_sha256"] or ledger["model_sha256"] != summary["model_sha256"]:
            raise ValueError(f"{directory}: final checkpoint hash differs from the training summary")
        checkpoint = directory / "final.zip"
    if _sha256(checkpoint) != ledger["model_sha256"]:
        raise ValueError(f"{checkpoint}: model ZIP does not match the checkpoint ledger")
    with ZipFile(checkpoint) as model:
        data = json.loads(model.read("data"))
    _require_fields(data, {
        "num_timesteps": step, "n_envs": NUM_ENVS, "n_steps": ppo["n_steps"], "n_epochs": ppo["n_epochs"],
        "batch_size": ppo["batch_size"], "policy_kwargs": ppo["policy_kwargs"],
        "lookahead_config": config["environment"]["lookahead"], "route_points_spec": config["environment"]["route_points"],
    }, checkpoint)
    return checkpoint, ledger_path, ledger


def _evaluation_row(root, case, result, config, budget, previous):
    from .evaluate import EVALUATION_SEED, _read_step_trace

    path = root / "evaluation" / case.id / "result.json"
    trace = _read_step_trace(root, result)
    _require_fields(result, {
        **case.metadata(root), "status": "success", "deterministic": True, "evaluation_seed": EVALUATION_SEED,
        "evaluation_episodes": 1, "action_space_type": "Box", "model_sha256": case.expected_sha256,
        "control_dt_s": config["environment"]["control_dt"], "physics_dt_s": config["environment"]["physical_dt"],
    }, path)
    reset = result["initial_observation"]
    spec = Spec(POINTS_VARIANT.name, TRIALS[case.experiment], POINTS_VARIANT.hidden_width, points=True)
    if (len(reset) != spec.input_size or not all(math.isfinite(value) and 0 <= value <= 1 for value in reset)
            or (previous is not None and previous != reset)):
        raise ValueError(f"{path}: inconsistent observation at reset")
    _point_counts(spec, trace, reset, path)
    if (not _check_trace(result, trace) or trace[0]["vehicle_lane_index"][-1] != case.target_lane_number
            or not trace[0]["in_target_lane"] or any(row["map_seed"] != case.map_seed for row in trace)):
        raise ValueError(f"{path}: unexpected standard control or road/starting lane")
    metrics = _metrics(result, trace, path)
    if trace[0]["speed_kmh"] != SPAWN_SPEED_KMH or metrics["initial_speed_kmh"] != SPAWN_SPEED_KMH:
        raise ValueError(f"{path}: expected measured reset speed of 0 km/h")
    final = trace[-1]
    reason = _termination_reason(terminated=final["terminated"], truncated=final["truncated"], flags=final)
    _require_fields(metrics, {"termination_reason": reason}, path)
    departure = next((i for i, row in enumerate(trace) if not row["in_target_lane"]), len(trace))
    lane_trace = trace[:departure]
    lane_entry, lane_exit = _turn_crossing(lane_trace)
    initial = trace[0]
    first_start = next((r["time_s"] for r in trace[1:] if r["speed_kmh"] >= STOP_SPEED_KMH), None)
    report = root / "report"
    return {
        "direction": case.experiment, "trial": TRIALS[case.experiment], "requested_total_timesteps": budget,
        "transitions": case.x_timesteps, "stage": "final" if case.x_timesteps == STEPS[budget] else "intermediate",
        "training_seed": config["ppo"]["rl_seed"], "actual_reset_speed_kmh": initial["speed_kmh"],
        "started": first_start is not None, "first_start_time_s": first_start,
        "turn_entry_distance_m": initial["turn_start_s_m"] - initial["route_s_m"],
        "intersection_entered": any(row["intersection_footprint"] for row in trace),
        "intersection_entry_without_departure": any(row["intersection_footprint"] for row in lane_trace),
        "turn_entry_without_departure": lane_entry is not None, "turn_pass_without_departure": lane_exit is not None,
        "goal_without_departure": metrics["success"] and departure == len(trace), "evaluation_json": _url(path, report),
        "model_zip": _url(case.checkpoint, report), "step_trace": _url(root / result["step_trace"], report),
        **{key: result[key] for key in ("map_seed", "target_lane_number", "evaluation_seed", "deterministic",
                                       "evaluation_episodes", "action_space_type", "training_initial_speed_kmh",
                                       "evaluation_initial_speed_kmh", "pretrained", "model_sha256", "profile_sha256")},
        **{key: metrics[key] for key in ("in_lane_progress_m", "maximum_route_progress_m", "peak_speed_kmh",
                                        "first_lane_departure_time_s", "lane_departure", "time_in_target_lane_ratio",
                                        "stopped_until_timeout", "turn_entered", "turn_pass", "success", "strict_success",
                                        "termination_reason", "episode_length", "total_reward")},
        **{key: _url(root / result[key], report) if result[key] else None for key in MEDIA_LABELS},
    }


def _write_report(report: Path, rows: list[dict]) -> None:
    csv = report / "comparison.csv"
    write_csv(csv, rows, ROW_FIELDS)
    finals = {(row["direction"], row["requested_total_timesteps"]): row for row in rows if row["stage"] == "final"}
    intermediate = [row for row in rows if row["stage"] == "intermediate"]

    def row_cells(row):
        milestones = tuple(
            "車線維持" if row[within] else "達成" if row[overall] else "未達"
            for overall, within in (("intersection_entered", "intersection_entry_without_departure"),
                                    ("turn_entered", "turn_entry_without_departure"),
                                    ("turn_pass", "turn_pass_without_departure"), ("success", "goal_without_departure"))
        )
        reason = _reason_name(row["termination_reason"])
        if row["stopped_until_timeout"] and row["termination_reason"] == "max_step_truncation":
            reason = "停止したまま時間切れ"
        values = (row["direction"], row["requested_total_timesteps"], row["transitions"],
                  row["actual_reset_speed_kmh"], row["in_lane_progress_m"], row["maximum_route_progress_m"],
                  *milestones, reason)
        links = {**MEDIA_LABELS, "evaluation_json": "評価JSON", "checkpoint_ledger": "学習記録"}
        media = " · ".join(f'<a href="{row[key]}">{label}</a>' for key, label in links.items() if row[key])
        return [*(escaped(fmt(value)) for value in values), media]

    fields = ("コース", "指定遷移数", "実遷移数", "実測初速 (km/h)", "逸脱前進捗 (m)", "最大進捗 (m)",
              "交差点進入", "旋回進入", "旋回通過", "ゴール", "終了理由", "走行・記録")
    ordered_finals = [finals[direction, budget] for direction in MAP_SEEDS for budget in BUDGETS
                      if (direction, budget) in finals]
    title = "初速0 km/hから学習したXコースPPOの学習量比較"
    setups = table(("コース", "試験", "道路seed", "開始車線", "バッチサイズ", "エポック", "学習率"), (
        ("X-R 右折", "D", "0", "2（右端）", "256", "5", "0.0003 → 0.00003"),
        ("X-L 左折", "A", "5", "0（左端）", "64", "10", "0.0003で固定"),
    ))
    schedule_note = "右折Dの学習率は各予算の全更新回数に合わせて減衰する。"
    right_short = finals.get(("X-R", BUDGETS[0]))
    right_intermediate = next((row for row in intermediate if row["direction"] == "X-R"), None)
    if right_short and right_intermediate:
        short_lr = right_short["learning_rate"]
        intermediate_lr = right_intermediate["learning_rate"]
        schedule_note += (f"同じ622,592遷移での学習率は、60万指定の最終更新で{short_lr:g}、"
                          f"120万指定の途中更新で{intermediate_lr:g}だった。")
    _write_text(report / "index.html", f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{CSS}</style></head><body><main><header><h1>{title}</h1></header>
<p class="summary">最終評価 {len(finals)}/4 件 · 途中評価 {len(intermediate)}/2 件</p>
<p>{_asset(report, csv, "全評価のCSV")} · {_asset(report, report.parent / "input_profile.toml", "入力プロファイル")}</p>
{section("finals", "60万・120万指定の最終モデル", table(fields, map(row_cells, ordered_finals)))}
{section("intermediate", "120万指定の学習途中（622,592遷移）", table(fields, map(row_cells, intermediate)))}
{paragraph("逸脱前進捗は、初期位置から最初に指定車線を外れる直前までの最大経路進捗。最大進捗は走行全体での値。車線維持は、その地点を通過するまで指定車線を一度も外れなかったことを示す。交差点進入はXブロック接続道路、旋回進入・通過は指定旋回道路の境界で判定する。")}
{section("setup", "学習・評価条件", setups)}
{paragraph("学習は重みとAdamを新規初期化し、seedは0。32環境×1,024ステップ、actor・critic各256×2層、経路5点を加えた277次元観測、標準連続操舵を使用する。操舵とペダルの初期標準偏差はともに1.0で、学習中に更新する。評価は各時点で決定論的な1走行（評価seed 0）。")}
{paragraph(schedule_note)}
</main></body></html>
""")


def _run(root: Path, *, partial: bool, media: bool) -> None:
    from .evaluate import Case, _evaluate
    from .train import ROUND8_CONDITIONS

    short, long = BUDGETS
    profile_sha = _sha256(root / "input_profile.toml")
    evaluations = {short: (STEPS[short],), long: (STEPS[short], STEPS[long])}
    report = root / "report"
    initial_policies = {}
    initial_observations = {}
    ppo_settings = {}
    rows = []
    for budget, steps in evaluations.items():
        for direction, seed in MAP_SEEDS.items():
            directory = root / str(budget) / direction
            summary_path = directory / "training_summary.json"
            if partial and not all((directory / name).is_file() for name in
                                   ("effective_config.json", "training_summary.json")):
                continue
            summary = _read_json(summary_path)
            complete = summary["status"] == "success"
            if not complete and not partial:
                raise ValueError(f"{summary_path}: training is {summary['status']}")
            _require_fields(summary, {
                "id": direction, "trial": TRIALS[direction], "map_name": "X", "map_seeds": [seed], "smoke": False,
                "requested_total_timesteps": budget, "pretrained": False, "source_model_sha256": None,
                "speed_kmh": SPAWN_SPEED_KMH,
            }, summary_path)
            if complete:
                _require_fields(summary, {
                    "actual_stage_timesteps": STEPS[budget], "x_timesteps": STEPS[budget],
                    "cumulative_timesteps": STEPS[budget], "scs_timesteps": 0, "sxs_timesteps": 0,
                    "checkpoints": list(range(ROLLOUT_SIZE, STEPS[budget] + 1, ROLLOUT_SIZE)),
                }, summary_path)
            config = _config(directory, direction, budget, profile_sha)
            fixed_ppo = {key: value for key, value in config["ppo"].items() if key != "planned_rollouts"}
            if ppo_settings.setdefault(direction, fixed_ppo) != fixed_ppo:
                raise ValueError(f"{directory}: PPO settings differ across budgets")
            initial_path = directory / "initialization.json"
            policy_sha = _initial_policy_digest(initial_path)
            if initial_policies.setdefault(direction, policy_sha) != policy_sha:
                raise ValueError(f"{initial_path}: the two budgets started from different random weights")
            condition = replace(ROUND8_CONDITIONS[direction], speed_kmh=SPAWN_SPEED_KMH, requested_total_timesteps=budget)
            for step in steps:
                final = step == STEPS[budget]
                if not complete and (final or not (directory / "checkpoints" / f"{step:08d}.json").is_file()):
                    continue
                checkpoint, ledger_path, ledger = _checkpoint(directory, direction, step, summary, config)
                case = Case(direction, "X", seed, SPAWN_SPEED_KMH, "comparison_x" if final else "diagnostics",
                            checkpoint, 0, 0, suffix=f"-rest-b{budget}-{step:08d}",
                            expected_sha256=ledger["model_sha256"], condition=condition,
                            target_lane_number=LANES[direction], profile_sha256=profile_sha, x_timesteps=step)
                result = _evaluate(case, root, record_media=media)
                row = _evaluation_row(root, case, result, config, budget, initial_observations.get(direction))
                initial_observations[direction] = result["initial_observation"]
                row.update(learning_rate=ledger["update"]["learning_rate"],
                           gradient_updates=ledger["update"]["gradient_updates"],
                           initial_policy_sha256=policy_sha, initialization=_url(initial_path, report),
                           effective_config=_url(directory / "effective_config.json", report),
                           training_summary=_url(summary_path, report), checkpoint_ledger=_url(ledger_path, report))
                rows.append(row)
                print(f"{case.id}: {row['termination_reason']}, reset={row['actual_reset_speed_kmh']:g} km/h, "
                      f"in-lane={row['in_lane_progress_m']:.3f} m", flush=True)
    _write_report(report, rows)


def main() -> None:
    from torch import set_num_threads

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--partial", action="store_true", help="Evaluate any available comparison checkpoints")
    parser.add_argument("--media", action="store_true", help="Render GIF, trajectory and telemetry for each rollout")
    args = parser.parse_args()
    root = args.output_root.resolve()
    profile = root / "input_profile.toml"
    if not profile.is_file():
        if args.partial:
            print(f"Awaiting the saved run profile: {profile}", flush=True)
            return
        parser.error(f"saved run profile is missing: {profile}")
    if args.partial and not any((root / str(budget)).is_dir() for budget in BUDGETS):
        print(f"Awaiting the training directories in {root}", flush=True)
        return
    os.environ.update(SCS_TRANSFER_PROFILE=str(profile), MPLBACKEND="Agg", MPLCONFIGDIR=str(root / ".mplconfig"),
                      SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1")
    directory = root / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    set_num_threads(1)
    with (directory / ".evaluation.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _run(root, partial=args.partial, media=args.media)


if __name__ == "__main__":
    main()
