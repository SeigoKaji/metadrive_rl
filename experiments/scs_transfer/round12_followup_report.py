"""Build the Round 12 follow-up report from saved PPO runs and evaluations."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
from html.parser import HTMLParser
from itertools import product
from pathlib import Path
from statistics import median
from urllib.parse import quote, unquote

from PIL import Image

from input_attribution.reporting import _write_text
from .compare_weights import _different_fields, _trace
from .evaluate import EVALUATION_SEED
from .report_assets import read_json, write_csv
from .round6_report import _require_fields
from .round8_settings import MAP_SEEDS
from .round11_followup1_metrics import distance_to_entry, measure_rollout
from .round12_comparison import _first_outer_departure
from .round12_evaluate import _sha256
from .round12_export import _gif_digest
from .round12_followup_evaluate import evaluation_checkpoints
from .round12_followup_train import ARMS, OUTPUT, SMOKE_OUTPUT, case_root, validate_run
from .round12_report import _episode_metrics
from .run_round9 import TARGET_LANES
from .run_round12_followup20 import _jobs


LABELS = {"photo15": "写真条件・15点", "base5": "対照・5点", "heading5": "向き減点・5点",
          "asymmetric5": "向き＋超過減点・5点"}
DIRECTIONS = {"X-R": "右折", "X-L": "左折"}
PERIODS = {"final": "最終", "intermediate": "途中"}
PAIRS = (("base5", "heading5", "向き減点の追加"), ("heading5", "asymmetric5", "速度超過減点の追加"))
PHOTO = {"X-R": (126, 27), "X-L": (106, 0)}
PASS = "turn_passed_in_target_lane"
OUTER = "outer_departure_by_exit"
SPEED = "approach_10m_speed_kmh"
OVERSPEED = "approach_10m_overspeed_kmh"
BRAKE = "first_brake_before_entry_distance_m"
DECEL = "approach_deceleration_distance_m"
EVENTS = (PASS, "turn_entered", "turn_passed", "goal", OUTER, "first_departure_outer", "timeout",
          "stopped_until_timeout", "reached_10m", "approach_10m_overspeed")
VALUES = (SPEED, OVERSPEED, BRAKE, DECEL, "entry_speed_kmh", "entry_signed_error_kmh")
RUN_KEY = ("arm", "rl_seed", "direction")
EPISODE_KEY = (*RUN_KEY, "x_timesteps")
CSV = {"runs": "学習設定・初期重み", "episodes": "走行別データ", "summary": "方向・シード別集計",
       "paired": "同じシード・方向・時点の比較"}


CSS = """
:root { color-scheme:light; --ink:#173137; --muted:#4a6267; --line:#d3e0de; --accent:#086655; --shelf:#f0f6f4; }
* { box-sizing:border-box; }
body { margin:0; color:var(--ink); background:#f7faf8; font:16px/1.7 system-ui,"Hiragino Sans",Meiryo,sans-serif; }
a { color:#075947; text-underline-offset:.18em; }
a:focus-visible { outline:2px solid #215f96; outline-offset:3px; }
header { background:#eaf4ee; border-bottom:1px solid var(--line); }
.wrap, main { width:min(100% - 2.5rem, 1180px); margin-inline:auto; }
header .wrap { padding-block:1.8rem 1.3rem; }
main { padding-block:1.3rem 3.3rem; }
h1,h2,h3,p { margin-block:0 .65em; }
h1 { font-size:clamp(1.55rem,4vw,2.35rem); line-height:1.35; margin-bottom:.45em; }
h2 { font-size:1.35rem; line-height:1.4; }
h3 { font-size:1.05rem; }
nav { display:flex; flex-wrap:wrap; gap:.4rem 1.2rem; }
section { padding:1.15rem; margin-bottom:1rem; border:1px solid var(--line); border-radius:.65rem; background:white; }
.lead { max-width:56em; }
.notice { color:#7b430e; font-weight:650; }
.scroll { overflow-x:auto; margin-block:.5rem 1.05rem; border:1px solid var(--line); border-radius:.45rem; }
table { width:100%; border-collapse:collapse; font-size:.91rem; font-variant-numeric:tabular-nums; }
th,td { text-align:left; white-space:nowrap; padding:.45rem .6rem; border-bottom:1px solid var(--line); }
th { background:var(--shelf); font-weight:650; }
tbody tr:nth-child(even) { background:#f8fbfa; }
tbody tr:last-child td { border:0; }
details { margin-block:.7rem; }
summary { color:var(--accent); cursor:pointer; font-weight:650; }
small { color:var(--muted); }
.cards { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.8rem; }
.photo .cards { grid-template-columns:repeat(2,minmax(0,1fr)); }
figure { margin:0; border:1px solid var(--line); overflow:hidden; border-radius:.5rem; background:var(--shelf); }
figure img { display:block; width:100%; height:auto; background:#e3eeec; }
figcaption { padding:.55rem .75rem; }
figcaption span { display:block; }
@media (max-width:830px) { .cards { grid-template-columns:repeat(2,minmax(0,1fr)); } }
@media (max-width:570px) {
  .wrap,main { width:calc(100% - 1.25rem); }
  section { padding:.8rem; }
  .cards,.photo .cards { grid-template-columns:minmax(0,1fr); }
}
"""


def _local(root: Path, path: Path) -> str:
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"Expected a saved file under {root}: {path}")
    return resolved.relative_to(root).as_posix()


def _run_data(root: Path, directory: Path, key: tuple, steps: tuple, smoke: bool) -> tuple[dict, dict]:
    arm, seed, direction = key
    setting = ARMS[arm]
    run = directory / "roach" / direction
    init_path, config_path, summary_path = (run / name for name in (
        "initialization.json", "effective_config.json", "training_summary.json",
    ))
    summary = read_json(summary_path)
    complete = summary.get("status") == "success"
    if complete:
        _require_fields(summary, {"status": "success", "actual_stage_timesteps": steps[-1],
                                  "checkpoints": list(setting.checkpoints(smoke)), "source_model_sha256": None,
                                  "trial": setting.trial, "smoke": smoke}, summary_path)
    row = {
        **dict(zip(RUN_KEY, key, strict=True)), "training_complete": complete,
        "training_status": summary.get("status", "pending"),
        "latest_training_timesteps": summary.get("actual_stage_timesteps", 0),
        "expected_evaluations": len(steps), "expected_final_timesteps": steps[-1],
        "map_seed": MAP_SEEDS[direction], "training_device": setting.device,
    }
    if not init_path.is_file() or not config_path.is_file():
        if complete:
            raise FileNotFoundError(init_path if not init_path.is_file() else config_path)
        return row, {}
    config, init = validate_run(root, arm, seed, direction, smoke), read_json(init_path)
    profile = directory / "input_profile.toml"
    profile_hash = _sha256(profile)
    digest = init["policy_sha256"]
    if len(bytes.fromhex(digest)) != 32:
        raise ValueError(f"{init_path}: invalid initial policy digest")
    rng_digests = init["rng_sha256"]
    if set(rng_digests) != {"python", "numpy", "torch"} or any(
        len(bytes.fromhex(value)) != 32 for value in rng_digests.values()
    ):
        raise ValueError(f"{init_path}: invalid initial RNG digests")
    env, ppo = config["environment"], config["ppo"]
    _require_fields(env["host"], {"speed_reward": 0.1, "out_of_road_penalty": 200.0}, config_path)
    _require_fields(env["lookahead"], {"prediction_reward_enabled": True}, config_path)
    if env.get("target_speed_observation", False):
        raise ValueError(f"{config_path}: target speed must not be included in the observation")
    row.update(
        initialization=_local(root, init_path), initial_policy_sha256=digest, profile=_local(root, profile),
        profile_sha256=profile_hash, effective_config=_local(root, config_path), effective_config_sha256=_sha256(config_path),
        training_summary=_local(root, summary_path) if summary else None,
        num_envs=ppo["num_envs"], n_steps=ppo["n_steps"], batch_size=ppo["batch_size"], n_epochs=ppo["n_epochs"],
        route_points=len(setting.route_point_distances_m), observation_dim=setting.observation_dim,
        prediction_horizons_s="/".join(map(str, setting.prediction_horizons_s)), prediction_weight=setting.prediction_weight,
        heading_weight=setting.heading_weight, speed_reward_mode=setting.speed_reward_mode,
        speed_reward_lambda_over=setting.speed_reward_lambda_over, model_sha256=summary.get("model_sha256"),
        **{f"initial_rng_{name}_sha256": value for name, value in rng_digests.items()},
        **{f"version_{name}": version for name, version in config.get("versions", {}).items()},
    )
    if setting.device == "cuda" and complete:
        devices_path = run / "training_devices.json"
        devices = read_json(devices_path)
        actual = devices.get("policy_parameters", "")
        if (not actual.startswith("cuda:") or devices.get("sampled_rollout_batches") not in ("cuda", actual)
                or devices.get("adam_moments") != [actual]):
            raise ValueError(f"{devices_path}: CUDA policy, sampled batches or Adam moments were not verified")
        row.update(training_devices_receipt=_local(root, devices_path), training_policy_device=actual)
    return row, config


def _gif_evidence(root: Path, directory: Path, result: dict, trace_count: int) -> dict:
    gif = directory / "episode_0001.gif"
    if result["gif_source"] != "metadrive_render":
        raise ValueError(f"{gif}: unexpected render source")
    representative, = result["representatives"]
    verification = representative["gif_verification"]
    _require_fields(verification, {"correspondence": "verified", "source_frame_count": trace_count}, gif)
    href = _local(root, gif)
    digest = _gif_digest(gif)
    if result.get("gif_sha256", digest) != digest:
        raise ValueError(f"{gif}: recorded GIF digest does not match the file")
    with Image.open(gif) as image:
        if image.format != "GIF" or image.n_frames != verification["gif_frame_count"]:
            raise ValueError(f"{gif}: decoded frame count differs from the renderer verification")
        image.seek(image.n_frames - 1)
        image.load()
        width, height = image.size
    return {"gif_href": href, "gif_sha256": digest, "gif_frames": verification["gif_frame_count"],
            "gif_bytes": gif.stat().st_size, "gif_width": width, "gif_height": height,
            "gif_source": result["gif_source"]}


def _episode(root: Path, directory: Path, path: Path, run: dict, step: int, *, final: bool) -> dict:
    arm, seed, direction = (run[field] for field in RUN_KEY)
    setting = ARMS[arm]
    training = directory / "roach" / direction
    ledger_path = training / "checkpoints" / f"{step:08d}.json"
    ledger = read_json(ledger_path)
    _require_fields(ledger["update"], {"stage_timesteps": step}, ledger_path)
    checkpoint = training / ("final.zip" if final else f"checkpoints/{step:08d}.zip")
    model_hash = _sha256(checkpoint)
    if ledger["model_sha256"] != model_hash or (final and run["model_sha256"] != model_hash):
        raise ValueError(f"{checkpoint}: checkpoint digest differs from training records")
    result = read_json(path)
    _require_fields(result, {
        "status": "success", "evaluation_episodes": 1, "evaluation_seed": EVALUATION_SEED,
        "deterministic": True, "pretrained": False, "x_timesteps": step, "map": "X", "map_seed": run["map_seed"],
        "case_id": path.parent.name, "target_lane_number": TARGET_LANES[direction],
        "training_device": setting.device, "evaluation_device": "cpu", "controller": "ordinary_ppo",
        "model_sha256": model_hash, "profile_sha256": run["profile_sha256"], "arm": arm, "rl_seed": seed,
        "trial": setting.trial, "comparison_condition": setting.condition, "experiment_round": 12,
        "route_point_distances_m": list(setting.route_point_distances_m), "action_space_type": "Box",
        "heading_reward": {"enabled": bool(setting.heading_weight), "weight": setting.heading_weight},
        "speed_reward_mode": setting.speed_reward_mode, "speed_reward_lambda_over": setting.speed_reward_lambda_over,
        "prediction_horizons_s": list(setting.prediction_horizons_s), "prediction_reward_weight": setting.prediction_weight,
        "arrival_reward_mode": "metadrive", "vec_observation_normalization": False, "vec_reward_normalization": False,
        "evaluation_initial_speed_kmh": 0, "checkpoint": checkpoint.relative_to(directory).as_posix(),
        "step_trace": path.with_name("steps.jsonl.gz").relative_to(directory).as_posix(),
        "gif": path.with_name("episode_0001.gif").relative_to(directory).as_posix() if final else None,
    }, path)
    if len(result["initial_observation"]) != setting.observation_dim:
        raise ValueError(f"{path}: observation size differs from training")
    trace = directory / result["step_trace"]
    trace_href = _local(root, trace)
    rows = _trace(directory, result)
    if rows is None or not rows[0]["in_target_lane"] or rows[0]["speed_kmh"] != 0.0:
        raise ValueError(f"{trace}: expected a stationary reset in the target lane")
    metrics = _episode_metrics(rows, result, directory / "input_profile.toml", direction)
    detail = measure_rollout(rows, branch_step=0, termination_reason=metrics["termination_reason"])
    outer = _first_outer_departure(rows, direction, metrics["exit_step"])
    brake = detail["first_brake_command_post_branch"]
    if brake and (rows[brake["step"]]["turn_phase"] != "before"
                  or (metrics["entry_step"] is not None and brake["step"] >= metrics["entry_step"])):
        brake = None
    return {
        **{field: run[field] for field in RUN_KEY}, "x_timesteps": step, "period": "final" if final else "intermediate",
        "case_id": result["case_id"], "map_seed": result["map_seed"], "source_origin": "local",
        "training_device": result["training_device"], "evaluation_device": result["evaluation_device"],
        "control_dt_s": result["control_dt_s"],
        "ordinary_result": _local(root, path), "ordinary_result_sha256": _sha256(path),
        "step_trace": trace_href, "step_trace_sha256": _sha256(trace), "model_sha256": model_hash,
        **metrics, OUTER: outer is not None,
        "first_outer_by_exit_distance_m": None if outer is None else distance_to_entry(outer),
        "first_outer_by_exit_step": None if outer is None else outer["step"],
        "lane_mismatch_steps": sum(not row["in_target_lane"] for row in rows[1:]),
        BRAKE: None if brake is None else brake["distance_to_entry_m"],
        **(_gif_evidence(root, path.parent, result, len(rows)) if final else {}),
    }


def _collect(root: Path, *, smoke: bool) -> tuple[list[dict], list[dict], dict]:
    episodes, runs, configs = [], [], {}
    for key in _jobs(smoke):
        arm, seed, direction = key
        directory = case_root(root, arm, seed, direction)
        steps = evaluation_checkpoints(arm, smoke)
        run, config = _run_data(root, directory, key, steps, smoke)
        count = 0
        for step in steps:
            final = step == steps[-1]
            suffix = "" if final else f"-{step:08d}"
            case = f"{direction}-X-{MAP_SEEDS[direction]}-roach{suffix}"
            path = directory / "evaluation" / case / "result.json"
            if run["training_complete"] and path.is_file():
                episodes.append(_episode(root, directory, path, run, step, final=final))
                count += 1
        run["evaluations"] = count
        runs.append(run)
        if config:
            configs[key] = config
    return episodes, runs, configs


def _intermediate_gifs(root: Path, episodes: list[dict]) -> list[dict]:
    from .round12_branch_frames import course_geometry, render_trace

    examples, geometries = [], {}
    for arm, direction in product(ARMS, MAP_SEEDS):
        eligible = [row for row in episodes if row["arm"] == arm and row["direction"] == direction
                    and row["period"] == "intermediate" and (row[PASS] or row["goal"])]
        if not eligible:
            continue
        row = min(eligible, key=lambda sample: (not sample[PASS], sample["x_timesteps"], sample["rl_seed"]))
        directory = case_root(root, arm, row["rl_seed"], direction)
        if direction not in geometries:
            geometries[direction] = course_geometry(
                directory / "input_profile.toml", directory / f"roach/{direction}/final.zip",
                direction, row["map_seed"], TARGET_LANES[direction],
            )
        result = read_json(root / row["ordinary_result"])
        trace = _trace(directory, result)
        if trace is None:
            raise FileNotFoundError(root / row["step_trace"])
        basename = f"{arm}-{direction}-seed{row['rl_seed']}-{row['x_timesteps']:08d}"
        destination = root / "data" / "intermediate_gifs" / f"{basename}-{row['step_trace_sha256'][:12]}.gif"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.is_file():
            pending = destination.with_suffix(".tmp.gif")
            try:
                render_trace(pending, trace, geometries[direction], dt=row["control_dt_s"], label=basename)
                pending.replace(destination)
            finally:
                pending.unlink(missing_ok=True)
        digest = _gif_digest(destination)
        with Image.open(destination) as image:
            width, height = image.size
            frames = image.n_frames
            image.seek(frames - 1)
            image.load()
        examples.append({**row, "gif_href": _local(root, destination), "gif_sha256": digest, "gif_frames": frames,
                         "gif_bytes": destination.stat().st_size, "gif_width": width, "gif_height": height,
                         "gif_source": "measured_trace"})
    return examples


def _cpu_groups(runs: list[dict]) -> list[tuple[int, str]]:
    return [(row["rl_seed"], row["direction"]) for row in runs if row["arm"] == "base5"]


def _fixed5_initialization(runs: list[dict], configs: dict) -> int:
    initialized = {
        tuple(row[key] for key in RUN_KEY): (row["initial_policy_sha256"],
            *(row[f"initial_rng_{name}_sha256"] for name in ("python", "numpy", "torch")))
        for row in runs if "initial_policy_sha256" in row
    }
    complete = 0
    for seed, direction in _cpu_groups(runs):
        keys = [(arm, seed, direction) for arm in ("base5", "heading5", "asymmetric5") if (arm, seed, direction) in configs]
        if len({initialized[key] for key in keys}) > 1:
            raise ValueError(f"{direction}, RL seed {seed}: initial policy or RNG differs between the CPU arms")
        normalized = []
        for key in keys:
            config = configs[key].copy()
            config.pop("profile")
            env = config["environment"].copy()
            env["source"] = {key: value for key, value in env["source"].items() if key != "path"}
            for field in ("heading_reward", "speed_reward_mode", "speed_reward_lambda_over"):
                env.pop(field, None)
            normalized.append({**config, "environment": env})
        for config in normalized[1:]:
            differences = _different_fields(normalized[0], config)
            if differences:
                raise ValueError(f"{direction}, RL seed {seed}: unexpected CPU settings differ: {differences}")
        complete += len(keys) == 3
    return complete


def _summaries(episodes: list[dict], runs: list[dict]) -> list[dict]:
    output = []
    for arm, period in product(ARMS, PERIODS):
        rows = [row for row in episodes if row["arm"] == arm and row["period"] == period]
        planned = [row for row in runs if row["arm"] == arm]
        seeds = dict.fromkeys(row["rl_seed"] for row in planned)
        directions = dict.fromkeys(row["direction"] for row in planned)
        for seed, direction in product((None, *seeds), (None, *directions)):
            cohort = [row for row in rows if (seed is None or row["rl_seed"] == seed)
                      and (direction is None or row["direction"] == direction)]
            stats = {field: sum(bool(row[field]) for row in cohort) for field in EVENTS}
            for field in VALUES:
                values = [row[field] for row in cohort if row[field] is not None]
                stats.update({f"{field}_n": len(values), f"{field}_median": median(values) if values else None})
            output.append({"arm": arm, "rl_seed": seed, "direction": direction, "period": period,
                           "episodes": len(cohort), **stats})
    return output


def _paired(episodes: list[dict]) -> list[dict]:
    indexed = {tuple(row[field] for field in EPISODE_KEY): row for row in episodes}
    output = []
    for left, right, label in PAIRS:
        for (arm, seed, direction, step), before in indexed.items():
            if arm != left or (right, seed, direction, step) not in indexed:
                continue
            after = indexed[right, seed, direction, step]
            paired = {f"{field}_{side}": row[field] for side, row in (("before", before), ("after", after))
                      for field in (*EVENTS, *VALUES)}
            deltas = {f"{field}_delta": after[field] - before[field]
                      if all(row[field] is not None for row in (before, after)) else None for field in VALUES}
            output.append({"before_arm": left, "after_arm": right, "comparison": label, "rl_seed": seed,
                           "direction": direction, "x_timesteps": step, "period": before["period"], **paired, **deltas})
    return output


def _table(headers, rows) -> str:
    head = "".join(f"<th scope='col'>{escape(str(cell))}</th>" for cell in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<div class='scroll' tabindex='0'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _document(title: str, lead: str, nav: dict[str, str], content: list[str]) -> str:
    links = "".join(f"<a href='{escape(path)}'>{escape(label)}</a>" for path, label in nav.items())
    return "\n".join((
        '<!doctype html><html lang="ja"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{escape(title)}</title><style>{CSS}</style></head><body>",
        f"<header><div class='wrap'><h1>{escape(title)}</h1><p class='lead'>{escape(lead)}</p>",
        f"<nav aria-label='ページ内と関連資料へのリンク'>{links}</nav></div></header>",
        "<main>", *content, "</main></body></html>\n",
    ))


def _count(n: int, total: int) -> str:
    return f"{n}/{total}" if total else "—"


def _value(value: float | None, n: int | None = None, *, signed: bool = False) -> str:
    if value is None:
        return "—"
    number = f"{value:+.2f}" if signed else f"{value:.2f}"
    return number if n is None else f"{number} ({n})"


def _status(value: bool) -> str:
    return "達成" if value else "未達"


def _budget(arm: str, smoke: bool) -> str:
    settings = ARMS[arm]
    return f"{settings.checkpoints(smoke)[-1]:,}"


def _screen_comparison(episodes: list[dict], runs: list[dict], *, smoke: bool) -> str:
    final = {row["direction"]: row for row in episodes if row["arm"] == "photo15" and row["period"] == "final"}
    directions = {row["direction"] for row in runs if row["arm"] == "photo15"}
    rows = []
    for direction, (steps, mismatch) in PHOTO.items():
        if direction not in directions:
            continue
        rows.append((DIRECTIONS[direction], "別PCの写真", "写真の成功表示あり", "—", steps, f"{mismatch}（写真の表示値）"))
        if row := final.get(direction):
            rows.append((DIRECTIONS[direction], "今回のスモーク" if smoke else "今回のローカル評価", _status(row["goal"]),
                         _status(row[PASS]), row["steps"], row["lane_mismatch_steps"]))
    coverage = ("スモーク実行では右折を学習シード0で1本評価する。" if smoke
                else "左右とも学習シードは0の1本である。")
    return "".join((
        "<section id='photo'><h2>別PCの写真と15点条件の比較</h2>",
        "<p>写真には左右とも成功表示がある。今回の不一致は、走行の全操作区間で指定車線の外にいたステップ数だ。"
        "写真の不一致の定義、学習ログ、方策の重みは未確認である。今回の車線維持通過も併記する。</p>",
        _table(("方向", "出所", "成功表示・ゴール", "車線維持通過", "操作ステップ数", "不一致ステップ数"), rows),
        "<p>今回の15点条件は、学習にCUDA、決定論的な評価にCPUを使う。写真の詳細な実行環境と初期重みは照合できていない。"
        f"{coverage}</p></section>",
    ))


def _outcome_table(rows: list[dict]) -> str:
    return _table(("設定", "方向", "学習シード", "走行数", "車線維持通過", "入口到達", "物理通過", "ゴール",
                   "外側逸脱", "初回逸脱が外側", "時間切れ", "停止時間切れ"), (
        (LABELS[row["arm"]], DIRECTIONS.get(row["direction"], "左右計"),
         "全シード" if row["rl_seed"] is None else row["rl_seed"], row["episodes"],
         *(row[field] for field in (PASS, "turn_entered", "turn_passed", "goal", OUTER, "first_departure_outer",
                                    "timeout", "stopped_until_timeout")))
        for row in rows if row["episodes"]
    ))


def _approach_table(rows: list[dict]) -> str:
    return _table(("設定", "方向", "学習シード", "10 m到達 / 走行", "超過 / 目標取得", "10 m実速 (km/h)",
                   "10 m超過量 (km/h)", "ブレーキ開始 (m)", "減速開始 (m)", "入口実速 (km/h)"), (
        (LABELS[row["arm"]], DIRECTIONS.get(row["direction"], "左右計"),
         "全シード" if row["rl_seed"] is None else row["rl_seed"], _count(row["reached_10m"], row["episodes"]),
         _count(row["approach_10m_overspeed"], row[f"{OVERSPEED}_n"]),
         *(_value(row[f"{field}_median"], row[f"{field}_n"]) for field in (SPEED, OVERSPEED, BRAKE, DECEL, "entry_speed_kmh")))
        for row in rows if row["episodes"]
    ))


def _pair_table(pairs: list[dict], directions: tuple[str, ...]) -> str:
    table = []
    groups = directions if len(directions) == 1 else (None, *directions)
    for (_, _, label), period, direction in product(PAIRS, PERIODS, groups):
        rows = [row for row in pairs if row["comparison"] == label and row["period"] == period
                and (direction is None or row["direction"] == direction)]
        if not rows:
            continue
        counts = [sum(row[f"{field}_{side}"] for row in rows) for field in (PASS, "goal", "timeout")
                  for side in ("before", "after")]
        gains = sum(row[f"{PASS}_after"] and not row[f"{PASS}_before"] for row in rows)
        losses = sum(row[f"{PASS}_before"] and not row[f"{PASS}_after"] for row in rows)
        deltas = [row[f"{OVERSPEED}_delta"] for row in rows if row[f"{OVERSPEED}_delta"] is not None]
        both = sum(row["reached_10m_before"] and row["reached_10m_after"] for row in rows)
        table.append((label, PERIODS[period], DIRECTIONS.get(direction, "左右計"), len(rows),
                      f"{counts[0]} → {counts[1]}", gains, losses, f"{counts[2]} → {counts[3]}",
                      f"{counts[4]} → {counts[5]}", both, _value(median(deltas) if deltas else None, len(deltas), signed=True)))
    return _table(("追加した減点", "時点", "方向", "組数", "車線維持通過", "新たに通過", "通過を失った",
                   "ゴール", "時間切れ", "両方10 m到達", "10 m超過量の差 (km/h)"), table)


def _setup(runs: list[dict], smoke: bool, checked: int) -> str:
    rows = []
    for arm, setting in ARMS.items():
        seeds = sorted({row["rl_seed"] for row in runs if row["arm"] == arm})
        rows.append((LABELS[arm], setting.device.upper(), len(setting.route_point_distances_m),
                     "/".join(f"{value:g}" for value in setting.prediction_horizons_s), f"{setting.prediction_weight:g}",
                     f"{setting.heading_weight:g}", f"{setting.speed_reward_lambda_over:g}",
                     " / ".join(map(str, seeds)),
                     f"{setting.num_envs} × {setting.rollout_size(smoke) // setting.num_envs:,}", setting.batch_size, setting.n_epochs,
                     _budget(arm, smoke)))
    coverage = ("スモーク実行では4条件とも右折1コースを学習シード0で評価する。" if smoke
                else "CPUの3条件は各方向3シードで、コースは各方向1本である。")
    return "".join((
        "<section id='setup'><h2>学習・評価の条件</h2>",
        "<p>固定点は、経路に沿って決めた距離にある参照点を指す。先読みは、指定した時間後の予測位置に減点を付ける。"
        "向き減点は、車体と経路接線の向きの差1 rad当たり0.05点である。"
        "超過係数1では、Roachの目標速度からの差1 km/h当たりの減点が、超過側で不足側の2倍になる。</p>",
        _table(("設定", "学習装置", "固定点数", "先読み (s)", "予測位置の重み", "向き減点 (点/rad)", "超過係数",
                "学習シード", "環境数 × 1環境の収集長", "バッチサイズ", "エポック数", "最終の学習ステップ数"), rows),
        "<p>CPUの3条件では試験DのPPO設定を使う。学習シードと方向をそろえ、途中では同じ学習ステップ数を組にする。"
        f"3条件の初期方策の重みと比較対象以外の実効設定は、{checked}/{len(_cpu_groups(runs))}組で照合した。"
        "初期方策と乱数状態は保存したSHA-256で照合した。</p>",
        "<p>全評価で同じCPU推論を使う。操舵とペダルはPPOが操作する。初速は0 km/hである。"
        f"方向ごとに学習と同じ交差点を使い、各方策を評価シード{EVALUATION_SEED}で決定論的に1走行ずつ評価する。"
        "学習シードとコースを選ぶマップシードは独立した設定である。マップシードは右折が0、左折が5である。</p>",
        "<p>15点条件はCPUの3条件と先読み、報酬、PPOの更新条件、学習装置が異なる。"
        f"{coverage}"
        "途中の保存時点は同じ学習に属するため、学習を繰り返した回数には含めない。</p></section>",
    ))


def _report(episodes: list[dict], runs: list[dict], summaries: list[dict], pairs: list[dict], checked: int,
            *, smoke: bool) -> str:
    final = [row for row in summaries if row["period"] == "final" and row["rl_seed"] is None and row["direction"] is None]
    directions = tuple(dict.fromkeys(row["direction"] for row in runs))
    complete = sum(row["evaluations"] == row["expected_evaluations"] for row in runs)
    status = "スモーク実行。" if smoke else ""
    if complete < len(runs):
        status += "収集中の集計。"
    displayed = "、".join(f"{LABELS[row['arm']]}が{_count(row[PASS], row['episodes'])}件" for row in final if row["episodes"])
    lead = (f"{status}最終方策の車線維持通過は、{displayed}だった。" if displayed
            else f"{status}最終評価の結果はまだない。")
    sections = [
        "<section id='main'><h2>通過・ゴール・逸脱</h2>"
        f"<p>全{len(runs)}学習のうち{complete}学習で予定した評価が完了した。"
        f"集計対象は{len(episodes)}/{sum(row['expected_evaluations'] for row in runs)}走行である。</p>"
        "<p>車線維持通過は、リセットからカーブ出口まで指定車線を維持して物理的に通過した走行を数える。"
        "ゴール欄にはMetaDriveの到達判定を使う。外側逸脱は、曲がる向きの外側で指定車線を離れた走行を数える。"
        "出口未達の走行では終了時点までを調べる。</p>"
    ]
    for period, label in PERIODS.items():
        period_rows = [row for row in summaries if row["period"] == period]
        groups = [row for row in period_rows if row["rl_seed"] is None and (len(directions) > 1 or row["direction"] is not None)]
        individuals = [row for row in period_rows if row["rl_seed"] is not None and row["direction"] is not None]
        sections.append(f"<h3>{label}の評価</h3>{_outcome_table(groups)}")
        sections.append(f"<details><summary>{label}のシード・方向別</summary>{_outcome_table(individuals)}</details>")
    sections.extend((
        "</section>", _screen_comparison(episodes, runs, smoke=smoke),
        "<section id='approach'><h2>進入前のブレーキと速度</h2>"
        "<p>10 mの速度は、カーブ入口までの経路上の距離が10 m以下になった最初の進入前ステップで測る。"
        "超過量は目標速度を上回った分である。目標速度以下なら0 km/hとする。"
        "ブレーキ開始は、進入前に最初にブレーキを操作した位置である。"
        "減速開始は、0.1 m/s²以上の減速が0.3秒以上続いた最初の位置である。"
        "位置は入口までの距離で示す。数値は中央値で、括弧は計測できた走行数である。</p>",
    ))
    for period, label in PERIODS.items():
        period_rows = [row for row in summaries if row["period"] == period]
        groups = [row for row in period_rows if row["rl_seed"] is None and (len(directions) > 1 or row["direction"] is not None)]
        individuals = [row for row in period_rows if row["rl_seed"] is not None and row["direction"] is not None]
        sections.append(f"<h3>{label}の評価</h3>{_approach_table(groups)}")
        sections.append(f"<details><summary>{label}のシード・方向別</summary>{_approach_table(individuals)}</details>")
    sections.extend((
        "</section><section id='paired'><h2>同じシード・方向・時点の組で比べた結果</h2>"
        "<p>通過、ゴール、時間切れは追加前 → 追加後の件数を示す。"
        "10 m超過量の差は、両方で目標速度を取得できた組について、追加後から追加前を引いた中央値である。"
        "括弧内にその組数を示す。入口や10 m手前に届かなかった走行も、通過と時間切れの集計に含める。</p>",
        _pair_table(pairs, directions), "</section>", _setup(runs, smoke, checked),
        "<section id='data'><h2>集計と元データ</h2><ul>",
        *(f"<li><a href='data/{name}.csv'>{label}のCSV</a></li>" for name, label in CSV.items()),
        "</ul><p>走行別データには、評価結果、ステップログ、実測GIFへの相対パスとSHA-256を記録した。</p></section>",
    ))
    return _document("Round 12 追加実験　写真条件の再現と報酬の段階比較", lead, {
        "gifs.html": "最終方策のGIF", "#main": "通過・逸脱", "#photo": "写真との比較", "#approach": "進入前の速度",
        "#paired": "組ごとの比較", "#setup": "学習・評価条件", "#data": "CSV",
    }, sections)


def _gif_card(row: dict) -> str:
    href = quote(row["gif_href"], safe="/._-")
    direction, setup = DIRECTIONS[row["direction"]], LABELS[row["arm"]]
    caption = f"車線維持通過 {_status(row[PASS])} ／ ゴール {_status(row['goal'])}"
    source = "評価時の描画" if row["gif_source"] == "metadrive_render" else "走行ログから再構成"
    return (
        f"<figure><a href='{href}'><img loading='lazy' decoding='async' src='{href}' "
        f"width='{row['gif_width']}' height='{row['gif_height']}' "
        f"alt='{direction} シード{row['rl_seed']} {setup}の評価走行'></a>"
        f"<figcaption><strong>{direction}　{setup}</strong><span>{caption}</span>"
        f"<small>{row['x_timesteps']:,}学習ステップ ／ シード{row['rl_seed']} ／ {source}</small>"
        f"<span><small>学習 {row['training_device'].upper()} ／ 評価 {row['evaluation_device'].upper()}</small></span>"
        f"<span><a href='{quote(row['ordinary_result'], safe='/._-')}'>評価JSON</a></span></figcaption></figure>"
    )


def _gallery(episodes: list[dict], examples: list[dict], runs: list[dict], *, smoke: bool) -> str:
    final = {tuple(row[field] for field in RUN_KEY): row for row in episodes if row["period"] == "final"}
    planned = [tuple(row[field] for field in RUN_KEY) for row in runs]
    photo = [key for key in planned if key[0] == "photo15"]
    photo_directions = "・".join(DIRECTIONS[key[2]] for key in photo)
    cpu_groups = sorted(_cpu_groups(runs), key=lambda pair: (tuple(MAP_SEEDS).index(pair[1]), pair[0]))
    groups = [("photo", f"写真条件の{photo_directions}", photo)]
    groups.extend((f"{direction}-{seed}", f"{DIRECTIONS[direction]}・学習シード{seed}のCPU比較",
                   [key for key in planned if key[0] != "photo15" and key[1:] == (seed, direction)])
                  for seed, direction in cpu_groups)
    sections = []
    for section_id, label, keys in groups:
        cards = [_gif_card(final[key]) for key in keys if key in final]
        status = ((f"<p>{len(keys) - len(cards)}件のGIFを収集中。</p>") if len(cards) < len(keys) else "")
        sections.append(f"<section id='{section_id}' class='{section_id}'><h2>{label}</h2>{status}"
                        f"<div class='cards'>{''.join(cards)}</div></section>")
    source = "スモーク実行の" if smoke else ""
    lead = f"{source}最終方策{len(final)}/{len(runs)}件を、評価時のMetaDrive描画で表示する。画像を選ぶとGIFを開く。"
    navigation = {
        "report.html": "集計レポート", "data/episodes.csv": "走行別データ",
        "#photo": "写真条件",
    }
    navigation.update({f"#{direction}-{seed}": f"CPUの{DIRECTIONS[direction]}" for seed, direction in cpu_groups if seed == 0})
    if examples:
        navigation["#intermediate"] = "途中の通過例"
        sections.append(
            "<section id='intermediate'><h2>途中の通過例</h2>"
            "<p>各条件・方向で最も早い車線維持通過を選んだ。"
            "車線維持通過がなく、ゴールに到達した場合は最も早いゴール到達を選んだ。"
            "GIFは保存した走行ログから作成した。</p>"
            f"<div class='cards'>{''.join(map(_gif_card, examples))}</div></section>"
        )
    return _document("Round 12 追加実験　最終方策のGIF", lead, navigation, sections)


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: set[str] = set()
        self.images: Counter[str] = Counter()
        self.anchors: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        fields = dict(attrs)
        if fields.get("id"):
            self.anchors.add(f"#{fields['id']}")
        if tag == "a" and fields.get("href"):
            self.links.add(unquote(fields["href"]))
        if tag == "img" and fields.get("src"):
            self.images[unquote(fields["src"])] += 1


def _verify_page(root: Path, html: str, expected_gifs: list[str]) -> None:
    page = _Links()
    page.feed(html)
    if page.images != Counter(expected_gifs):
        raise ValueError("The GIF gallery does not match the evaluated final runs.")
    pages = {"report.html", "gifs.html"}
    for link in page.links | page.images.keys():
        if link.startswith("#") and link not in page.anchors:
            raise ValueError(f"Unknown report section: {link}")
        if not link.startswith("#") and link not in pages:
            _local(root, root / link)
    if not page.images.keys() <= page.links:
        raise ValueError("Every large GIF must be accessible from its preview.")


def build(root: Path, *, smoke: bool = False, allow_incomplete: bool = False, intermediate_gifs: bool = False) -> tuple[int, int]:
    episodes, runs, configs = _collect(root, smoke=smoke)
    pending = [row for row in runs if row["evaluations"] != row["expected_evaluations"]]
    if pending and not allow_incomplete:
        examples = ", ".join(f"{row['arm']}/seed_{row['rl_seed']}/{row['direction']} "
                             f"({row['evaluations']}/{row['expected_evaluations']})" for row in pending[:4])
        raise ValueError(f"{len(pending)} training runs lack evaluation results: {examples}")
    checked = _fixed5_initialization(runs, configs)
    summaries, pairs = _summaries(episodes, runs), _paired(episodes)
    report = _report(episodes, runs, summaries, pairs, checked, smoke=smoke)
    examples = _intermediate_gifs(root, episodes) if intermediate_gifs else []
    gallery = _gallery(episodes, examples, runs, smoke=smoke)
    gifs = [row["gif_href"] for row in episodes if row["period"] == "final"]
    write_csv(root / "data/runs.csv", runs, RUN_KEY)
    write_csv(root / "data/episodes.csv", episodes, (*EPISODE_KEY, "period", PASS))
    write_csv(root / "data/summary.csv", summaries, (*RUN_KEY, "period", "episodes", PASS))
    write_csv(root / "data/paired.csv", pairs, ("before_arm", "after_arm", *EPISODE_KEY[1:]))
    if intermediate_gifs:
        write_csv(root / "data/intermediate_gif_examples.csv", [
            {key: row[key] for key in (*EPISODE_KEY, PASS, "goal", "step_trace", "step_trace_sha256", "gif_href",
                                      "gif_sha256", "gif_frames", "gif_source")} for row in examples
        ], EPISODE_KEY)
    _verify_page(root, report, [])
    _verify_page(root, gallery, [*gifs, *(row["gif_href"] for row in examples)])
    _write_text(root / "report.html", report)
    _write_text(root / "gifs.html", gallery)
    return len(episodes), len(gifs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Read smoke run artifacts")
    parser.add_argument("--allow-incomplete", action="store_true", help="Write a progress report from completed cases")
    parser.add_argument("--intermediate-gifs", action="store_true", help="Render one successful example per arm and direction")
    args = parser.parse_args()
    root = (args.output_root or (SMOKE_OUTPUT if args.smoke else OUTPUT)).resolve()
    other_root = (OUTPUT if args.smoke else SMOKE_OUTPUT).resolve()
    if root.is_relative_to(other_root) or other_root.is_relative_to(root):
        parser.error("Use separate output roots for smoke and production runs")
    evaluations, gifs = build(root, smoke=args.smoke, allow_incomplete=args.allow_incomplete,
                             intermediate_gifs=args.intermediate_gifs)
    print(f"{root / 'report.html'}: verified {evaluations} evaluation results and {gifs} final GIFs")


if __name__ == "__main__":
    main()
