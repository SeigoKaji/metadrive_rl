"""Compare the four PPO hyperparameter trials with the saved round 4 SXS runs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

from input_attribution.reporting import _write_text

from .compare_actions import CASE_METRICS
from .compare_weights import CONDITION_KEYS, _different_fields, _stop_caption, _trace
from .report import CSS, REASONS, escaped, local_path, paragraph, section, table
from .report_assets import PROJECT, expected_cases, read_csv, read_json, write_csv
from .round6_settings import INITIAL_LEARNING_RATE, N_STEPS, NUM_ENVS, TRIALS as PPO_TRIALS
from .sac_report import _check_trace
from .telemetry import STOP_SECONDS, STOP_SPEED_KMH, summarize_episode


DEFAULT_OUTPUT = PROJECT / "outputs/ppo_round6"
DEFAULT_BASELINE = PROJECT / "outputs/scs_transfer_w0p6_continuous"
REQUESTED_TRANSITIONS = 600_000
CONDITIONS = {
    case_id: condition for case_id, condition in expected_cases().items()
    if condition["experiment_id"].startswith("A-")
}
DIRECTIONS = {"left": "左折", "right": "右折"}

EXTRA_CSS = """
main { min-width: 0; }
details { margin-block: .65rem; padding: .7rem; background: white;
  border: 1px solid var(--line); border-radius: .45rem; }
summary { cursor: pointer; color: var(--accent); font-weight: 650; }
.results td { white-space: normal; min-width: 7rem; }
.results td:first-child { min-width: 9rem; }
.results small { color: var(--muted); font-size: .84rem; }
.clips { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 15rem), 1fr));
  align-items: start; gap: .7rem; margin-top: .7rem; }
.clips figcaption { color: inherit; font-weight: 650; padding: 0 0 .45rem; }
.clips a { display: inline-block; margin-right: .35rem; }
.clips a:first-of-type { display: block; }
.clips img { background: #e9f0f2; }
.status { color: #6b3d16; }
@media (prefers-reduced-motion: reduce) { * { scroll-behavior: auto; } }
"""

MEDIA_SCRIPT = """
function openLinkedCondition(hash) {
  const target = document.getElementById(hash.slice(1));
  if (target?.matches('details')) target.open = true;
}
for (const link of document.querySelectorAll('.results a[href^="#"]')) {
  link.addEventListener('click', () => openLinkedCondition(link.hash));
}
addEventListener('hashchange', () => openLinkedCondition(location.hash));
openLinkedCondition(location.hash);
"""


@dataclass(frozen=True)
class Variant:
    label: str
    trial: str | None
    n_envs: int
    n_steps: int
    batch_size: int
    n_epochs: int
    final_rate: float = INITIAL_LEARNING_RATE

    @property
    def rollout_size(self) -> int:
        return self.n_envs * self.n_steps

    @property
    def rollouts(self) -> int:
        return math.ceil(REQUESTED_TRANSITIONS / self.rollout_size)

    @property
    def transitions(self) -> int:
        return self.rollouts * self.rollout_size

    @property
    def updates_per_rollout(self) -> int:
        return self.n_epochs * (self.rollout_size // self.batch_size)

    @property
    def schedule(self) -> str:
        return "constant" if self.final_rate == INITIAL_LEARNING_RATE else "linear_by_rollout"

    def rate_at(self, rollout: int) -> float:
        fraction = (self.rollouts - rollout) / (self.rollouts - 1)
        return self.final_rate + (INITIAL_LEARNING_RATE - self.final_rate) * fraction


BASELINE = Variant("第4回", None, 4, 4096, 64, 10)
REFERENCE = Variant("画像の現行設定", None, 32, 4096, 64, 10)
TRIALS = tuple(
    Variant(f"試験{key}", key, NUM_ENVS, N_STEPS, trial.batch_size, trial.n_epochs, trial.final_learning_rate)
    for key, trial in PPO_TRIALS.items()
)
VARIANTS = (BASELINE, *TRIALS)
PPO_CHANGE_KEYS = {
    "num_envs", "n_steps", "batch_size", "n_epochs", "checkpoint_interval_transitions",
    "learning_rate_schedule", "learning_rate_final",
}
EVAL_MATCH_KEYS = set(CONDITION_KEYS) - {"sxs_timesteps"}


@dataclass
class Run:
    root: Path
    case_id: str
    config: dict
    result: dict
    metrics: dict
    diagnostics: dict[int, dict]
    replayed: bool


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _require_fields(value: dict, expected: dict, path: Path) -> None:
    mismatches = [key for key, required in expected.items() if value.get(key) != required]
    if mismatches:
        raise ValueError(f"{path}: inconsistent values for {', '.join(mismatches)}")


def _environment(config: dict) -> dict:
    environment = config["environment"]
    source = {key: value for key, value in environment["source"].items() if key != "path"}
    return {**environment, "source": source}


def _validated_training(root: Path, experiment: str, variant: Variant, reference: Run | None) -> tuple[dict, dict]:
    model_dir = root / experiment
    summary_path = model_dir / "training_summary.json"
    summary = read_json(summary_path)
    if summary.get("status") != "success":
        return {}, {}
    config_path = model_dir / "effective_config.json"
    config = read_json(config_path)
    ppo = config["ppo"]
    _require_fields(config, {
        "smoke": False, "trial": variant.trial, "requested_total_timesteps": REQUESTED_TRANSITIONS,
    }, config_path)
    _require_fields(ppo, {
        "num_envs": variant.n_envs, "n_steps": variant.n_steps, "batch_size": variant.batch_size,
        "n_epochs": variant.n_epochs, "learning_rate": INITIAL_LEARNING_RATE, "learning_rate_schedule": variant.schedule,
        "checkpoint_interval_transitions": variant.rollout_size, "target_kl": None, "rl_seed": 0,
    }, config_path)
    if variant.trial is not None:
        _require_fields(ppo, {
            "learning_rate_final": variant.final_rate, "planned_rollouts": variant.rollouts,
            "planned_gradient_updates_per_rollout": variant.updates_per_rollout,
        }, config_path)
    environment = config["environment"]
    _require_fields(environment["action_space"], {"type": "Box", "shape": [2]}, config_path)
    _require_fields(environment["lookahead"], {"prediction_reward_weight": 0.6}, config_path)
    _require_fields(config["transfer"], {"source": None, "scs_source_timesteps": 0}, config_path)
    if reference is not None:
        inherited = ("condition", "evaluation", "transfer", "versions")
        shared_ppo = reference.config["ppo"].keys() - PPO_CHANGE_KEYS
        differences = _different_fields(
            {key: reference.config[key] for key in inherited}, {key: config[key] for key in inherited},
        )
        differences.extend(_different_fields(_environment(reference.config), _environment(config), "environment"))
        differences.extend(_different_fields(
            {key: reference.config["ppo"][key] for key in shared_ppo},
            {key: ppo[key] for key in shared_ppo}, "ppo",
        ))
        if differences:
            raise ValueError(f"{config_path}: differs from round 4 in {', '.join(differences)}")
    checkpoints = list(range(variant.rollout_size, variant.transitions + 1, variant.rollout_size))
    _require_fields(summary, {
        "id": experiment, "actual_stage_timesteps": variant.transitions, "sxs_timesteps": variant.transitions,
        "scs_timesteps": 0, "rollout_updates": variant.rollouts, "optimizer_epochs": variant.rollouts * variant.n_epochs,
        "checkpoints": checkpoints, "requested_total_timesteps": REQUESTED_TRANSITIONS, "pretrained": False,
    }, summary_path)
    if variant.trial is not None:
        _require_fields(summary, {
            "trial": variant.trial, "gradient_updates": variant.rollouts * variant.updates_per_rollout,
        }, summary_path)
    final_model = model_dir / "final.zip"
    if _sha256(final_model) != summary["model_sha256"]:
        raise ValueError(f"{final_model}: checksum differs from the training summary")
    seed = config["condition"]["map_seeds"][0]
    usage = summary["seed_usage"]
    if sorted((row["worker"], row["env_seed"], row["steps"]) for row in usage) != [
        (rank, seed, variant.transitions // variant.n_envs) for rank in range(variant.n_envs)
    ]:
        raise ValueError(f"{summary_path}: worker count, scenario seeds or collected steps differ from configuration")
    log_path = model_dir / "ppo_updates.csv"
    updates = read_csv(log_path)
    if len(updates) != variant.rollouts:
        raise ValueError(f"{log_path}: expected {variant.rollouts} rollouts")
    for rollout, (update, transitions) in enumerate(zip(updates, checkpoints, strict=True), 1):
        expected = {
            "rollout_updates": rollout, "stage_timesteps": transitions, "optimizer_epochs": rollout * variant.n_epochs,
        }
        if variant.trial is not None:
            expected["gradient_updates"] = rollout * variant.updates_per_rollout
            expected["gradient_updates_this_rollout"] = variant.updates_per_rollout
        if (any(int(update[key]) != value for key, value in expected.items())
                or not math.isclose(float(update["learning_rate"]), variant.rate_at(rollout), abs_tol=1e-12)):
            raise ValueError(f"{log_path}: inconsistent steps, updates or learning rate at rollout {rollout}")
    return config, summary


def _validated_result(
    root: Path, identifier: str, condition: dict, checkpoint: str, transitions: int,
    digest: str, reference: dict | None, *, final: bool,
) -> dict:
    path = root / "evaluation" / identifier / "result.json"
    result = read_json(path)
    if not result:
        return {}
    _require_fields(result, {
        **condition, "case_id": identifier, "stage": "comparison_sxs" if final else "diagnostics",
        "checkpoint": checkpoint, "sxs_timesteps": transitions, "scs_timesteps": 0, "pretrained": False,
        "training_map": "SXS", "training_map_seeds": [condition["map_seed"]], "pretraining_map_seeds": [],
        "deterministic": True, "evaluation_seed": 0, "evaluation_episodes": 1,
        "action_space_type": "Box", "status": "success", "model_sha256": digest,
        "vec_observation_normalization": False, "vec_reward_normalization": False,
    }, path)
    if (str(result.get("algorithm", "PPO")).upper() != "PPO" or len(result["episodes"]) != 1
            or len(result["initial_observation"]) != 262 or not local_path(root, result["step_trace"])):
        raise ValueError(f"{path}: expected one recorded PPO episode with 262 observations at reset")
    if reference is not None:
        keys = EVAL_MATCH_KEYS | {"initial_observation"}
        _require_fields(result, {key: reference[key] for key in keys}, path)
    return result


def _load_run(
    root: Path, identifier: str, condition: dict, variant: Variant, reference: Run | None,
    replays: dict[str, dict],
) -> Run | None:
    experiment = condition["experiment_id"]
    config, summary = _validated_training(root, experiment, variant, reference)
    if not summary:
        return None
    result = _validated_result(
        root, identifier, condition, f"{experiment}/final.zip", variant.transitions, summary["model_sha256"],
        reference.result if reference is not None else None, final=True,
    )
    if not result:
        return None
    trace = _trace(root, result)
    if not trace or not _check_trace(result, trace):
        raise ValueError(f"{root}/evaluation/{identifier}: the continuous-action trace is inconsistent")
    for asset in ("gif", "trajectory_plot", "timeseries_plot"):
        if not local_path(root, result[asset]):
            raise ValueError(f"{root}/evaluation/{identifier}: missing {asset}")
    episode = result["episodes"][0]
    recalculated = summarize_episode(
        trace, dt=result["control_dt_s"], termination_reason=episode["termination_reason"],
    )
    _require_fields(episode, recalculated, root / "evaluation" / identifier / "result.json")
    metrics = {key: episode[key] for key in CASE_METRICS}
    metrics.update(
        turn_entered=episode["turn_enter_speed_kmh"] is not None,
        ended_out_of_road=episode["termination_reason"] == "out_of_road",
        ended_timeout=episode["termination_reason"] == "max_step_truncation",
        stopped=bool(episode["stops"]),
        stopped_until_timeout=episode["stopped_until_timeout"],
        stops=json.dumps(episode["stops"], ensure_ascii=False),
        maximum_route_progress_m=max(row["route_s_m"] for row in trace) - trace[0]["route_s_m"],
        peak_speed_kmh=max(row["speed_kmh"] for row in trace),
    )
    diagnostics = {}
    for steps in summary["checkpoints"][:-1]:
        stem = f"{steps:08d}"
        checkpoint = f"{experiment}/checkpoints/{stem}.zip"
        ledger = read_json((root / checkpoint).with_suffix(".json"))
        observed = _validated_result(
            root, f"{identifier}-{stem}", condition, checkpoint, steps, ledger["model_sha256"], result, final=False,
        )
        if observed:
            diagnostics[steps] = observed
    replay = replays.get(identifier, {})
    replayed = (
        replay.get("verification_status") == "complete" and replay.get("replay_matches") == "True"
        and replay.get("model_sha256") == result["model_sha256"]
        and replay.get("reference_trace_sha256") == _sha256(root / result["step_trace"])
        and replay.get("reference_result_sha256") == _sha256(root / "evaluation" / identifier / "result.json")
    )
    return Run(root, identifier, config, result, metrics, diagnostics, replayed)


def _load_runs(output: Path, baseline: Path) -> dict[Variant, dict[str, Run]]:
    runs = {}
    for variant in VARIANTS:
        root = baseline if variant.trial is None else output / f"trial_{variant.trial}"
        replays = {row["case_id"]: row for row in read_csv(root / "report/replay_check.csv")}
        runs[variant] = {}
        for identifier, condition in CONDITIONS.items():
            reference = None if variant == BASELINE else runs[BASELINE].get(identifier)
            run = _load_run(root, identifier, condition, variant, reference, replays)
            if run is not None:
                runs[variant][identifier] = run
    return runs


def _load_geometry(baseline: Path) -> dict[int, dict]:
    geometry = {
        int(row["map_seed"]): row for row in read_csv(baseline / "geometry/summary.csv")
        if row["map_name"] == "SXS"
    }
    if set(geometry) != {0, 1}:
        raise ValueError(f"{baseline}: expected SXS geometry for road seeds 0 and 1")
    return geometry


def _check_geometry(output: Path, baseline: Path, geometry: dict[int, dict], *, require_complete: bool) -> None:
    for variant in TRIALS:
        root = output / f"trial_{variant.trial}"
        for road in geometry.values():
            source = local_path(baseline, road["geometry"])
            comparison = local_path(root, road["geometry"])
            if comparison is None and not require_complete:
                continue
            if source is None or comparison is None or read_json(source) != read_json(comparison):
                raise ValueError(f"{root}: saved road geometry differs for SXS seed {road['map_seed']}")


def _url(path: Path, directory: Path) -> str:
    return quote(Path(os.path.relpath(path, directory)).as_posix())


def _asset(directory: Path, path: Path, label: str) -> str:
    return f'<a href="{_url(path, directory)}">{escaped(label)}</a>'


def _reason_name(reason: str) -> str:
    return "ゴール到達" if reason == "success" else REASONS.get(reason, reason)


def _settings() -> str:
    columns = (BASELINE, REFERENCE, *TRIALS)
    rows = (
        ("並列環境数", lambda variant: f"{variant.n_envs:,}"),
        ("環境あたりの n_steps", lambda variant: f"{variant.n_steps:,}"),
        ("batch_size", lambda variant: f"{variant.batch_size:,}"),
        ("n_epochs", lambda variant: f"{variant.n_epochs:,}"),
        ("学習率", lambda variant: "3e-4 固定" if variant.schedule == "constant" else "3e-4 → 3e-5"),
        ("1サイクルの収集遷移数", lambda variant: f"{variant.rollout_size:,}"),
        ("1サイクルの勾配更新回数", lambda variant: f"{variant.updates_per_rollout:,}"),
        ("収集・学習サイクル数", lambda variant: f"{variant.rollouts:,}"),
        ("全体の勾配更新回数", lambda variant: f"{variant.rollouts * variant.updates_per_rollout:,}"),
        ("学習遷移数", lambda variant: f"{variant.transitions:,}"),
    )
    return (
        table(("1モデルあたり", *(variant.label for variant in columns)),
              ((label, *(format_value(variant) for variant in columns)) for label, format_value in rows))
        + paragraph(
            "画像の現行欄は32環境の設定値から算出した参考値です。保存済みの第4回は4環境で、"
            "試験Aとの間では並列環境数とn_stepsの両方が変わります。"
            "試験AからBではバッチサイズ、BからCではエポック数、CからDでは学習率を変更します。"
            "指定60万遷移を含む最後の収集サイクルまで学習します。試験Dは第1サイクルで3e-4、"
            "第19サイクルで3e-5となるように学習率を線形に減衰させます。",
            note=True,
        )
    )


def _overview(runs: dict[Variant, dict[str, Run]]) -> str:
    labels = (
        ("進入", "turn_entered"), ("通過", "turn_pass"), ("ゴール", "success"),
        ("厳密成功", "strict_success"), ("指定車線逸脱", "lane_departure"),
        ("道路逸脱で終了", "ended_out_of_road"), ("時間切れ", "ended_timeout"), ("持続停止", "stopped"),
    )
    rows = []
    for variant, available in runs.items():
        members = list(available.values())
        rows.append((
            variant.label, f"{len(members)}/4",
            *(f"{sum(run.metrics[key] for run in members)}/{len(members)}" if members else "—" for _, key in labels),
        ))
    return table(("設定", "評価済み", *(label for label, _ in labels)), rows)


def _outcome(run: Run | None) -> str:
    if run is None:
        return '<span class="status">評価待ち</span>'
    m = run.metrics
    flags = (
        "進入" if m["turn_entered"] else "進入前まで", "通過" if m["turn_pass"] else "未通過",
        "ゴール到達" if m["success"] else "未到達",
    )
    caption = "・".join(flags)
    stopped = _stop_caption(m["stops"])
    return (
        f"<strong>{escaped(_reason_name(m['termination_reason']))}・{m['episode_time_s']:.1f}秒</strong>"
        f"<br><small>{caption}<br>最大前進 {m['maximum_route_progress_m']:.2f} m"
        f"<br>指定車線内 {m['time_in_target_lane_ratio']:.1%}<br>持続停止 {escaped(stopped)}</small>"
    )


def _film(directory: Path, variant: Variant, run: Run | None) -> str:
    label = escaped(variant.label)
    if run is None:
        return f'<figure><figcaption>{label}</figcaption><p class="status">評価待ち</p></figure>'
    gif_url = _url(run.root / run.result["gif"], directory)
    model_dir = run.root / run.result["experiment_id"]
    links = (
        (run.root / run.result["trajectory_plot"], "軌跡"),
        (run.root / run.result["timeseries_plot"], "時系列"),
        (run.root / "evaluation" / run.case_id / "result.json", "評価JSON"),
        (model_dir / "effective_config.json", "実効設定"),
        (model_dir / "ppo_updates.csv", "学習ログ"),
    )
    return (
        f'<figure><figcaption>{label}</figcaption>'
        f'<a href="{gif_url}"><img loading="lazy" decoding="async" src="{gif_url}" alt="{label}の走行GIF">GIFを開く</a>'
        f'<p>{" ".join(_asset(directory, path, text) for path, text in links)}</p></figure>'
    )


def _by_condition(
    runs: dict[Variant, dict[str, Run]], geometry: dict[int, dict], baseline: Path, directory: Path,
) -> tuple[str, str]:
    rows, films = [], []
    for identifier, condition in CONDITIONS.items():
        experiment = condition["experiment_id"]
        seed = condition["map_seed"]
        speed = condition["evaluation_initial_speed_kmh"]
        road = geometry[seed]
        title = f"{experiment}・{DIRECTIONS[road['turn_direction']]}・初速 {speed} km/h"
        distance = float(road["distance_to_turn_m"])
        diagram = _asset(directory, baseline / road["diagram"], f"道路シード {seed}")
        label = f'<a href="#{experiment}">{title}</a><br><small>{diagram}・旋回開始まで {distance:.1f} m</small>'
        rows.append((label, *(_outcome(runs[variant].get(identifier)) for variant in VARIANTS)))
        media = "".join(_film(directory, variant, runs[variant].get(identifier)) for variant in VARIANTS)
        films.append(f'<details id="{experiment}"><summary>{title}</summary><div class="clips">{media}</div></details>')
    return table(("走行条件", *(variant.label for variant in VARIANTS)), rows), "".join(films)


def _diagnostic_cell(episodes: list[dict]) -> str:
    if not episodes:
        return "—"
    n = len(episodes)
    entered = sum(episode["turn_enter_speed_kmh"] is not None for episode in episodes)
    passed = sum(episode["turn_pass"] for episode in episodes)
    goals = sum(episode["success"] for episode in episodes)
    departed = sum(episode["termination_reason"] == "out_of_road" for episode in episodes)
    stopped = sum(bool(episode["stops"]) for episode in episodes)
    return (
        f"進入 {entered}/{n}・通過 {passed}/{n}・ゴール {goals}/{n}"
        f"<br><small>道路逸脱で終了 {departed}/{n}・持続停止 {stopped}/{n}</small>"
    )


def _diagnostic_overview(runs: dict[Variant, dict[str, Run]]) -> str:
    rows = []
    for identifier, condition in CONDITIONS.items():
        models = [runs[variant].get(identifier) for variant in VARIANTS]
        if not all(models):
            continue
        common_steps = sorted(set.intersection(*(set(run.diagnostics) for run in models)))
        rows.append((
            condition["experiment_id"],
            *(_diagnostic_cell([run.diagnostics[step]["episodes"][0] for step in common_steps]) for run in models),
        ))
    note = paragraph(
        "全設定で共通する収集遷移数（32,768ごと、最大589,824）だけを集計しています。"
        "試験A〜Dは各モデル18地点、第4回には追加の途中評価地点があります。最終評価は含めていません。",
        note=True,
    )
    return note + table(("走行条件", *(variant.label for variant in VARIANTS)), rows)


def _csv_rows(runs: dict[Variant, dict[str, Run]], geometry: dict[int, dict], directory: Path) -> list[dict]:
    rows = []
    for variant, available in runs.items():
        for identifier, run in available.items():
            result = run.result
            road = geometry[result["map_seed"]]
            baseline_run = runs[BASELINE].get(identifier)
            maximum_progress = run.metrics["maximum_route_progress_m"]
            rows.append({
                "variant": variant.label,
                "trial": variant.trial,
                "experiment_id": result["experiment_id"],
                "case_id": identifier,
                "map_seed": result["map_seed"],
                "turn_direction": road["turn_direction"],
                "initial_speed_kmh": result["evaluation_initial_speed_kmh"],
                "distance_to_turn_m": road["distance_to_turn_m"],
                "num_envs": variant.n_envs,
                "n_steps": variant.n_steps,
                "batch_size": variant.batch_size,
                "n_epochs": variant.n_epochs,
                "learning_rate_schedule": variant.schedule,
                "learning_rate_initial": INITIAL_LEARNING_RATE,
                "learning_rate_final": variant.final_rate,
                "rollout_updates": variant.rollouts,
                "gradient_updates_per_rollout": variant.updates_per_rollout,
                "gradient_updates": variant.rollouts * variant.updates_per_rollout,
                "training_transitions": result["sxs_timesteps"],
                **run.metrics,
                "delta_maximum_route_progress_vs_round4_m": None if baseline_run is None else (
                    maximum_progress - baseline_run.metrics["maximum_route_progress_m"]
                ),
                "model_sha256": result["model_sha256"],
                "replay_matches": run.replayed,
                "diagnostic_evaluations": len(run.diagnostics),
                "gif": _url(run.root / result["gif"], directory),
                "evaluation_json": _url(run.root / "evaluation" / identifier / "result.json", directory),
            })
    return rows


def build_report(output: Path, baseline: Path, *, require_complete: bool) -> Path:
    directory = output / "report"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _build_report(directory, baseline, require_complete=require_complete)


def _build_report(directory: Path, baseline: Path, *, require_complete: bool) -> Path:
    runs = _load_runs(directory.parent, baseline)
    trial_runs = [run for variant in TRIALS for run in runs[variant].values()]
    available = len(trial_runs)
    evaluated = len(CONDITIONS) * len(TRIALS)
    checked = sum(run.replayed for run in trial_runs)
    missing = [
        f"{variant.label}/{identifier}"
        for variant, observed in runs.items() for identifier in CONDITIONS
        if identifier not in observed or len(observed[identifier].diagnostics) != variant.rollouts - 1
    ]
    if require_complete and missing:
        raise ValueError("Training, final evaluation or checkpoint evaluation incomplete: " + ", ".join(missing))
    if require_complete and checked != evaluated:
        raise ValueError(f"Expected {evaluated} verified final replays, found {checked}")
    geometry = _load_geometry(baseline)
    _check_geometry(directory.parent, baseline, geometry, require_complete=require_complete)
    rows = _csv_rows(runs, geometry, directory)
    csv = directory / "comparison.csv"
    path = directory / "index.html"
    write_csv(csv, rows, ("variant", "trial", "experiment_id", "case_id"))
    outcomes, clips = _by_condition(runs, geometry, baseline, directory)
    entered = sum(run.metrics["turn_entered"] for run in trial_runs)
    passed = sum(run.metrics["turn_pass"] for run in trial_runs)
    note = (
        f"第6回は最終評価が{available}/{evaluated}件完了し、交差点への進入は{entered}/{available}件、"
        f"通過は{passed}/{available}件でした。保存モデルの再走行一致は{checked}/{available}件です。"
        if available else "第6回の最終評価を取得待ちです。"
    )
    overview = (
        f'<p class="summary">{escaped(note)}</p>' + _overview(runs)
        + paragraph("各道路・初速・ハイパーパラメータの組み合わせで学習乱数シード0を1回使用し、"
                    "最終モデルは同じ初期条件から決定論的に1走行ずつ評価しました。"
                    f"持続停止は同じ区間で{STOP_SPEED_KMH:g} km/h未満が{STOP_SECONDS:g}秒以上続いた場合です。"
                    "厳密成功は旋回区間を通過し、指定車線を維持し、発進位置以外で持続停止せずにゴールへ到達した走行です。",
                    note=True)
    )
    sections = (
        section("results", "最終評価の集計", overview)
        + section("settings", "ハイパーパラメータ", _settings())
        + section("conditions", "走行条件ごとの結果", f'<div class="results">{outcomes}</div>')
        + section("films", "走行GIFと実行ログ", clips)
        + section("checkpoints", "学習途中の共通地点", f'<div class="results">{_diagnostic_overview(runs)}</div>')
    )
    _write_text(path, f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第6回 · PPOハイパーパラメータ比較</title>
<style>{CSS}{EXTRA_CSS}</style>
</head>
<body>
<header>
<h1>第6回 PPOハイパーパラメータ比較</h1>
<p>交差点を一から学習するA系列4条件で、第4回の連続行動PPOと試験A〜Dを比較します。先読み位置ペナルティの重みは0.6です。</p>
<nav aria-label="レポートの目次">
<a href="#results">最終集計</a><a href="#settings">設定</a><a href="#conditions">条件別の結果</a>
<a href="#films">走行GIF</a><a href="#checkpoints">途中評価</a><a href="comparison.csv">最終走行のCSV</a>
</nav>
</header>
<main>{sections}</main>
<script>{MEDIA_SCRIPT}</script>
</body>
</html>
""")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    output, baseline = args.output_root.resolve(), args.baseline.resolve()
    if output == baseline or output in baseline.parents or baseline in output.parents:
        parser.error("Use separate output and baseline directories")
    print(build_report(output, baseline, require_complete=args.require_complete), flush=True)


if __name__ == "__main__":
    main()
