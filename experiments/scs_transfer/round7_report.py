"""Select the round 7 observation trial and compare the saved A-04 evaluations."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import json
import math
from pathlib import Path
from statistics import median
from zipfile import BadZipFile, ZipFile

from input_attribution.reporting import _write_text
from lookahead_learning.checkpoint import route_points_spec

from .compare_weights import _different_fields, _trace
from .report import CSS, REGION_LABELS, escaped, fmt, local_path, paragraph, section, table
from .report_assets import PROJECT, read_csv, read_json, write_csv
from .round6_report import (
    CONDITIONS, REQUESTED_TRANSITIONS, TRIALS, _asset, _reason_name,
    _require_fields, _sha256, _url, _validated_training,
)
from .sac_report import _check_trace
from .telemetry import REWARD_TERMS, STOP_SECONDS, STOP_SPEED_KMH, summarize_episode


DEFAULT_OUTPUT = PROJECT / "outputs/ppo_round7"
DEFAULT_BASELINE = PROJECT / "outputs/ppo_round6"
MODEL = "A-04"
CASE = "A-04-SXS-1"
SCENE = CONDITIONS[CASE]
ROLLOUT_STEPS = 32_768
CHECKPOINTS = tuple(i * ROLLOUT_STEPS for i in range(1, 20))
POINT_DISTANCES_M = tuple(int(value) for value in route_points_spec()["distances_m"])
MILESTONES = {
    "strict_success": "厳密成功", "success": "ゴール", "turn_pass": "旋回通過", "turn_entered": "旋回進入",
}
RECENT_COUNT = 3
PROGRESS_TOLERANCE_M = 1.0
SELECTION_RULE = (
    "最終評価の厳密成功・ゴール・通過・進入を順に比較し、次に直前3時点での各達成回数を同じ順で比較する。"
    "同じ場合は、最初の車線逸脱までの最大進捗を最終と直前3時点の中央値で比較し、"
    "同じ試験が両方で1 m以上上回れば採用する。"
    "両方の進捗差が1 m未満で、双方が最終走行の発進後に持続停止した場合は、再発進できた試験を優先する。"
    "それ以外は勾配更新数の少ないDを採用する。"
)


@dataclass(frozen=True)
class Spec:
    key: str
    trial: str
    width: int
    points: bool = False

    @property
    def title(self) -> str:
        origin = "第6回" if self.width == 64 else "第7回"
        points = "＋5点" if self.points else ""
        return f"{origin} {self.trial}・{self.width}幅{points}"

    @property
    def input_size(self) -> int:
        return 262 + 3 * len(POINT_DISTANCES_M) * self.points


@dataclass
class Run:
    root: Path
    spec: Spec
    config: dict
    summary: dict
    updates: list[dict]
    results: dict[int, dict]
    metrics: dict[int, dict]

    @property
    def final(self) -> dict:
        return self.metrics[CHECKPOINTS[-1]]

    @property
    def final_result(self) -> dict:
        return self.results[CHECKPOINTS[-1]]


BASELINES = (Spec("trial_D", "D", 64), Spec("trial_A", "A", 64))
WIDTH_TRIALS = (Spec("01_D_256", "D", 256), Spec("02_A_256", "A", 256))


def _verify_environment(spec: Spec, config: dict, reference: dict) -> None:
    """Remove only the intended observation difference and source file location."""
    observed = dict(config["environment"])
    expected = dict(reference["environment"])
    observed_source = dict(observed.pop("source"))
    expected_source = dict(expected.pop("source"))
    for source in (observed_source, expected_source):
        source.pop("path")
        if spec.points:
            source.pop("sha256")
    _require_fields(observed_source, expected_source, Path(spec.key) / MODEL / "effective_config.json")
    for environment in (observed, expected):
        # Check the observation space against its own variant below.
        environment.pop("observation_space")
    observed["lookahead"] = dict(observed["lookahead"])
    enabled = observed["lookahead"].pop("route_points_enabled", False)
    if enabled is not spec.points:
        raise ValueError(f"{spec.key}: route_points_enabled does not match the run")
    expected_points = route_points_spec() if spec.points else None
    if observed.pop("route_points", None) != expected_points:
        raise ValueError(f"{spec.key}: route-point metadata does not match the expected observation")
    differences = _different_fields(expected, observed, "environment")
    if differences:
        raise ValueError(f"{spec.key}: environmental conditions differ in {', '.join(differences)}")
    _require_fields(config["environment"]["observation_space"], {
        "type": "Box", "dtype": "float32", "shape": [spec.input_size],
        "low": [0.0] * spec.input_size, "high": [1.0] * spec.input_size,
    }, Path(spec.key) / MODEL / "effective_config.json")


def _verify_settings(root: Path, spec: Spec, config: dict, baseline: Run) -> None:
    reference = baseline.config
    config_path = root / MODEL / "effective_config.json"
    shared = ("condition", "evaluation", "transfer", "versions", "smoke", "requested_total_timesteps")
    _require_fields(config, {key: reference[key] for key in shared}, config_path)
    _verify_environment(spec, config, reference)
    space = f"Box(0.0, 1.0, ({spec.input_size},), float32)"
    arch = {"pi": [spec.width, spec.width], "vf": [spec.width, spec.width]}
    original_ppo = reference["ppo"]
    reference_layers = original_ppo["policy_architecture"]
    width, features = baseline.spec.width, baseline.spec.input_size
    architecture = reference_layers.replace(
        f"in_features={width}", f"in_features={spec.width}",
    ).replace(f"out_features={width}", f"out_features={spec.width}").replace(
        f"in_features={features}", f"in_features={spec.input_size}",
    )
    expected = {
        **original_ppo, "net_arch": arch, "policy_kwargs": {"net_arch": arch},
        "observation_space": space, "policy_architecture": architecture,
    }
    problems = _different_fields(expected, config["ppo"], "ppo")
    if problems:
        raise ValueError(f"{config_path}: PPO settings differ in {', '.join(problems)}")
    profile = root / "input_profile.toml"
    if profile.is_file():
        digest = config["environment"]["source"]["sha256"]
        if _sha256(profile) != digest:
            raise ValueError(f"{profile}: differs from the recorded experiment profile")


def _checkpoint(root: Path, steps: int, *, final: bool, archived: bool, summary: dict) -> tuple[str, str]:
    relative = f"{MODEL}/final.zip" if final else f"{MODEL}/checkpoints/{steps:08d}.zip"
    path = root / relative
    digest = summary["model_sha256"] if final else read_json(path.with_suffix(".json"))["model_sha256"]
    # Round 6 archives retain the individual checkpoint hashes and evaluation, plus the final ZIP.
    if (final or not archived or path.is_file()) and _sha256(path) != digest:
        raise ValueError(f"{path}: does not match the saved SHA-256")
    return relative, digest


def _verify_saved_model(path: Path, config: dict) -> None:
    with ZipFile(path) as model:
        data = json.loads(model.read("data"))
    ppo = config["ppo"]
    _require_fields(data, {
        "policy_kwargs": ppo["policy_kwargs"], "batch_size": ppo["batch_size"], "n_epochs": ppo["n_epochs"],
        "n_steps": ppo["n_steps"], "n_envs": ppo["num_envs"], "num_timesteps": CHECKPOINTS[-1],
        "lookahead_config": config["environment"]["lookahead"],
        "route_points_spec": config["environment"].get("route_points"),
    }, path)


def _verify_observation(observed: list, spec: Spec, initial: list | None, path: Path) -> None:
    if len(observed) != spec.input_size or not all(math.isfinite(x) and 0 <= x <= 1 for x in observed):
        raise ValueError(f"{path}: unexpected bounds or reset observation length")
    if initial is not None and observed[:262] != initial[:262]:
        raise ValueError(f"{path}: the original 262 reset features differ")
    if spec.points:
        # The A-04 spawn state is at the lane center and the first 100 m are straight.
        expected = [(1 + distance / 100) / 2 for distance in POINT_DISTANCES_M]
        for index, x in enumerate(expected):
            forward, left, valid = observed[262 + 3 * index:265 + 3 * index]
            if valid != 1 or not (
                math.isclose(forward, x, abs_tol=1e-6) and math.isclose(left, 0.5, abs_tol=1e-6)
            ):
                raise ValueError(f"{path}: unexpected reset values for {POINT_DISTANCES_M[index]} m point")


def _metrics(result: dict, trace: list[dict], path: Path) -> dict:
    episode = result["episodes"][0]
    recalculated = summarize_episode(
        trace, dt=result["control_dt_s"], termination_reason=episode["termination_reason"],
    )
    _require_fields(episode, recalculated, path)
    origin = trace[0]["route_s_m"]
    departure_index = next(
        (i for i, row in enumerate(trace[1:], 1) if row["in_target_lane"] is False), len(trace),
    )
    departure = trace[departure_index] if departure_index < len(trace) else None
    stops = episode["stops"]
    return {
        **episode,
        "turn_entered": episode["turn_enter_speed_kmh"] is not None,
        "first_lane_departure_m": None if departure is None else departure["route_s_m"] - origin,
        "first_lane_departure_time_s": None if departure is None else departure["time_s"],
        "in_lane_progress_m": max(row["route_s_m"] for row in trace[:departure_index]) - origin,
        "maximum_route_progress_m": max(row["route_s_m"] for row in trace) - origin,
        "peak_speed_kmh": max(row["speed_kmh"] for row in trace),
        "first_stop_progress_m": None if not stops else stops[0]["route_s_m"] - origin,
        "maximum_stop_duration_s": max((stop["duration_s"] for stop in stops), default=None),
        "crash_vehicle": any(row["crash_vehicle"] for row in trace),
        "crash_object": any(row["crash_object"] for row in trace),
    }


def _point_counts(spec: Spec, trace: list[dict], initial: list, path: Path) -> dict:
    if not spec.points:
        if any("route_point_observation" in row or "route_point_clipped" in row for row in trace):
            raise ValueError(f"{path}: route-point telemetry present in a conventional observation")
        return {}
    if trace[0].get("route_point_observation") != initial[262:]:
        raise ValueError(f"{path}: reset point telemetry differs from the observation")
    valid_counts = [0] * len(POINT_DISTANCES_M)
    clipped_counts = [0] * len(POINT_DISTANCES_M)
    for row in trace:
        points = row.get("route_point_observation") or []
        clipped = row.get("route_point_clipped") or []
        if len(points) != 3 * len(POINT_DISTANCES_M) or len(clipped) != len(POINT_DISTANCES_M):
            raise ValueError(f"{path}: missing route-point telemetry at step {row['step']}")
        for index, flag in enumerate(clipped):
            forward, left, valid = points[3 * index:3 * index + 3]
            if (
                type(flag) is not bool or valid not in (0, 1) or not (0 <= forward <= 1 and 0 <= left <= 1)
                or (valid == 0 and (forward != 0.5 or left != 0.5 or flag))
                or (flag and forward not in (0, 1) and left not in (0, 1))
            ):
                raise ValueError(f"{path}: unexpected route-point telemetry at step {row['step']}")
            valid_counts[index] += int(valid)
            clipped_counts[index] += int(flag)
    return {"point_samples": len(trace), "point_valid_counts": valid_counts, "point_clipped_counts": clipped_counts}


def _load_run(root: Path, spec: Spec, baseline: Run | None = None) -> Run:
    variant = next(trial for trial in TRIALS if trial.trial == spec.trial)
    config, summary = _validated_training(root, MODEL, variant, reference=None)
    if not summary:
        raise ValueError(f"{root}: {MODEL} の学習完了記録がありません")
    if baseline is not None:
        _verify_settings(root, spec, config, baseline)
    else:
        _require_fields(config["ppo"], {
            "net_arch": {"pi": [64, 64], "vf": [64, 64]},
        }, root / MODEL / "effective_config.json")
    _verify_saved_model(root / MODEL / "final.zip", config)
    results = {}
    metrics = {}
    for steps in CHECKPOINTS:
        final = steps == CHECKPOINTS[-1]
        identifier = CASE if final else f"{CASE}-{steps:08d}"
        path = root / "evaluation" / identifier / "result.json"
        result = read_json(path)
        if not result:
            raise ValueError(f"{path}: 共通遷移数の評価記録がありません")
        relative, digest = _checkpoint(root, steps, final=final, archived=baseline is None, summary=summary)
        _require_fields(result, {
            **SCENE, "case_id": identifier, "stage": "comparison_sxs" if final else "diagnostics",
            "checkpoint": relative, "sxs_timesteps": steps, "scs_timesteps": 0, "pretrained": False,
            "training_map": "SXS", "training_map_seeds": [1], "pretraining_map_seeds": [],
            "deterministic": True, "evaluation_seed": 0, "evaluation_episodes": 1,
            "action_space_type": "Box", "status": "success", "model_sha256": digest,
            "vec_observation_normalization": False, "vec_reward_normalization": False,
            "physics_dt_s": config["environment"]["physical_dt"],
            "control_dt_s": config["environment"]["control_dt"],
        }, path)
        if str(result.get("algorithm", "PPO")).upper() != "PPO" or len(result["episodes"]) != 1:
            raise ValueError(f"{path}: expected one recorded PPO episode")
        initial = baseline.results[steps]["initial_observation"] if baseline is not None else None
        if initial is None and results:
            initial = results[CHECKPOINTS[0]]["initial_observation"]
        _verify_observation(result["initial_observation"], spec, initial, path)
        trace = _trace(root, result)
        if not _check_trace(result, trace):
            raise ValueError(f"{path}: the continuous-action trace is inconsistent")
        if final:
            for media in ("gif", "trajectory_plot", "timeseries_plot"):
                if local_path(root, result.get(media)) is None:
                    raise ValueError(f"{path}: missing {media}")
        results[steps] = result
        metrics[steps] = _metrics(result, trace, path)
        metrics[steps].update(_point_counts(spec, trace, result["initial_observation"], path))
    return Run(root, spec, config, summary, read_csv(root / MODEL / "ppo_updates.csv"), results, metrics)


def _candidate_values(run: Run) -> dict:
    prior = [run.metrics[step] for step in CHECKPOINTS[-RECENT_COUNT - 1:-1]]
    return {
        "model_sha256": run.summary["model_sha256"],
        "final_milestones": [int(run.final[key]) for key in MILESTONES],
        "recent_milestone_counts": [sum(int(value[key]) for value in prior) for key in MILESTONES],
        "final_in_lane_progress_m": run.final["in_lane_progress_m"],
        "recent_median_in_lane_progress_m": median(value["in_lane_progress_m"] for value in prior),
        "final_restart_after_stop": run.final["restart_after_stop"],
    }


def _select(candidates: dict[str, dict]) -> tuple[str, str]:
    a, d = candidates["A"], candidates["D"]
    for key, label in (("final_milestones", "最終評価"), ("recent_milestone_counts", "直前3評価の達成回数")):
        for metric, left, right in zip(MILESTONES.values(), a[key], d[key], strict=True):
            if left != right:
                winner = "A" if left > right else "D"
                return winner, f"{label}で試験{winner}の{metric}が上回った。"
    final_gap = a["final_in_lane_progress_m"] - d["final_in_lane_progress_m"]
    recent_gap = a["recent_median_in_lane_progress_m"] - d["recent_median_in_lane_progress_m"]
    tolerance = PROGRESS_TOLERANCE_M
    if min(final_gap, recent_gap) >= tolerance:
        return "A", "最終と直前3時点の中央値で試験Aの逸脱前進捗が1 m以上長かった。"
    if max(final_gap, recent_gap) <= -tolerance:
        return "D", "最終と直前3時点の中央値で試験Dの逸脱前進捗が1 m以上長かった。"
    restart_a, restart_d = a["final_restart_after_stop"], d["final_restart_after_stop"]
    if max(abs(final_gap), abs(recent_gap)) < tolerance and {restart_a, restart_d} == {False, True}:
        winner = "A" if restart_a else "D"
        return winner, f"最終の持続停止後に試験{winner}が再発進した。"
    return "D", "選定基準を満たす優位差がなかったため、勾配更新数の少ない試験Dを採用した。"


def _selection(runs: list[Run]) -> dict:
    candidates = {run.spec.trial: _candidate_values(run) for run in runs}
    selected, reason = _select(candidates)
    return {
        "selected_trial": selected, "reason": reason, "rule": SELECTION_RULE,
        "milestones": list(MILESTONES), "recent_steps": list(CHECKPOINTS[-RECENT_COUNT - 1:-1]),
        "candidates": candidates,
    }


def _load_baselines(root: Path) -> dict[str, Run]:
    baselines = {spec.trial: _load_run(root / spec.key, spec) for spec in BASELINES}
    left, right = (baselines[trial] for trial in ("A", "D"))
    _verify_environment(left.spec, left.config, right.config)
    if left.config["versions"] != right.config["versions"] or any(
        left.results[step]["initial_observation"] != right.results[step]["initial_observation"]
        for step in CHECKPOINTS
    ):
        raise ValueError(f"{root}: saved A and D reference conditions differ")
    return baselines


def _save_selection(path: Path, selection: dict, *, select: bool) -> None:
    if path.is_file():
        if read_json(path) != selection:
            raise ValueError(f"{path}: the selection no longer matches the first two trials")
    elif select:
        _write_text(path, json.dumps(selection, ensure_ascii=False, indent=2) + "\n")
    else:
        raise ValueError(f"{path}: record the third trial selection using --select first")


def _replay_result(run: Run, evidence: dict) -> str:
    model = run.final_result
    row = evidence["replays"].get(run.spec.trial, {}) if run.spec.width == 64 and evidence else {}
    if run.spec.width == 256:
        row = next((row for row in read_csv(run.root / "report/replay_check.csv") if row["case_id"] == CASE), {})
    if not row:
        return "再走行記録なし"
    if row.get("verification_status") != "complete":
        raise ValueError(f"{run.root}: final model replay was not completed")
    expected = {
        "model_sha256": model["model_sha256"],
        "reference_trace_sha256": _sha256(run.root / model["step_trace"]),
        "reference_result_sha256": _sha256(run.root / "evaluation" / CASE / "result.json"),
    }
    if any(row.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{run.root}: replay references differ from the saved model or final evaluation")
    max_position_error = float(row["trajectory_max_error_m"])
    reward_error = float(row["reward_abs_difference"])
    exact_observation = str(row["reset_observation_exact"]) == "True"
    same_end = str(row["termination_reason_equal"]) == "True"
    matched = "完全一致" if str(row["replay_matches"]) == "True" else "完全一致せず"
    caption = (
        f"{matched}。初回観測{'一致' if exact_observation else '差あり'}、"
        f"終了理由{'一致' if same_end else '差あり'}、最大位置差 {max_position_error:.3g} m、"
        f"総報酬差 {reward_error:.3g}。"
    )
    saved_actions = row.get("replay_using_saved_action_sequence")
    if saved_actions:
        keys = (
            "requested_and_applied_actions_exact", "trajectory_and_speed_exact", "reset_observation_exact",
            "reward_component_sequences_exact", "termination_flag_sequences_exact",
        )
        fixed_match = "一致" if all(saved_actions.get(key) for key in keys) else "差あり"
        caption += (
            f"方策の操作の最大差 {row['policy_action_max_abs_difference']:.3g}。"
            f"保存済み操作列での再走行は初回観測・操作・軌跡・報酬・終了フラグが{fixed_match}。"
        )
    return caption


def _comparison_rows(runs: list[Run], directory: Path, replay: dict[str, str]) -> list[dict]:
    rows = []
    for run in runs:
        final = run.final
        values = {key: value for key, value in final.items() if not isinstance(value, (list, dict))}
        rows.append({
            "variant": run.spec.key, "trial": run.spec.trial, "hidden_width": run.spec.width,
            "input_size": run.spec.input_size, "route_points": run.spec.points,
            "training_transitions": run.summary["actual_stage_timesteps"],
            "training_seconds": run.summary["elapsed_seconds"],
            "gradient_updates": run.summary["gradient_updates"],
            "model_sha256": run.summary["model_sha256"], **values,
            "stops": json.dumps(final["stops"], ensure_ascii=False),
            "gif": _url(run.root / run.final_result["gif"], directory),
            "evaluation_json": _url(run.root / "evaluation" / CASE / "result.json", directory),
            "replay": replay[run.spec.key],
        })
    return rows


def _chart(runs: list[Run], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    styles = (
        ("R6 D 64", "#1e6091", "--"), ("R6 A 64", "#a04b18", "--"),
        ("R7 D 256", "#1e6091", "-"), ("R7 A 256", "#a04b18", "-"),
        (f"R7 {runs[-1].spec.trial} 256 + 5 points", "#11765a", "-"),
    )
    grid = (
        ("In-lane progress before first departure (m)", "in_lane_progress_m", False),
        ("Maximum route progress (m)", "maximum_route_progress_m", False),
        ("Mean rollout episode reward", "mean_episode_reward", True),
        ("Goal rate in completed rollout episodes", "success_rate", True),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained", sharex=True)
    for ax, (title, metric, training) in zip(axes.flat, grid, strict=True):
        finite_values = []
        for run, (label, color, linestyle) in zip(runs, styles, strict=True):
            values = (
                [float(row[metric]) if row.get(metric) else math.nan for row in run.updates]
                if training else [run.metrics[step][metric] for step in CHECKPOINTS]
            )
            ax.plot([step / 1_000 for step in CHECKPOINTS], values, label=label,
                    color=color, linestyle=linestyle, marker=".", linewidth=1.8)
            finite_values.extend(value for value in values if math.isfinite(value))
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(alpha=0.22)
        if metric == "success_rate":
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
            upper = max(0.01, max(finite_values, default=0.0) * 1.07)
            ax.set_ylim(-0.03 * upper, upper)
    for ax in axes[-1]:
        ax.set_xlabel("Training transitions (thousands)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", fontsize=9, ncols=len(runs), frameon=False)
    fig.savefig(output, dpi=155)
    plt.close(fig)


def _cells(*values) -> list[str]:
    return [escaped(fmt(value)) for value in values]


def _stop_summary(final: dict) -> str:
    parts = []
    for index, stop in enumerate(final["stops"]):
        region = REGION_LABELS.get(stop["region"], stop["region"])
        state = "再発進" if stop["restarted"] else "再発進せず"
        if index == 2:
            parts.append(f"ほか{len(final['stops']) - 2}件")
            break
        parts.append(f"{region} {stop['duration_s']:.1f}秒・{state}")
    return " / ".join(parts) if parts else "なし"


def _final_table(runs: list[Run]) -> str:
    columns = (
        "条件", *MILESTONES.values(), "終了理由", "車線逸脱", "逸脱前進捗 [m]",
        "最大前進 [m]", "停止", "衝突フラグ", "総報酬",
    )
    return table(columns, [
        _cells(
            run.spec.title, *("達成" if run.final[key] else "—" for key in MILESTONES),
            _reason_name(run.final["termination_reason"]), run.final["lane_departure"],
            run.final["in_lane_progress_m"], run.final["maximum_route_progress_m"], _stop_summary(run.final),
            run.final["crash"], run.final["total_reward"],
        )
        for run in runs
    ])


def _reward_table(runs: list[Run]) -> str:
    return table(("条件", "進捗", "速度", "必要横加速度", "予測誤差", "終端", "総報酬"), [
        _cells(run.spec.title, *(run.final[f"reward_{term}"] for term in REWARD_TERMS if term != "total"),
               run.final["total_reward"])
        for run in runs
    ])


def _pair_table(runs: list[Run]) -> str:
    by_trial = {run.spec.trial: run for run in runs[2:4]}
    pairs = [(runs[0], runs[2]), (runs[1], runs[3]), (by_trial[runs[-1].spec.trial], runs[-1])]
    headers = ("比較", "対照", "変更後", "発進後の逸脱前進捗 [m]", "最大前進 [m]", "終了理由", "ゴール")
    labels = ("Dで幅を拡大", "Aで幅を拡大", "採用条件に5点追加")
    return table(headers, [
        _cells(
            label, before.spec.title, after.spec.title,
            f"{before.final['in_lane_progress_m']:.2f} → {after.final['in_lane_progress_m']:.2f}",
            f"{before.final['maximum_route_progress_m']:.2f} → {after.final['maximum_route_progress_m']:.2f}",
            f"{_reason_name(before.final['termination_reason'])} → {_reason_name(after.final['termination_reason'])}",
            f"{'達成' if before.final['success'] else '未達'} → {'達成' if after.final['success'] else '未達'}",
        )
        for label, (before, after) in zip(labels, pairs, strict=True)
    ])


def _evaluation_counts(episodes) -> tuple[int, int, int, int, int]:
    observations = list(episodes)
    return (
        sum(row["turn_entered"] for row in observations),
        sum(row["turn_pass"] for row in observations),
        sum(row["success"] for row in observations),
        sum(row["termination_reason"] == "out_of_road" for row in observations),
        sum(row["termination_reason"] == "max_step_truncation" for row in observations),
    )


def _checkpoint_table(runs: list[Run]) -> str:
    def max_progress(run: Run, metric: str) -> str:
        step = max(CHECKPOINTS, key=lambda step: run.metrics[step][metric])
        return f"{run.metrics[step][metric]:.2f} m（{step:,}遷移）"

    rows = [
        _cells(
            run.spec.title, len(run.metrics), *_evaluation_counts(run.metrics.values()),
            max_progress(run, "maximum_route_progress_m"), max_progress(run, "in_lane_progress_m"),
        )
        for run in runs
    ]
    counts = _evaluation_counts(row for run in runs if run.spec.width == 256 for row in run.metrics.values())
    count = sum(len(run.metrics) for run in runs if run.spec.width == 256)
    entry, passed, goals, departed, timed_out = counts
    summary = (
        f"第7回の3条件では、途中・最終の決定論的評価{count}走行で旋回進入{entry}件、通過{passed}件、"
        f"ゴール{goals}件。道路逸脱で終了したのは{departed}件、時間切れは{timed_out}件でした。"
    )
    return (
        f'<p class="summary">{escaped(summary)}</p>'
        + table(
            ("条件", "評価数", "旋回進入", "旋回通過", "ゴール", "道路逸脱で終了", "時間切れ",
             "最大前進と学習時点", "車線逸脱前の最大前進と学習時点"), rows,
        )
        + paragraph(
            "各条件で学習seed 0のモデルを途中18時点と最終で各1走行評価しました。"
            "この集計は、単一の学習seedの中で時点による変化を示します。"
            "逸脱前進捗は最終評価・選定と同じ定義です。同距離が複数なら最初の学習時点を表示します。",
            note=True,
        )
    )


def _selection_html(selection: dict, directory: Path) -> str:
    def columns(trial, logged):
        final = " / ".join(map(str, logged["final_milestones"]))
        recent = " / ".join(map(str, logged["recent_milestone_counts"]))
        return _cells(
            f"試験{trial}", final, recent, logged["final_in_lane_progress_m"],
            logged["recent_median_in_lane_progress_m"], logged["final_restart_after_stop"],
        )
    return (
        f'<p class="summary">段階3は試験{selection["selected_trial"]}。{escaped(selection["reason"])}</p>'
        + paragraph(selection["rule"], note=True)
        + table(
            ("条件", "最終達成", "直前3達成回数", "最終逸脱前進捗 [m]", "直前3中央値 [m]", "再発進"),
            [columns(trial, values) for trial, values in selection["candidates"].items()],
        )
        + paragraph("達成列の順序は厳密成功・ゴール・通過・進入です。")
        + _asset(directory, directory.parent / "selection.json", "選定記録と比較モデルのSHA-256")
    )


def _point_table(run: Run) -> str:
    all_valid = [0] * len(POINT_DISTANCES_M)
    all_clipped = [0] * len(POINT_DISTANCES_M)
    sample_count = sum(values["point_samples"] for values in run.metrics.values())
    for values in run.metrics.values():
        for index in range(len(POINT_DISTANCES_M)):
            all_valid[index] += values["point_valid_counts"][index]
            all_clipped[index] += values["point_clipped_counts"][index]
    final = run.final
    per_point = zip(POINT_DISTANCES_M, final["point_valid_counts"], final["point_clipped_counts"],
                    all_valid, all_clipped, strict=True)
    return paragraph(
        "経路弧長 5・25・50・75・100 m。"
        "車体基準の前・左を共通±100 mで0〜1に写し、各点に有効フラグを付けた15成分を連結。"
        "表にはリセット姿勢も含む。"
    ) + table(("先読み距離", "有効／最終全姿勢", "クリップ／最終有効", "有効／全19走行", "クリップ／全19走行の有効点"), [
        _cells(
            f"{distance} m", f"{valid}/{final['point_samples']}", f"{clipped}/{valid}",
            f"{total_valid:,}/{sample_count:,}", f"{total_clipped:,}/{total_valid:,}",
        )
        for distance, valid, clipped, total_valid, total_clipped in per_point
    ])


def _observation_verification(directory: Path) -> str:
    path = directory.parent / "observation_verification.json"
    if not path.is_file():
        return ""
    evidence = read_json(path)
    compatibility = evidence["compatibility"]
    replays = compatibility["replays"]
    telemetry = evidence["telemetry_matches_float32_observation"]
    content = ""
    if len(replays) == 2 and all(replay["matched"] for replay in replays):
        steps = sum(replay["steps"] for replay in replays)
        before = compatibility["modes"]["legacy"]["observation_dim"]
        after = compatibility["modes"]["augmented"]["observation_dim"]
        content += paragraph(
            f"保存済みA・Dの操作列を{steps}ステップ再生し、{after}次元に増やしても既存の先頭{before}成分は"
            "ビット単位で一致しました。軌跡、5項の報酬、終了フラグも一致しました。"
        )
    if telemetry["matched"]:
        content += paragraph(
            f"追加15成分のログは、再生{telemetry['replay_steps']}ステップと"
            f"{telemetry['reset_states']}リセットで方策入力のfloat32値と一致しました。",
            note=True,
        )
    return content + _asset(directory, path, "固定操作・経路形状の検証記録")


def _media(run: Run, directory: Path, replay: str) -> str:
    result = run.final_result
    gif = run.root / result["gif"]
    links = [
        _asset(directory, gif, "GIF"),
        _asset(directory, run.root / result["trajectory_plot"], "軌跡"),
        _asset(directory, run.root / result["timeseries_plot"], "時系列"),
        _asset(directory, run.root / "evaluation" / CASE / "result.json", "評価JSON"),
        _asset(directory, run.root / result["step_trace"], "ステップ記録"),
        _asset(directory, run.root / MODEL / "ppo_updates.csv", "PPO更新CSV"),
        _asset(directory, run.root / MODEL / "effective_config.json", "実効設定"),
        _asset(directory, run.root / MODEL / "final.zip", "最終モデル"),
        _asset(directory, run.root / MODEL / "training_summary.json", "学習概要"),
        _asset(directory, run.root / "input_profile.toml", "実行TOML"),
    ]
    evidence = (directory.parent / "baseline_replay.json" if run.spec.width == 64
                else run.root / "report/replay_check.csv")
    if evidence.is_file():
        links.append(_asset(directory, evidence, "再走行照合"))
    title = escaped(run.spec.title)
    url = _url(gif, directory)
    return (
        f'<figure><figcaption><strong>{title}</strong></figcaption>'
        f'<a href="{url}"><img src="{url}" loading="lazy" alt="{title}の最終走行"></a>'
        f'<p class="media-links">{"".join(links)}</p>{paragraph(replay, note=True)}</figure>'
    )


def _write_report(output: Path, runs: list[Run], selection: dict) -> Path:
    directory = output / "report"
    directory.mkdir(parents=True, exist_ok=True)
    evidence = read_json(output / "baseline_replay.json")
    replay = {run.spec.key: _replay_result(run, evidence) for run in runs}
    write_csv(directory / "comparison.csv", _comparison_rows(runs, directory, replay), ("variant", "trial"))
    write_csv(directory / "checkpoints.csv", [
        {
            "variant": run.spec.key, "transitions": steps, "strict_success": values["strict_success"],
            "success": values["success"], "turn_pass": values["turn_pass"], "turn_entered": values["turn_entered"],
            "in_lane_progress_m": values["in_lane_progress_m"], "maximum_route_progress_m": values["maximum_route_progress_m"],
            "termination_reason": values["termination_reason"], "stopped_until_timeout": values["stopped_until_timeout"],
            "total_reward": values["total_reward"], "model_sha256": run.results[steps]["model_sha256"],
        }
        for steps in CHECKPOINTS for run in runs for values in (run.metrics[steps],)
    ], ("variant", "transitions"))
    _chart(runs, directory / "learning.png")
    geometry = read_json(runs[0].root / "geometry/SXS_1.json")
    scene_description = (
        "SXS右折、道路seed 1、初速30 km/h、学習seed 0、決定論的評価seed 0。"
        f"発進から旋回入口まで{geometry['distance_to_turn_m']:.2f} m。"
        "各条件を単一の学習seedで、32,768遷移間隔の18時点と最終622,592遷移で各1走行評価しました。"
    )
    chart = (
        '<figure><a href="learning.png"><img src="learning.png" alt="同一遷移数の進捗・学習報酬・ゴール率"></a>'
        '<figcaption>上段は決定論的評価、下段は学習中に完了したエピソードの集計です。</figcaption></figure>'
    )
    parameters = table(("条件", "観測数", "学習時間 [秒]", "勾配更新", "バッチ", "エポック", "初回→最終学習率"), [
        _cells(
            run.spec.title, run.spec.input_size, round(run.summary["elapsed_seconds"], 1),
            run.summary["gradient_updates"], run.config["ppo"]["batch_size"], run.config["ppo"]["n_epochs"],
            f"{float(run.updates[0]['learning_rate']):g} → {float(run.updates[-1]['learning_rate']):g}",
        )
        for run in runs
    ])
    width_times = {
        (run.spec.trial, run.spec.width): run.summary["elapsed_seconds"]
        for run in runs if not run.spec.points
    }
    ratio_d = width_times["D", 256] / width_times["D", 64]
    ratio_a = width_times["A", 256] / width_times["A", 64]
    with_points = runs[-1]
    ratio_points = with_points.summary["elapsed_seconds"] / width_times[with_points.spec.trial, 256]
    parameters += paragraph(
        f"従来262入力・同じ遷移数で、256幅の学習時間は64幅に対してDが{ratio_d:.2f}倍、"
        f"Aが{ratio_a:.2f}倍でした。64幅には第6回の保存時間を使用し、実行機材の影響は未分離です。"
        f"今回の同一PCで5点を加えた場合、学習時間は同じ試験の256幅・従来入力の{ratio_points:.2f}倍でした。"
        "いずれも評価・GIF作成時間を除きます。", note=True,
    )
    criteria = paragraph(
        "厳密成功は旋回区間を通過し、指定車線を維持し、発進位置以外で持続停止せずにゴールへ到達した走行です。"
        f"持続停止は同一区画で{STOP_SPEED_KMH:g} km/h未満が{STOP_SECONDS:g}秒以上続いた場合です。"
        "逸脱前進捗は初回の指定車線逸脱ステップの直前までの最大値です。",
        note=True,
    )
    new_runs = [run.final for run in runs if run.spec.width == 256]
    result_note = (
        f"第7回の最終3走行で、旋回進入は{sum(value['turn_entered'] for value in new_runs)}件、"
        f"通過は{sum(value['turn_pass'] for value in new_runs)}件、ゴールは{sum(value['success'] for value in new_runs)}件。"
    )
    contents = (
        section("results", "最終評価", f'<p class="summary">{escaped(result_note)}</p>'
                + _final_table(runs) + criteria + _pair_table(runs))
        + section("checkpoints", "全チェックポイントの決定論的評価", _checkpoint_table(runs))
        + section("selection", "段階3の選定", _selection_html(selection, directory))
        + section("learning", "学習曲線と設定", chart + parameters)
        + section("rewards", "最終走行の報酬内訳", _reward_table(runs))
        + section("points", "追加5点の有効率とクリップ", _point_table(runs[-1]) + _observation_verification(directory))
        + section("films", "最終走行のGIFとログ", '<div class="round7-media">' + "".join(
            _media(run, directory, replay[run.spec.key]) for run in runs
        ) + "</div>")
    )
    path = directory / "index.html"
    _write_text(path, f"""<!doctype html>
<html lang="ja"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第7回 MetaDrive PPO 幅と経路5点の比較</title>
<style>{CSS}
.round7-media {{display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,20rem),1fr));gap:1rem}}
.round7-media figure {{align-self:start}}
.media-links {{display:flex;flex-wrap:wrap;column-gap:.85rem;margin:.5rem 0}}
</style></head><body>
<header><h1>第7回 MetaDrive PPO 幅と経路5点の比較</h1>
{paragraph(scene_description)}
<nav aria-label="目次と保存データ">
<a href="#results">最終評価</a><a href="#checkpoints">途中・最終評価</a><a href="#selection">選定</a><a href="#learning">学習曲線</a>
<a href="#rewards">報酬</a><a href="#points">5点観測</a><a href="#films">GIF・ログ</a>
<a href="comparison.csv">最終CSV</a><a href="checkpoints.csv">全チェックポイントCSV</a>
</nav></header><main>{contents}</main></body></html>
""")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--select", action="store_true", help="record and print the trial to train with points")
    args = parser.parse_args()
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".report.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            baselines = _load_baselines(args.baseline_root.resolve())
            widths = [_load_run(output / spec.key, spec, baselines[spec.trial]) for spec in WIDTH_TRIALS]
            selection = _selection(widths)
            _save_selection(output / "selection.json", selection, select=args.select)
            selected = selection["selected_trial"]
            if args.select:
                print(selected)
            else:
                spec = Spec("03_selected_256_points", selected, 256, points=True)
                points = _load_run(output / spec.key, spec, baselines[selected])
                print(_write_report(output, [*baselines.values(), *widths, points], selection))
        except (BadZipFile, OSError, ValueError, KeyError) as error:
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
