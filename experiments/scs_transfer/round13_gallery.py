"""Build offline galleries for the Round 13 evaluations and comparisons."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass, replace
import gzip
from html import escape
import json
import math
from os import SEEK_END
from os.path import relpath
from pathlib import Path
from urllib.parse import quote

from PIL import Image

from project_paths import PROJECT_ROOT
from .round11_followup1_metrics import distance_to_entry, turn_crossing_indices


CASES = {
    "X-R-X-0-roach": "右折（X-R）",
    "X-L-X-5-roach": "左折（X-L）",
}
PREDICTION_CASE = "X-R-X-0-roach"
TERMINATION_LABELS = {
    "success": "ゴール到達",
    "wrong_lane_arrival": "指定外の車線でゴール到達",
    "out_of_road": "道路外に逸脱",
    "start_lane_departure": "出発車線から逸脱",
    "crash": "衝突",
    "crash_vehicle": "車両と衝突",
    "crash_object": "物体と衝突",
    "max_step_truncation": "時間切れ",
    "other_termination": "その他の終了",
    "unknown": "不明",
}
MISSING = "記録なし"
HISTORICAL_ROOT = (
    PROJECT_ROOT / "docs/cpu_metadrive_artifacts/round12_asymmetric_speed/fixed15_heading_asymmetric"
)
MULTI_HORIZONS = (1, 2, 3, 4, 5)
HISTORICAL_COMPARISON_WEIGHTS = (0.1, 0.3)


@dataclass(frozen=True)
class Recipe:
    lateral_accel: bool
    lambda_over: float
    horizons: tuple[float, ...]
    prediction_weight: float
    device: str
    num_envs: int
    n_steps: int
    batch_size: int
    n_epochs: int
    learning_rate: float
    learning_rate_final: float | None
    learning_rate_schedule: str

    def description(self, weights: tuple[float, ...]) -> str:
        switch = "ON" if self.lateral_accel else "OFF"
        speed_weights = "・".join(f"{weight:g}" for weight in weights)
        horizons = "・".join(f"{seconds:g}" for seconds in self.horizons)
        learning_rate = f"学習率 {self.learning_rate:f}".rstrip("0")
        if self.learning_rate_schedule == "linear_by_rollout" and self.learning_rate_final is not None:
            learning_rate += f" → {self.learning_rate_final:f}".rstrip("0") + "（線形）"
        elif self.learning_rate_schedule == "constant":
            learning_rate += "（固定）"
        return (f"横加速度報酬 {switch} ／ Roach 速度報酬の重み {speed_weights} ／ λ_over {self.lambda_over:g} ／ "
                f"{horizons} 秒先を予測（重み {self.prediction_weight:g}） ／ PPO {self.device.upper()}、"
                f"{self.num_envs} 環境 × {self.n_steps:,} ステップ、{self.batch_size} 件 × {self.n_epochs} 周、"
                f"{learning_rate}")


def _final_result_entries(root: Path, case_ids: tuple[str, ...]) -> Iterator[tuple[str, Path, dict]]:
    for path in sorted(root.rglob("result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        case_id = result.get("case_id")
        if case_id in case_ids and result.get("stage") == "comparison_x":
            yield case_id, path, result


def _final_results(root: Path, case_ids: tuple[str, ...] = tuple(CASES)) -> dict[str, tuple[Path, dict]]:
    results = {}
    for case_id, path, result in _final_result_entries(root, case_ids):
        if case_id in results:
            previous, _ = results[case_id]
            raise ValueError(f"Multiple final results for {case_id}: {previous}, {path}")
        results[case_id] = path, result

    missing = set(case_ids) - results.keys()
    if missing:
        raise ValueError(f"Missing final evaluation in {root}: {', '.join(sorted(missing))}")
    return results


def _recorded_path(path: Path, recorded: str | None, name: str) -> Path:
    if not isinstance(recorded, str) or not recorded:
        raise ValueError(f"{path}: missing {name} path")
    relative = Path(recorded)
    if not relative.name or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{path}: invalid {name} path {recorded!r}")
    return relative


def _find_artifact(root: Path, path: Path, relative: Path, name: str, *, sibling: bool = False) -> Path:
    candidates = {parent / relative for parent in path.parents if parent.is_relative_to(root)}
    if sibling:
        candidates.add(path.with_name(relative.name))
    found = sorted(candidate for candidate in candidates if candidate.is_file())
    if len(found) != 1:
        details = ", ".join(str(candidate) for candidate in found) or str(relative)
        error = ValueError if found else FileNotFoundError
        raise error(f"{path}: expected one {name}, found {len(found)} ({details})")
    return found[0]


def _evaluation_gif(root: Path, path: Path, result: dict) -> Path:
    relative = _recorded_path(path, result.get("gif"), "GIF")
    if relative.suffix.lower() != ".gif":
        raise ValueError(f"{path}: invalid GIF path {relative}")

    # The evaluator records a path relative to its run root and keeps the GIF beside result.json.
    gif = _find_artifact(root, path, relative, "GIF", sibling=True)
    with gif.open("rb") as stream:
        stream.seek(-1, SEEK_END)
        if stream.read(1) != b";":
            raise ValueError(f"{gif}: missing GIF trailer")
        stream.seek(0)
        with Image.open(stream) as image:
            if image.format != "GIF" or not image.is_animated:
                raise ValueError(f"{gif}: expected an animated GIF")
            image.load()
    return gif


def _speed_settings(
    root: Path, results: dict[str, tuple[Path, dict]], *, allowed_trials: set[str | None] | None = None,
) -> tuple[float, dict[str, Path]]:
    weights = {}
    configurations = {}
    for case_id, (path, result) in results.items():
        checkpoint = _recorded_path(path, result.get("checkpoint"), "checkpoint")
        relative = checkpoint.with_name("effective_config.json")
        configuration = _find_artifact(root, path, relative, "effective configuration")
        saved = json.loads(configuration.read_text(encoding="utf-8"))
        if allowed_trials is not None and saved.get("trial") not in allowed_trials:
            raise ValueError(f"{configuration}: unexpected trial {saved.get('trial')!r}")
        environment = saved.get("environment", {})
        direction = result.get("experiment_id")
        source = environment.get("source", {}).get("sha256")
        mode = environment.get("speed_reward_mode")
        if (
            direction is None
            or saved.get("condition", {}).get("id") != direction
            or source is None
            or source != result.get("profile_sha256")
            or mode not in {"roach", "roach_asymmetric"}
            or mode != result.get("speed_reward_mode")
        ):
            raise ValueError(f"{configuration}: Roach settings do not match the evaluation at {path}")
        weight = environment.get("host", {}).get("speed_reward")
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
            raise ValueError(f"{configuration}: invalid Roach speed reward weight {weight!r}")
        if "speed_reward_weight" in result and weight != result["speed_reward_weight"]:
            raise ValueError(f"{configuration}: Roach speed reward weight differs from {path}")
        weights[case_id] = weight
        configurations[case_id] = configuration

    distinct_weights = set(weights.values())
    if len(distinct_weights) != 1:
        raise ValueError(f"{root}: Roach speed reward weights differ by direction: {weights}")
    return distinct_weights.pop(), configurations


def _recipe(configurations: dict[str, Path], results: dict[str, tuple[Path, dict]]) -> Recipe:
    recipes = set()
    for case_id, path in configurations.items():
        saved = json.loads(path.read_text(encoding="utf-8"))
        environment = saved["environment"]
        lookahead = environment["lookahead"]
        ppo = saved["ppo"]
        _, result = results[case_id]
        lambda_over = environment["speed_reward_lambda_over"]
        if (environment["speed_reward_mode"] != "roach_asymmetric"
                or lambda_over != result.get("speed_reward_lambda_over")
                or not lookahead["prediction_reward_enabled"]):
            raise ValueError(f"{path}: expected the recorded asymmetric speed and prediction rewards")
        recipes.add(Recipe(
            lookahead["lateral_accel_reward_enabled"], lambda_over,
            tuple(lookahead.get("lookahead_times_s", [lookahead["lookahead_time_s"]])),
            lookahead["prediction_reward_weight"], ppo["device"], ppo["num_envs"], ppo["n_steps"],
            ppo["batch_size"], ppo["n_epochs"], ppo["learning_rate"], ppo.get("learning_rate_final"),
            ppo["learning_rate_schedule"],
        ))
    if len(recipes) != 1:
        raise ValueError("The comparison settings differ between the right and left evaluations")
    return recipes.pop()


def _yes_no(value: bool | None, yes: str, no: str) -> str:
    if value is True:
        return yes
    if value is False:
        return no
    return MISSING


def _speed(value: float | None) -> str:
    return f"{value:.2f} km/h" if value is not None else MISSING


def _step_trace(root: Path, path: Path, result: dict) -> list[dict]:
    recorded = result.get("step_trace")
    if not recorded:
        return []
    relative = _recorded_path(path, recorded, "step trace")
    try:
        trace = _find_artifact(root, path, relative, "step trace", sibling=True)
    except FileNotFoundError:
        return []
    with gzip.open(trace, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _entry_speeds(root: Path, path: Path, result: dict, episode: dict) -> tuple[str, str]:
    not_entered = ("未進入", "未進入")
    if rows := _step_trace(root, path, result):
        entry_index, _ = turn_crossing_indices(rows)
        if entry_index is None:
            return not_entered
        entry = rows[entry_index]
        desired_mps = (entry.get("speed_reward_details") or {}).get("desired_speed_mps")
        target = desired_mps * 3.6 if desired_mps is not None else None
        return _speed(entry.get("speed_kmh")), _speed(target)

    actual = episode.get("turn_enter_speed_kmh")
    if actual is None and "turn_enter_speed_kmh" in episode:
        return not_entered
    return _speed(actual), MISSING


def _url(output_dir: Path, path: Path) -> str:
    return quote(Path(relpath(path, output_dir)).as_posix())


def _figure(
    root: Path, output_dir: Path, label: str, path: Path, result: dict, *,
    condition: str | None = None, configuration: Path | None = None, heading_level: int = 2,
    show_lateral_reward: bool = False,
    extra_metrics: tuple[tuple[str, str], ...] = (),
) -> str:
    episodes = result.get("episodes", [])
    if result.get("status") != "success" or len(episodes) != 1:
        raise ValueError(f"{path}: expected one completed evaluation episode")
    episode, = episodes
    gif = _evaluation_gif(root, path, result)
    gif_url = _url(output_dir, gif)
    result_url = _url(output_dir, path)

    reason = episode.get("termination_reason")
    arrival = _yes_no(episode.get("success"), "到達", "未到達")
    if reason == "wrong_lane_arrival":
        arrival = "指定外の車線で到達"
    lane_ratio = episode.get("time_in_target_lane_ratio")
    seconds = episode.get("episode_time_s")
    entry_speed, target_speed = _entry_speeds(root, path, result, episode)
    metrics = (
        ("ゴール到達", arrival),
        ("車体中心が指定車線内にあった時間の割合", f"{lane_ratio:.1%}" if lane_ratio is not None else MISSING),
        ("車体中心の指定車線逸脱", _yes_no(episode.get("lane_departure"), "あり", "なし")),
        ("旋回進入時の実車速", entry_speed),
        ("同時点の目標速度", target_speed),
        ("走行時間", f"{seconds:.2f} 秒" if seconds is not None else MISSING),
        ("終了理由", TERMINATION_LABELS.get(reason, reason or MISSING)),
    )
    if show_lateral_reward:
        reward = episode.get("reward_lateral_accel")
        value = f"{reward:.2f} 点" if reward is not None else MISSING
        metrics += (("横加速度報酬の合計", value),)
    metrics += extra_metrics
    rows = "\n".join(f"<div><dt>{name}</dt><dd>{escape(value)}</dd></div>" for name, value in metrics)
    heading = f"<h{heading_level}>{escape(condition or label)}</h{heading_level}>"
    alt = f"{label}、{condition}の評価走行GIF" if condition else f"{label}の評価走行GIF"
    config_link = f' <a href="{_url(output_dir, configuration)}">学習設定（JSON）</a>' if configuration else ""
    return f"""<article>
{heading}
<a href="{gif_url}"><img src="{gif_url}" alt="{escape(alt)}"></a>
<dl>{rows}</dl>
<p><a href="{result_url}">評価結果（JSON）</a>{config_link}</p>
</article>"""


def _comparison(
    root: Path, results: dict[str, tuple[Path, dict]], comparison_root: Path, output_dir: Path, *,
    group_label: str | None = None, allowed_trials: set[str | None] | None = None,
) -> tuple[str, tuple[float, float], Recipe | None]:
    comparison_results = _final_results(comparison_root)
    weight, configs = _speed_settings(root, results, allowed_trials=allowed_trials)
    other_weight, other_configs = _speed_settings(comparison_root, comparison_results, allowed_trials=allowed_trials)
    if weight == other_weight:
        raise ValueError(f"Both runs use the same Roach speed reward weight ({weight})")
    recipe = None
    if group_label and (weight, other_weight) == HISTORICAL_COMPARISON_WEIGHTS:
        recipe = _recipe(configs, results)
        if (recipe != _recipe(other_configs, comparison_results)
                or (recipe.lateral_accel, recipe.lambda_over, recipe.horizons, recipe.prediction_weight)
                != (False, 0.5, MULTI_HORIZONS, 0.05)):
            raise ValueError(f"{root}: expected matching Round 13 lateral-OFF settings")

    groups = []
    direction_level = 3 if group_label else 2
    for case_id, label in CASES.items():
        initial = _figure(root, output_dir, label, *results[case_id], condition=f"重み {weight}",
                          configuration=configs[case_id], heading_level=direction_level + 1,
                          show_lateral_reward=recipe is not None)
        followup = _figure(comparison_root, output_dir, label, *comparison_results[case_id],
                           condition=f"重み {other_weight}", configuration=other_configs[case_id],
                           heading_level=direction_level + 1, show_lateral_reward=recipe is not None)
        groups.append(f'<section class="direction"><h{direction_level}>{label}</h{direction_level}>\n'
                      f'<div class="pair">\n{initial}\n{followup}\n</div>\n</section>')
    content = "\n".join(groups)
    if group_label:
        settings = f"<p>{escape(recipe.description((weight, other_weight)))}</p>\n" if recipe is not None else ""
        content = f'<section class="trial"><h2>{escape(group_label)}</h2>\n{settings}{content}\n</section>'
    return content, (weight, other_weight), recipe


def _historical_reference(
    root: Path, output_dir: Path, title: str, horizons: tuple[float, ...], prediction_weight: float,
) -> tuple[str, dict[str, tuple[Path, dict]], Recipe]:
    results = _final_results(root)
    weight, configurations = _speed_settings(root, results, allowed_trials={"D"})
    recipe = _recipe(configurations, results)
    if (weight, recipe.lateral_accel, recipe.lambda_over, recipe.horizons, recipe.prediction_weight) != (
        0.1, True, 1.0, horizons, prediction_weight,
    ):
        raise ValueError(f"{root}: settings differ from the historical lateral-ON recipe")
    figures = "\n".join(
        _figure(root, output_dir, label, *results[case_id], configuration=configurations[case_id],
                heading_level=3, show_lateral_reward=True)
        for case_id, label in CASES.items()
    )
    settings = escape(recipe.description((weight,)))
    return (f'<section class="trial"><h2>{escape(title)}</h2>\n<p>{settings}</p>\n'
            f'<div class="pair">\n{figures}\n</div>\n</section>'), results, recipe


def _same_trajectories(
    past_root: Path, past: dict[str, tuple[Path, dict]], current_root: Path, current: dict[str, tuple[Path, dict]],
) -> bool:
    fields = ("step", "x_m", "y_m", "speed_kmh", "in_target_lane", "requested_action")
    for case in CASES:
        before = _step_trace(past_root, *past[case])
        after = _step_trace(current_root, *current[case])
        if (not before or len(before) != len(after)
                or any(left[key] != right[key] for left, right in zip(before, after) for key in fields)):
            return False
    return True


def _comparison_notes(output_dir: Path, same_trajectories: bool) -> str:
    company_record = _url(output_dir, PROJECT_ROOT / "docs/X字交差点の右左折学習.md")
    observed = ""
    if same_trajectories:
        observed = ("<p>主参照とRound 13試験Dの重み0.1では、左右とも全ステップで位置、車速、操作、"
                    "車体中心の車線内外が一致した。</p>\n")
    return ("<p>主参照とRound 13試験Dの重み0.1では、PPO設定と1〜5秒先の予測をそろえた。"
            "横加速度報酬のON／OFFに加え、目標速度を超えた場合の追加減点係数（λ_over）も1.0から0.5に変えた。"
            "1秒先の参照では、予測時間と予測報酬の重みも異なる。</p>\n"
            f"{observed}"
            "<p>手元の記録では、横加速度報酬ONでλ_overが0.5の対応条件と、ONで速度報酬の重みが0.3の走行は確認できない。"
            f'会社PCのbaseで左右とも到達した条件は<a href="{company_record}">右左折学習の記録</a>に掲載している。'
            "当時のGIFと横加速度報酬のON／OFFは手元の資料から確認できない。</p>")


@dataclass(frozen=True)
class RightTurnRun:
    path: Path
    result: dict
    configuration: Path
    settings: dict
    trace: list[dict]


def _right_turn_run(
    root: Path, path: Path, result: dict, prediction_weight: float, *, expected_seed: int | None = None,
) -> RightTurnRun:
    results = {PREDICTION_CASE: (path, result)}
    speed_weight, configs = _speed_settings(root, results, allowed_trials={None})
    configuration = configs[PREDICTION_CASE]
    saved = json.loads(configuration.read_text(encoding="utf-8"))
    environment = saved["environment"]
    lookahead = environment["lookahead"]
    ppo = saved["ppo"]
    seed = ppo.get("rl_seed")
    if (saved.get("experiment_round") != 13 or saved.get("base_recipe") != "round12_followup20/photo15"
            or saved.get("smoke") is not False or speed_weight != 0.1
            or type(seed) is not int or seed < 0 or ppo.get("ppo_seed_argument") != seed
            or (expected_seed is not None and seed != expected_seed) or result.get("rl_seed", seed) != seed
            or ppo["device"].split(":")[0] != "cuda" or environment["observation_space"]["shape"] != [322]
            or environment["speed_reward_mode"] != "roach_asymmetric"
            or environment.get("speed_reward_lambda_over") != 0.5
            or lookahead.get("lateral_accel_reward_enabled") is not False
            or lookahead.get("prediction_reward_enabled") is not True
            or lookahead.get("prediction_reward_weight") != prediction_weight):
        raise ValueError(f"{configuration}: expected the fixed Round 13 base setup with prediction weight {prediction_weight}")
    if (result.get("evaluation_seed") != 0 or result.get("map_seed") != 0
            or result.get("deterministic") is not True or result.get("evaluation_episodes") != 1
            or result.get("speed_reward_lambda_over") != environment["speed_reward_lambda_over"]
            or result.get("evaluation_initial_speed_kmh") != environment["spawn_speed_kmh"]
            or len(result.get("initial_observation", [])) != 322):
        raise ValueError(f"{path}: expected the deterministic X-R evaluation with its saved settings")
    trace = _step_trace(root, path, result)
    episodes = result.get("episodes", [])
    if (len(episodes) != 1 or len(trace) != episodes[0]["episode_length"] + 1 or not trace
            or any(row["step"] != index for index, row in enumerate(trace))
            or trace[0]["in_target_lane"] is not True):
        raise ValueError(f"{path}: expected a complete step trace beginning inside the target lane")
    return RightTurnRun(path, result, configuration, saved, trace)


def _prediction_run(root: Path, prediction_weight: float) -> RightTurnRun:
    path, result = _final_results(root, (PREDICTION_CASE,))[PREDICTION_CASE]
    return _right_turn_run(root, path, result, prediction_weight, expected_seed=0)


def _prediction_setup(saved: dict, *, compare_center: bool = False) -> dict:
    fields = ("base_recipe", "condition", "evaluation", "experiment_round", "ppo",
              "requested_total_timesteps", "smoke", "transfer", "versions")
    environment = dict(saved["environment"])
    environment["source"] = {key: value for key, value in environment["source"].items() if key not in {"path", "sha256"}}
    environment["lookahead"] = {key: value for key, value in environment["lookahead"].items()
                                if key != "prediction_reward_weight"}
    if compare_center:
        environment.pop("start_lane_center_coef", None)
        environment["host"] = {key: value for key, value in environment["host"].items()
                               if key != "start_lane_center_coef"}
    return {**{key: saved[key] for key in fields}, "environment": environment}


def _departure_metrics(trace: list[dict]) -> tuple[tuple[str, str], ...]:
    departure = next((row for row in trace[1:] if row["in_target_lane"] is False), None)
    time = location = speed = "逸脱なし"
    if departure is not None:
        time = f"{departure['time_s']:.2f} 秒"
        distance = distance_to_entry(departure)
        if distance > 0:
            location = f"旋回入口の {distance:.2f} m 手前"
        elif distance < 0:
            location = f"旋回入口から {-distance:.2f} m 先"
        else:
            location = "旋回入口"
        speed = _speed(departure["speed_kmh"])
    return (
        ("車体中心の初回逸脱時刻", time),
        ("車体中心の初回逸脱位置", location),
        ("初回逸脱時の実車速", speed),
    )


def _prediction_metrics(trace: list[dict]) -> tuple[tuple[str, str], ...]:
    _, exit_index = turn_crossing_indices(trace)
    return (("旋回出口の通過", "通過" if exit_index is not None else "未通過"), *_departure_metrics(trace))


def _require_matched_right_turn_runs(base: RightTurnRun, other: RightTurnRun, *, compare_center: bool = False) -> None:
    initial = _prediction_setup(base.settings, compare_center=compare_center)
    changed = _prediction_setup(other.settings, compare_center=compare_center)
    different = [key for key in initial if initial[key] != changed[key]]
    changed_term = "lane-center coefficient" if compare_center else "prediction weight"
    if different:
        raise ValueError(f"Comparison settings differ outside the {changed_term}: {', '.join(different)}")
    evaluation_fields = ("control_dt_s", "physics_dt_s", "initial_observation", "target_lane_number", "x_timesteps",
                         "vec_observation_normalization", "vec_reward_normalization")
    different = [key for key in evaluation_fields if base.result[key] != other.result[key]]
    if different:
        raise ValueError(f"Comparison evaluation settings differ: {', '.join(different)}")


def _prediction_comparison(root: Path, other_root: Path) -> str:
    base = _prediction_run(root, 0.05)
    other = _prediction_run(other_root, 0.0)
    _require_matched_right_turn_runs(base, other)
    figures = "\n".join(
        _figure(run_root, other_root, CASES[PREDICTION_CASE], run.path, run.result,
                condition=f"予測報酬の重み {weight:g}", configuration=run.configuration,
                extra_metrics=_prediction_metrics(run.trace))
        for run_root, run, weight in ((root, base, 0.05), (other_root, other, 0.0))
    )
    return ("<p>Round 13 baseの右折（X-R）で、予測位置のずれに対する報酬の重みを0.05から0に変えた。"
            "観測は322次元で、PPOの学習乱数seedと評価乱数seedは0、学習デバイスはCUDAを共通にした。"
            "横加速度報酬はOFF、Roach速度報酬の重みは0.1、速度超過の追加減点係数は0.5である。</p>\n"
            "<p>逸脱時刻は走行開始から測った。旋回入口との距離は指定経路に沿って測った。</p>\n"
            f'<div class="pair">\n{figures}\n</div>')


def _center_coefficient(run: RightTurnRun) -> float:
    environment = run.settings["environment"]
    host = environment["host"]
    value = host.get("start_lane_center_coef")
    if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
            or environment.get("start_lane_center_coef", value) != value
            or run.result.get("start_lane_center_coef", value) != value
            or host.get("start_lane_wrong_coef", 0.0) != 0):
        raise ValueError(f"{run.configuration}: missing or inconsistent center-only lane-reward settings")
    return value


def _center_runs(roots: tuple[Path, ...], *, center_enabled: bool) -> dict[int, tuple[Path, RightTurnRun]]:
    runs = {}
    for root in roots:
        for _, path, result in _final_result_entries(root, (PREDICTION_CASE,)):
            run = _right_turn_run(root, path, result, 0.0)
            seed = run.settings["ppo"]["rl_seed"]
            if seed in runs:
                _, previous = runs[seed]
                raise ValueError(f"Multiple right-turn evaluations for seed {seed}: {previous.path}, {path}")
            if (_center_coefficient(run) > 0) != center_enabled:
                raise ValueError(f"{run.configuration}: unexpected lane-center coefficient for this comparison group")
            if Path(result["checkpoint"]).name != "final.zip":
                raise ValueError(f"{path}: expected evaluation of the final checkpoint")
            runs[seed] = root, run
    if not runs:
        raise ValueError(f"Missing final right-turn evaluations in {', '.join(map(str, roots))}")
    return runs


def _lane_at_crossing(trace: list[dict], index: int | None, missing: str) -> str:
    if index is None:
        return missing
    row = trace[index]
    if row["in_target_lane"] is False:
        location = "指定車線外"
    elif row["in_target_lane"] is True:
        earlier = [step["in_target_lane"] for step in trace[:index]]
        if any(value is False for value in earlier):
            location = "指定車線内、それ以前に逸脱あり"
        elif all(value is True for value in earlier):
            location = "指定車線を維持"
        else:
            location = "指定車線内、途中の判定に欠測あり"
    else:
        location = "指定車線内外の記録なし"
    return f"{location}（{row['time_s']:.2f} 秒）"


def _center_reward(run: RightTurnRun) -> str:
    key = "reward_start_lane_center"
    total = run.result["episodes"][0].get(key)
    steps = [row.get(key) for row in run.trace[1:]]
    if steps and all(type(value) in (int, float) for value in steps):
        measured = math.fsum(steps)
        if total is not None and not math.isclose(total, measured, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"{run.path}: lane-center reward total differs from the step trace")
        total = measured
    if total is None and _center_coefficient(run) == 0:
        total = 0.0
    return f"{total:.3f} 点" if total is not None else MISSING


def _center_metrics(run: RightTurnRun) -> tuple[tuple[str, str], ...]:
    trace = run.trace
    entry, exit_ = turn_crossing_indices(trace)
    return (
        ("指定車線内での右折進入", _lane_at_crossing(trace, entry, "未進入")),
        ("指定車線内での右折退出", _lane_at_crossing(trace, exit_, "未退出")),
        *_departure_metrics(trace),
        ("指定車線中央からのずれに対する報酬の合計", _center_reward(run)),
    )


def _center_comparison(root: Path, control_roots: tuple[Path, ...]) -> str:
    treatments = _center_runs((root,), center_enabled=True)
    controls = _center_runs(control_roots, center_enabled=False)
    missing = treatments.keys() - controls.keys()
    if missing:
        raise ValueError(f"Missing matching controls for seeds: {', '.join(map(str, sorted(missing)))}")

    sections = []
    for seed in sorted(treatments):
        control_root, control = controls[seed]
        treatment_root, treatment = treatments[seed]
        _require_matched_right_turn_runs(control, treatment, compare_center=True)
        base_figure = _figure(control_root, root, CASES[PREDICTION_CASE], control.path, control.result,
                              condition="対照（中央報酬の係数 0）", configuration=control.configuration,
                              heading_level=3, extra_metrics=_center_metrics(control))
        coefficient = _center_coefficient(treatment)
        center_figure = _figure(treatment_root, root, CASES[PREDICTION_CASE], treatment.path, treatment.result,
                                condition=f"中央報酬の追加（係数 {coefficient:g}）", configuration=treatment.configuration,
                                heading_level=3, extra_metrics=_center_metrics(treatment))
        sections.append(f'<section class="trial"><h2>学習乱数seed {seed}</h2>\n<div class="pair">\n'
                        f"{base_figure}\n{center_figure}\n</div>\n</section>")
    return ("<p>X字交差点の右折で、同じ学習乱数seedの対照と、指定車線の中央に寄せる報酬を追加した条件を比べる。"
            "両条件で予測報酬の重みは0、横加速度報酬はOFF、Roach速度報酬の重みは0.1である。</p>\n"
            "<p>進入・退出時の指定車線内外は車体中心で判定した。"
            "逸脱時刻は走行開始から、旋回入口との距離は指定経路に沿って測った。</p>\n"
            + "\n".join(sections))


def write_gallery(
    root: Path, comparison_root: Path | None = None, *,
    trial_d_root: Path | None = None, trial_d_comparison_root: Path | None = None,
    historical_root: Path = HISTORICAL_ROOT,
    prediction_off_root: Path | None = None,
    center_control_roots: tuple[Path, ...] = (),
) -> Path:
    root = root.resolve()
    speed_comparison = comparison_root is not None or trial_d_root is not None or trial_d_comparison_root is not None
    if center_control_roots:
        if speed_comparison or prediction_off_root is not None:
            raise ValueError("--center-control-root cannot be combined with other comparison options")
        content = _center_comparison(root, tuple(control.resolve() for control in center_control_roots))
        return _write_page(root / "round13_center_comparison_gifs.html", "Round 13｜車線中央の報酬と右折", content)

    if prediction_off_root is not None:
        if speed_comparison:
            raise ValueError("--prediction-off-root cannot be combined with speed comparison options")
        other_root = prediction_off_root.resolve()
        content = _prediction_comparison(root, other_root)
        return _write_page(other_root / "round13_prediction_comparison_gifs.html",
                           "Round 13｜右折の予測報酬を比較", content)

    results = _final_results(root)
    if trial_d_root is not None or trial_d_comparison_root is not None:
        if trial_d_root is None or trial_d_comparison_root is None or comparison_root is None:
            raise ValueError("Trial D requires --trial-d-root, --trial-d-comparison-root and --comparison-root")
        trial_d_root = trial_d_root.resolve()
        base, base_weights, _ = _comparison(root, results, comparison_root.resolve(), trial_d_root,
                                            group_label="Round 13 base", allowed_trials={None})
        trial_d_results = _final_results(trial_d_root)
        trial_d, trial_d_weights, trial_d_recipe = _comparison(trial_d_root, trial_d_results,
                                                               trial_d_comparison_root.resolve(), trial_d_root,
                                                               group_label="Round 13 試験D", allowed_trials={"D"})
        if base_weights != trial_d_weights:
            raise ValueError(f"Base and trial D must use the same weights in order: {base_weights}, {trial_d_weights}")
        content = f"{base}\n{trial_d}"
        title = "Round 13｜Roach 速度報酬の重み別の走行比較（base・試験D）"
        if trial_d_weights == HISTORICAL_COMPARISON_WEIGHTS:
            historical_root = historical_root.resolve()
            main_root = historical_root / "multi_1to5s_w005/D"
            main_reference, main_results, main_recipe = _historical_reference(
                main_root, trial_d_root, "主参照　Round 12 試験D（1〜5秒先）", MULTI_HORIZONS, 0.05,
            )
            earlier_reference, _, _ = _historical_reference(
                historical_root / "standard_1s/D", trial_d_root, "過去の到達例　Round 12 試験D（1秒先）", (1,), 0.6,
            )
            if trial_d_recipe != replace(main_recipe, lateral_accel=False, lambda_over=0.5):
                raise ValueError("The main historical reference and Round 13 trial D differ in other displayed settings")
            same_trajectories = _same_trajectories(main_root, main_results, trial_d_root, trial_d_results)
            notes = _comparison_notes(trial_d_root, same_trajectories)
            content = f"{notes}\n{main_reference}\n{earlier_reference}\n{content}"
            title = "Round 12・13｜横加速度報酬とRoach速度報酬の走行比較"
        output = trial_d_root / "round13_trial_d_comparison_gifs.html"
    elif comparison_root is not None:
        content, _, _ = _comparison(root, results, comparison_root.resolve(), root)
        title = "Round 13｜Roach 速度報酬の重み別の走行比較"
        output = root / "round13_speed_comparison_gifs.html"
    else:
        figures = "\n".join(_figure(root, root, label, *results[case_id]) for case_id, label in CASES.items())
        content = f'<div class="pair">\n{figures}\n</div>'
        title = "Round 13｜最終方策の走行比較"
        output = root / "round13_gifs.html"
    return _write_page(output, title, content)


def _write_page(output: Path, title: str, content: str) -> Path:
    output.write_text(
        """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>"""
        + title
        + """</title>
<style>
:root { color-scheme: light; }
body { margin: 0; background: #f3f6f5; color: #192d35; font: 16px/1.6 system-ui, sans-serif; }
main { max-width: 74rem; margin: auto; padding: clamp(1rem, 4vw, 3rem); }
h1 { margin-top: 0; font-size: clamp(1.5rem, 4vw, 2.25rem); }
h2, h3, h4 { font-size: 1.2rem; }
article h2, article h3, article h4 { margin: .8rem 1rem; }
.trial + .trial { margin-top: 2.5rem; }
.direction { margin-top: 1.6rem; }
.pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }
article { background: white; border: 1px solid #cddad8; border-radius: .5rem; }
img { display: block; width: 100%; height: auto; }
dl, article p { margin: .8rem 1rem; }
article a + a { margin-left: .8rem; }
dl div { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .5rem;
         padding: .3rem 0; border-bottom: 1px solid #e2eae9; }
dd { margin: 0; font-weight: 600; overflow-wrap: anywhere; }
a { color: #075866; text-underline-offset: .15em; }
a:focus-visible { outline: .2rem solid #bd650b; outline-offset: .15rem; }
@media (max-width: 48rem) { .pair { grid-template-columns: minmax(0, 1fr); } }
</style>
</head>
<body>
<main>
<h1>"""
        + title
        + "</h1>\n"
        + content
        + "\n</main>\n</body>\n</html>\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--comparison-root", type=Path, help="Round 13 follow-up run to compare against the first run")
    parser.add_argument("--trial-d-root", type=Path, help="Trial D run and destination for the combined gallery")
    parser.add_argument("--trial-d-comparison-root", type=Path, help="Trial D follow-up run for the combined gallery")
    parser.add_argument("--historical-root", type=Path, default=HISTORICAL_ROOT,
                        help="Root containing the archived multi_1to5s_w005/D and standard_1s/D runs")
    parser.add_argument("--prediction-off-root", type=Path,
                        help="Weight-zero run and destination for the right-turn prediction comparison")
    parser.add_argument("--center-control-root", type=Path, action="append", default=[],
                        help="Prediction-weight-zero control root for the lane-center comparison; may be repeated")
    args = parser.parse_args()
    try:
        output = write_gallery(args.output_root, args.comparison_root, trial_d_root=args.trial_d_root,
                               trial_d_comparison_root=args.trial_d_comparison_root, historical_root=args.historical_root,
                               prediction_off_root=args.prediction_off_root,
                               center_control_roots=tuple(args.center_control_root))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(output)


if __name__ == "__main__":
    main()
