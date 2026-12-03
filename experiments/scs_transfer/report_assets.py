"""Read saved SCS transfer outputs and build reproducible comparison tables and plots."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import re
import shlex
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from subprocess import run
from typing import Any
from urllib.parse import quote, urlsplit

from input_attribution.reporting import _write_text

SCS_SEEDS = (1, 5, 10, 2, 9)
SEEN_SEEDS = SCS_SEEDS[:3]
UNSEEN_SEEDS = SCS_SEEDS[3:]
SXS_IDS = tuple(f"{prefix}-{number:02d}" for prefix in ("A", "C") for number in range(1, 5))
C_IDS = SXS_IDS[4:]
MODEL_IDS = ("P", *SXS_IDS)
REWARD_TERMS = ("progress", "speed", "lateral_accel", "prediction", "terminal", "total")
METADATA_FIELDS = (
    "case_id", "stage", "experiment_id", "map", "map_seed", "classification", "checkpoint",
    "training_map", "training_map_seeds", "pretraining_map_seeds", "training_initial_speed_kmh",
    "evaluation_initial_speed_kmh", "pretrained", "scs_timesteps", "sxs_timesteps",
    "evaluation_episodes", "deterministic", "action_space_type", "gif", "timeseries_plot", "trajectory_plot",
)
NON_METRIC_FIELDS = {
    "control_dt_s", "physics_dt_s", "evaluation_seed", "elapsed_seconds", "metrics_version",
}
PPO_FIELDS = (
    "experiment_id", "stage_timesteps", "scs_timesteps", "sxs_timesteps", "rollout_updates",
    "optimizer_epochs", "elapsed_seconds", "rollout_episodes", "success_rate", "turn_stop_rate",
    "lane_maintenance_rate", "mean_episode_reward", "mean_episode_length", "value_loss",
    "explained_variance", "entropy", "approx_kl", "clip_fraction",
)
TOP_METRICS = (
    "success_rate", "turn_pass_rate", "turn_stop_rate", "lane_departure_rate",
    "time_in_target_lane_ratio", "mean_total_reward",
)
PROJECT = Path(__file__).resolve().parents[2]
PROJECT_REVISION = "2ed3c8b5a2699776b3c8f47ad74162ad686bc6bc"
PROJECT_REVISION_URL = f"https://github.com/SeigoKaji/metadrive_rl/blob/{PROJECT_REVISION}/"
METADRIVE_REVISION_URL = "https://github.com/metadriverse/metadrive/blob/85e5dadc6c7436d324348f6e3d8f8e680c06b4db/"
PROFILE_PATH = "lookahead_learning/examples/time_prediction_acceleration_lateral.toml"
AUDIT_LINK = re.compile(r"\[([^\]\n]+)\]\(([^\s)]+)\)")


def sxs_setting(experiment: str) -> tuple[int, int]:
    index = int(experiment[-1]) - 1
    return index // 2, (index % 2) * 30


def scs_classification(seed: int) -> str:
    return "seen" if seed in SEEN_SEEDS else "unseen"


def case_id(experiment: str, map_name: str, seed: int) -> str:
    return f"{experiment}-{map_name}-{seed}"


def expected_cases() -> dict[str, dict[str, Any]]:
    cases = {}
    for experiment in MODEL_IDS:
        if experiment != "P":
            seed, speed = sxs_setting(experiment)
            identifier = case_id(experiment, "SXS", seed)
            cases[identifier] = {
                "case_id": identifier, "stage": "comparison_sxs", "experiment_id": experiment,
                "map": "SXS", "map_seed": seed, "classification": "sxs",
                "training_initial_speed_kmh": speed, "evaluation_initial_speed_kmh": speed,
            }
        if experiment == "P" or experiment in C_IDS:
            for seed in SCS_SEEDS:
                identifier = case_id(experiment, "SCS", seed)
                cases[identifier] = {
                    "case_id": identifier,
                    "stage": "pretraining_scs" if experiment == "P" else "retention_scs",
                    "experiment_id": experiment, "map": "SCS", "map_seed": seed,
                    "classification": scs_classification(seed),
                    "training_initial_speed_kmh": 0 if experiment == "P" else sxs_setting(experiment)[1],
                    "evaluation_initial_speed_kmh": 0,
                }
    return cases


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as source:
        data = json.load(source)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def stored_config(root: Path) -> dict:
    for model in MODEL_IDS:
        path = root / model / "effective_config.json"
        if path.is_file():
            return read_json(path)
    preflight = read_json(root / "preflight" / "preflight.json")
    return {"environment": preflight.get("effective_config", {})}


def action_mode(environment: dict) -> str | None:
    space = environment.get("action_space", {}).get("type")
    return {"Box": "連続行動", "Discrete": "離散行動"}.get(space)


def display_path(path: Path) -> str:
    try:
        return path.relative_to(PROJECT).as_posix()
    except ValueError:
        return path.as_posix()


def archive_profile(root: Path, config: dict) -> Path | None:
    """Retain the input TOML only if its bytes match this experiment's recorded hash."""

    recorded_hash = config.get("environment", {}).get("source", {}).get("sha256")
    if not recorded_hash:
        return None
    archive = root / "report" / "experiment_profile.toml"

    def matching(data: bytes) -> bool:
        return hashlib.sha256(data).hexdigest() == recorded_hash

    recorded_path = config.get("environment", {}).get("source", {}).get("path")
    selected = Path(recorded_path) if isinstance(recorded_path, str) else None
    for path in (archive, root / "input_profile.toml", selected, PROJECT / PROFILE_PATH):
        if path is None or path.suffix.lower() != ".toml":
            continue
        if path.is_file():
            payload = path.read_bytes()
            if matching(payload):
                if path != archive:
                    _write_text(archive, payload.decode("utf-8"))
                return archive
    try:
        git = run(
            ["git", "-C", str(PROJECT), "show", f"{PROJECT_REVISION}:{PROFILE_PATH}"],
            capture_output=True, check=False,
        )
    except FileNotFoundError:
        return None
    if git.returncode == 0 and matching(git.stdout):
        _write_text(archive, git.stdout.decode("utf-8"))
        return archive
    return None


def write_csv(path: Path, rows: list[dict], leading_columns: tuple[str, ...]) -> None:
    columns = dict.fromkeys(leading_columns)
    for row in rows:
        columns.update(dict.fromkeys(row))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(columns))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def is_rate(metric: str) -> bool:
    return metric.endswith(("_rate", "_ratio", "_frequency", "_fraction"))


def metric_unit(metric: str) -> str:
    if is_rate(metric):
        return "pp"
    for suffix, unit in (
        ("_kmh", "km/h"), ("_mps2", "m/s²"), ("_m", "m"), ("_s", "s"),
        ("_length", "steps"), ("_samples", "samples"),
    ):
        if metric.endswith(suffix):
            return unit
    return "reward" if "reward" in metric else "metric_unit"


def evaluation_results(root: Path) -> tuple[dict[str, dict], list[dict]]:
    expected = expected_cases()
    final, diagnostics = {}, []
    for path in sorted((root / "evaluation").glob("*/result.json")):
        result = read_json(path)
        if not result:
            continue
        identifier = result["case_id"]
        if identifier != path.parent.name:
            raise ValueError(f"Evaluation case directory and result.case_id differ in {path}")
        if identifier not in expected:
            diagnostics.append(result)
            continue
        for key in (
            "stage", "experiment_id", "map", "map_seed", "classification",
            "training_initial_speed_kmh", "evaluation_initial_speed_kmh",
        ):
            if result.get(key) != expected[identifier][key]:
                raise ValueError(f"{path}: {key}={result.get(key)!r}, expected {expected[identifier][key]!r}")
        final[identifier] = result
    return final, diagnostics


def metrics(results: list[dict]) -> tuple[str, ...]:
    collected = dict.fromkeys(TOP_METRICS)
    for row in results:
        for key, value in row.items():
            if key not in METADATA_FIELDS and key not in NON_METRIC_FIELDS and number(value) is not None:
                collected[key] = None
    return tuple(collected)


def scalar_summary(result: dict) -> dict:
    return {
        key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, tuple, dict)) else value
        for key, value in result.items()
        if key in METADATA_FIELDS or value is None or isinstance(value, (int, float, bool, str))
    }


def rate_groups(final: dict[str, dict], metric_names: tuple[str, ...]) -> list[dict]:
    rows = []
    for model in ("P", *C_IDS):
        for classification, seeds in (("seen", SEEN_SEEDS), ("unseen", UNSEEN_SEEDS)):
            members = [final.get(case_id(model, "SCS", seed)) for seed in seeds]
            available = [row for row in members if row is not None]
            row = {
                "experiment_id": model, "classification": classification,
                "expected_maps": len(seeds), "evaluated_maps": len(available),
                "evaluated_seeds": " ".join(str(member["map_seed"]) for member in available),
                "episodes": sum(int(member["evaluation_episodes"]) for member in available),
            }
            for metric in metric_names:
                values = [number(member.get(metric)) for member in available]
                valid = [value for value in values if value is not None]
                row[metric] = mean(valid) if valid else None
            rows.append(row)
    return rows


def delta_table(final: dict[str, dict], diagnostics: list[dict], metric_names: tuple[str, ...]) -> list[dict]:
    rows = []
    for model in C_IDS:
        for seed in SCS_SEEDS:
            base = final.get(case_id("P", "SCS", seed))
            compared = final.get(case_id(model, "SCS", seed))
            rows.extend(_deltas(
                "retention_same_scs_seed", [base], [compared], "P", model, metric_names,
                evaluation_map="SCS", evaluation_seed=seed, classification=scs_classification(seed),
            ))
        for classification, seeds in (("seen", SEEN_SEEDS), ("unseen", UNSEEN_SEEDS)):
            baseline = [final.get(case_id("P", "SCS", seed)) for seed in seeds]
            compared = [final.get(case_id(model, "SCS", seed)) for seed in seeds]
            rows.extend(_deltas(
                "retention_paired_maps", baseline, compared, "P", model, metric_names,
                evaluation_map="SCS", classification=classification,
            ))
    for seed in (0, 1):
        for prefix in ("A", "C"):
            slow_id = f"{prefix}-{seed * 2 + 1:02d}"
            fast_id = f"{prefix}-{seed * 2 + 2:02d}"
            rows.extend(_deltas(
                "sxs_initial_speed_30_minus_0",
                [final.get(case_id(slow_id, "SXS", seed))], [final.get(case_id(fast_id, "SXS", seed))],
                slow_id, fast_id, metric_names, evaluation_map="SXS", evaluation_seed=seed,
            ))
        for speed_index, speed in enumerate((0, 30)):
            a_id = f"A-{seed * 2 + speed_index + 1:02d}"
            c_id = f"C-{seed * 2 + speed_index + 1:02d}"
            a_final = final.get(case_id(a_id, "SXS", seed))
            c_final = final.get(case_id(c_id, "SXS", seed))
            parameters = {"evaluation_map": "SXS", "evaluation_seed": seed, "speed_kmh": speed}
            rows.extend(_deltas(
                "sxs_pretraining_final", [a_final], [c_final], a_id, c_id, metric_names, **parameters,
            ))
            if c_final and number(c_final.get("sxs_timesteps")) is not None:
                same_budget = next((
                    item for item in diagnostics
                    if item["experiment_id"] == a_id and item["map"] == "SXS" and item["map_seed"] == seed
                    and item.get("evaluation_initial_speed_kmh") == speed
                    and item.get("sxs_timesteps") == c_final.get("sxs_timesteps")
                ), None)
                rows.extend(_deltas(
                    "sxs_pretraining_matched", [same_budget], [c_final],
                    a_id, c_id, metric_names, **parameters,
                ))
                no_sxs_training = next((
                    item for item in diagnostics
                    if item["experiment_id"] == "P" and item["map"] == "SXS" and item["map_seed"] == seed
                    and item.get("evaluation_initial_speed_kmh") == speed and item.get("sxs_timesteps") == 0
                ), None)
                rows.extend(_deltas(
                    "sxs_finetuning_same_initialization", [no_sxs_training], [c_final],
                    "P", c_id, metric_names, **parameters,
                ))
    for prefix in ("A", "C"):
        for index, speed in enumerate((0, 30)):
            zero = f"{prefix}-{index + 1:02d}"
            one = f"{prefix}-{index + 3:02d}"
            rows.extend(_deltas(
                "sxs_seed_1_minus_0", [final.get(case_id(zero, "SXS", 0))],
                [final.get(case_id(one, "SXS", 1))], zero, one, metric_names,
                evaluation_map="SXS", speed_kmh=speed,
            ))
    return rows


def _deltas(
    comparison: str,
    baselines: list[dict | None],
    alternatives: list[dict | None],
    baseline_model: str,
    alternative_model: str,
    metric_names: tuple[str, ...],
    **metadata: str | int,
) -> list[dict]:
    rows = []
    for metric in metric_names:
        pairs = []
        for baseline, alternative in zip(baselines, alternatives, strict=True):
            if baseline is None or alternative is None:
                continue
            before, after = number(baseline.get(metric)), number(alternative.get(metric))
            if before is not None and after is not None:
                pairs.append((baseline, alternative, before, after))
        if not pairs:
            continue
        before = mean(pair[2] for pair in pairs)
        after = mean(pair[3] for pair in pairs)
        percent = is_rate(metric)
        rows.append({
            "comparison": comparison,
            "baseline_seed": pairs[0][0]["map_seed"] if len(pairs) == 1 else None,
            "comparison_seed": pairs[0][1]["map_seed"] if len(pairs) == 1 else None,
            **metadata,
            "baseline_model": baseline_model, "comparison_model": alternative_model,
            "matched_maps": len(pairs), "available_seeds": " ".join(str(pair[0]["map_seed"]) for pair in pairs),
            "baseline_scs_timesteps": pairs[0][0]["scs_timesteps"],
            "baseline_sxs_timesteps": pairs[0][0]["sxs_timesteps"],
            "comparison_scs_timesteps": pairs[0][1]["scs_timesteps"],
            "comparison_sxs_timesteps": pairs[0][1]["sxs_timesteps"],
            "metric": metric, "baseline": before * (100 if percent else 1),
            "comparison_value": after * (100 if percent else 1),
            "change": (after - before) * (100 if percent else 1),
            "difference_unit": metric_unit(metric),
        })
    return rows


def termination_counts(results: list[dict]) -> list[dict]:
    rows = []
    for result in results:
        reasons = result.get("termination_reason_counts", {})
        episodes = int(result["evaluation_episodes"])
        for reason, count in sorted(reasons.items()):
            rows.append({
                "case_id": result["case_id"], "experiment_id": result["experiment_id"],
                "stage": result["stage"], "map": result["map"], "map_seed": result["map_seed"],
                "termination_reason": reason, "count": count, "evaluation_episodes": episodes,
                "ratio": count / episodes if episodes else None,
            })
    return rows


def training_termination_counts(root: Path) -> list[dict]:
    rows = []
    for model in MODEL_IDS:
        episodes = list(read_csv(root / model / "training_episodes.csv"))
        reasons = Counter(episode["termination_reason"] for episode in episodes)
        for reason, count in sorted(reasons.items()):
            rows.append({
                "experiment_id": model, "termination_reason": reason, "count": count,
                "training_episodes": len(episodes), "ratio": count / len(episodes),
            })
    return rows


def phase_comparisons(results: list[dict]) -> tuple[list[dict], list[dict]]:
    summaries, comparison_pairs = [], []
    for result in results:
        by_phase = defaultdict(list)
        windows_by_episode = defaultdict(list)
        for window in result.get("phase_rewards", []):
            by_phase[window["phase"]].append(window)
            windows_by_episode[window["episode"]].append(window)
        for name, windows in by_phase.items():
            steps = sum(window["steps"] for window in windows)
            if steps <= 0:
                continue
            row = {
                "case_id": result["case_id"], "phase": name, "windows": len(windows),
                "episodes": len({window["episode"] for window in windows}), "steps": steps,
                "seconds": sum(window["seconds"] for window in windows),
            }
            for term in REWARD_TERMS:
                key = f"reward_{term}_sum"
                values = [number(window.get(key)) for window in windows]
                if all(value is not None for value in values):
                    combined = sum(values)
                    row[key] = combined
                    row[f"reward_{term}_mean"] = combined / steps
            summaries.append(row)
        for episode, windows in windows_by_episode.items():
            preceding = {window["end_step"]: window for window in windows if window["phase"] == "pre_stop"}
            for stopped in (window for window in windows if window["phase"] == "stopped"):
                before = preceding.get(stopped["start_step"] - 1)
                if before is None:
                    continue
                context = (
                    "start_step", "end_step", "start_time_s", "end_time_s", "steps",
                    "seconds", "start_s_m", "end_s_m", "start_x_m", "start_y_m",
                    "start_speed_kmh", "end_speed_kmh", "mean_speed_kmh", "region",
                )
                row = {"case_id": result["case_id"], "episode": episode}
                for prefix, window in (("before", before), ("stopped", stopped)):
                    for key in context:
                        row[f"{prefix}_{key}"] = window.get(key)
                    for term in REWARD_TERMS:
                        for aggregation in ("sum", "mean"):
                            key = f"reward_{term}_{aggregation}"
                            row[f"{prefix}_{key}"] = window.get(key)
                for term in REWARD_TERMS:
                    key = f"reward_{term}_mean"
                    left, right = number(before.get(key)), number(stopped.get(key))
                    row[f"delta_{key}"] = right - left if left is not None and right is not None else None
                comparison_pairs.append(row)
    return summaries, comparison_pairs


def build_plots(
    destination: Path, updates: list[dict], final: dict[str, dict], diagnostics: list[dict],
    groups: list[dict], phase_rows: list[dict],
) -> dict[str, str]:
    if not any((updates, final, diagnostics)):
        return {}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    products = {}
    colors = dict(zip(MODEL_IDS, (
        "#172338", "#146861", "#d57633", "#3d6598", "#7c4d9d",
        "#146861", "#d57633", "#3d6598", "#7c4d9d",
    ), strict=True))

    def save(key, figure):
        path = destination / f"{key}.png"
        temporary = destination / f"{key}.tmp"
        try:
            figure.savefig(temporary, format="png", dpi=145, facecolor="white", bbox_inches="tight")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
            plt.close(figure)
        products[key] = path.name

    def curves(rows, key, x_key, specs):
        by_model = defaultdict(list)
        for row in rows:
            if number(row.get(x_key)) is not None:
                by_model[row["experiment_id"]].append(row)
        if not by_model:
            return
        figure, axes = plt.subplots(2, 2, figsize=(11, 6.6), layout="constrained")
        for axes_item, (metric, label, percent) in zip(axes.flat, specs, strict=True):
            for model, model_rows in by_model.items():
                if model not in colors:
                    continue
                points = sorted(
                    (float(row[x_key]), float(row[metric]) * (100 if percent else 1))
                    for row in model_rows if number(row.get(metric)) is not None
                )
                if points:
                    x, y = zip(*points, strict=True)
                    axes_item.plot(
                        x, y, "o", linestyle="--" if model.startswith("C") else "-",
                        color=colors[model], markersize=3, linewidth=1.3, label=model,
                    )
            axes_item.set_ylabel(label)
            axes_item.set_xlabel("Stage transitions" if x_key == "stage_timesteps" else "SXS transitions")
            if percent:
                axes_item.set_ylim(-4, 104)
            axes_item.grid(axis="y", alpha=0.25)
        handles_by_label = {}
        for axes_item in axes.flat:
            handles, labels = axes_item.get_legend_handles_labels()
            handles_by_label.update(zip(labels, handles, strict=True))
        if handles_by_label:
            figure.legend(handles_by_label.values(), handles_by_label, loc="outside upper center", ncol=5)
        save(key, figure)

    curves(updates, "training_performance", "stage_timesteps", (
        ("success_rate", "Goal reached [%]", True), ("turn_stop_rate", "Stopped in turn [%]", True),
        ("mean_episode_reward", "Mean episode return", False),
        ("lane_maintenance_rate", "Stayed in lane [%]", True),
    ))
    curves(updates, "ppo_diagnostics", "stage_timesteps", (
        ("value_loss", "PPO value loss", False), ("explained_variance", "Explained variance", False),
        ("approx_kl", "Approximate KL", False), ("clip_fraction", "Clipped samples [%]", True),
    ))
    sxs_checkpoints = [
        row for row in [*diagnostics, *final.values()]
        if row.get("map") == "SXS" and row.get("experiment_id") != "P"
    ]
    curves(sxs_checkpoints, "sxs_checkpoint_performance", "sxs_timesteps", (
        ("success_rate", "Goal reached [%]", True), ("turn_stop_rate", "Stopped in turn [%]", True),
        ("mean_total_reward", "Episode return", False),
        ("time_in_target_lane_ratio", "Time in target lane [%]", True),
    ))

    def small_multiples(rows, key, category):
        if not rows:
            return
        figure, axes = plt.subplots(2, 2, figsize=(11, 6.6), layout="constrained")
        specs = (
            ("success_rate", "Goal reached [%]"), ("turn_pass_rate", "Turn passed [%]"),
            ("turn_stop_rate", "Stopped in turn [%]"),
            ("time_in_target_lane_ratio", "Time in target lane [%]"),
        )
        for axes_item, (metric, label) in zip(axes.flat, specs, strict=True):
            for index, row in enumerate(rows):
                value = number(row.get(metric))
                if value is not None:
                    axes_item.bar(index, value * 100, color=colors[row["experiment_id"]], alpha=0.85)
            axes_item.set_xticks(range(len(rows)), [category(row) for row in rows], fontsize=8)
            axes_item.set_ylabel(label)
            axes_item.set_ylim(0, 106)
            axes_item.grid(axis="y", alpha=0.25)
        save(key, figure)

    sxs_final = sorted(
        (row for row in final.values() if row["map"] == "SXS"),
        key=lambda row: (row["map_seed"], row["evaluation_initial_speed_kmh"], row["experiment_id"]),
    )
    small_multiples(
        sxs_final, "sxs_final_comparison",
        lambda row: f"{row['experiment_id']}\ns{row['map_seed']} / {row['evaluation_initial_speed_kmh']} km/h",
    )
    small_multiples(
        [row for row in groups if row["evaluated_maps"]],
        "scs_retention", lambda row: f"{row['experiment_id']}\n{row['classification']} {row['evaluated_maps']}/{row['expected_maps']}",
    )
    by_id = {row["case_id"]: row for row in phase_rows if row["phase"] == "turn"}
    reward_rows = [by_id[row["case_id"]] for row in sxs_final if row["case_id"] in by_id]
    if reward_rows:
        figure, axes = plt.subplots(figsize=(11, 4.3), layout="constrained")
        terms = REWARD_TERMS[:-1]
        for index, term in enumerate(terms):
            positions, values = [], []
            for position, row in enumerate(reward_rows):
                value = number(row.get(f"reward_{term}_mean"))
                if value is not None:
                    positions.append(position + (index - 2) * 0.15)
                    values.append(value)
            axes.bar(positions, values, width=0.14, label=term)
        axes.set_xticks(range(len(reward_rows)), [row["case_id"] for row in reward_rows], fontsize=8)
        axes.set_ylabel("Undiscounted reward / step")
        axes.axhline(0, color="#172338", linewidth=0.7)
        axes.legend(ncol=len(terms), loc="upper right", fontsize=8)
        save("sxs_turn_rewards", figure)

    def whole_episode_reward_series(rows):
        series = {}
        terms = REWARD_TERMS[:-1]
        for row in rows:
            length = number(row.get("mean_episode_length"))
            if not length:
                continue
            values = [number(row.get(f"mean_reward_{term}")) for term in terms]
            if all(value is not None for value in values):
                series[row["case_id"]] = [value / length for value in values]
        return series

    rewards = whole_episode_reward_series(final.values())
    if rewards:
        reward_terms = REWARD_TERMS[:-1]
        sxs_rewards = [
            (f"{row['experiment_id']}\ns{row['map_seed']} · {row['evaluation_initial_speed_kmh']} km/h",
             rewards[row["case_id"]])
            for row in sxs_final if row["case_id"] in rewards
        ]
        scs_rewards = []
        for group in groups:
            model = group["experiment_id"]
            classification = group["classification"]
            associated = [
                reward for identifier, reward in rewards.items()
                if final[identifier]["experiment_id"] == model and final[identifier]["classification"] == classification
            ]
            if associated:
                label = f"{model}\n{classification} · {len(associated)}"
                scs_rewards.append((label, [mean(values) for values in zip(*associated, strict=True)]))
        figure, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
        panels = (("SXS finals", sxs_rewards), ("SCS after pretraining and after fine-tuning", scs_rewards))
        for axes_item, (title, series) in zip(axes, panels, strict=True):
            for index, term in enumerate(reward_terms):
                axes_item.bar(
                    [position + (index - 2) * 0.15 for position in range(len(series))],
                    [values[index] for _, values in series], width=0.14, label=term,
                )
            axes_item.set_xticks(range(len(series)), [label for label, _ in series], fontsize=8)
            axes_item.set_ylabel("Undiscounted reward / step")
            axes_item.set_title(title, fontsize=11)
            axes_item.axhline(0, color="#172338", linewidth=0.7)
            axes_item.grid(axis="y", alpha=0.22)
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside upper center", ncol=len(reward_terms), fontsize=9)
        save("evaluation_rewards", figure)
    return products


def write_report_csvs(
    directory: Path, final: dict[str, dict], diagnostics: list[dict], updates: list[dict],
    groups: list[dict], deltas: list[dict], phases: list[dict], stops: list[dict],
    training_reasons: list[dict],
) -> None:
    for stage in ("pretraining_scs", "comparison_sxs", "retention_scs"):
        rows = [scalar_summary(row) for row in final.values() if row["stage"] == stage]
        write_csv(directory / f"{stage}.csv", rows, (*METADATA_FIELDS, *TOP_METRICS))
    write_csv(
        directory / "scs_retention_differences.csv",
        [row for row in deltas if row["comparison"].startswith("retention")],
        ("comparison", "evaluation_seed", "classification", "baseline_model", "comparison_model", "metric",
         "baseline", "comparison_value", "change", "difference_unit"),
    )
    write_csv(
        directory / "sxs_comparison_differences.csv",
        [row for row in deltas if row["comparison"].startswith("sxs")],
        ("comparison", "evaluation_seed", "speed_kmh", "baseline_model", "comparison_model", "metric",
         "baseline", "comparison_value", "change", "difference_unit"),
    )
    write_csv(directory / "scs_seen_unseen.csv", groups, ("experiment_id", "classification", "evaluated_maps"))
    write_csv(directory / "ppo_metrics.csv", updates, PPO_FIELDS)
    write_csv(
        directory / "termination_reasons.csv",
        termination_counts([*final.values(), *diagnostics]),
        ("case_id", "experiment_id", "stage", "map", "map_seed", "termination_reason",
         "count", "evaluation_episodes", "ratio"),
    )
    write_csv(
        directory / "training_termination_reasons.csv", training_reasons,
        ("experiment_id", "termination_reason", "count", "training_episodes", "ratio"),
    )
    write_csv(directory / "phase_reward_comparison.csv", phases, ("case_id", "phase", "steps", "seconds"))
    write_csv(directory / "stop_reward_pairs.csv", stops, ("case_id", "episode"))
    write_csv(
        directory / "diagnostic_checkpoints.csv", [scalar_summary(row) for row in diagnostics],
        (*METADATA_FIELDS, *TOP_METRICS),
    )


def _source_evidence(source: Path, destination: Path) -> None:
    payload = source.read_bytes()
    contents = payload.decode("utf-8")
    checksum = hashlib.sha256(payload).hexdigest()
    lines = "\n".join(
        f'<span class="line" id="L{line}"><a href="#L{line}">{line}</a>{html.escape(text)}</span>'
        for line, text in enumerate(contents.splitlines(), 1)
    )
    _write_text(destination, f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(source.name)} · 実験ソース</title>
<style>
body {{ font-family: system-ui, sans-serif; color: #1b2c38; background: #f3f6f7; margin: 1.4rem; }}
pre {{ border: 1px solid #d7e2e5; background: white; padding: .8rem; overflow-x: auto; }}
.line {{ display: inline-block; min-width: 100%; }} .line:target {{ background: #fff1bd; }}
.line a {{ display: inline-block; width: 4rem; color: #075a63; }} code {{ overflow-wrap: anywhere; }}
</style></head><body>
<nav><a href="../analysis.html">分析レポート</a></nav>
<h1>実験ソース · {html.escape(source.name)}</h1>
<p>出力時のソースのSHA-256 <code>{checksum}</code></p><pre>{lines}</pre>
</body></html>""")


def _audit_context(directory: Path, config: dict, profile: Path | None) -> str:
    environment = config.get("environment", {})
    lookahead = environment.get("lookahead", {})
    rows = (
        ("操作方式", action_mode(environment)),
        ("行動空間", config.get("ppo", {}).get("action_space")),
        ("先読みモデル", lookahead.get("prediction_motion_model")),
        ("先読み誤差重み", lookahead.get("prediction_reward_weight")),
        ("先読み時間 [s]", lookahead.get("lookahead_time_s")),
        ("先読み誤差の尺度 [m]", lookahead.get("prediction_error_scale_m")),
        ("横加速度の上限 [m/s²]", lookahead.get("max_lateral_accel")),
        ("横加速度ペナルティ重み", lookahead.get("lateral_accel_weight")),
        ("制御周期 [s]", environment.get("control_dt")),
        ("設定ファイルのSHA-256", environment.get("source", {}).get("sha256")),
    )
    lines = ["", "## この出力の実効設定", ""]
    values = [f"| {label} | `{value}` |" for label, value in rows if value is not None]
    if values:
        lines.extend(("| 項目 | 保存した実効値 |", "|---|---|", *values, ""))
    else:
        lines.extend(("保存済みの実効設定を取得待ちです。", ""))
    if profile is not None:
        lines.extend((f"[SHA-256が一致する入力TOML]({profile.name})", ""))
    if (directory.parent / "preflight/preflight.json").is_file():
        lines.extend(("[当該実行の初期化・報酬の事前確認JSON](../preflight/preflight.json)", ""))
    if (directory / "replay_check.csv").is_file():
        lines.extend(("[当該実行の再走行計測CSV](replay_check.csv)", ""))
    lines.extend((
        "以下の再現コマンドで使う変数をリポジトリのルートから設定します。", "", "```bash",
        f"SCS_TRANSFER_OUTPUT={shlex.quote(display_path(directory.parent))}",
    ))
    if profile is not None:
        lines.append('export SCS_TRANSFER_PROFILE="$SCS_TRANSFER_OUTPUT/report/experiment_profile.toml"')
    return "\n".join([*lines, "```", ""])


def copy_audits(directory: Path, config: dict, profile: Path | None) -> tuple[list[Path], list[Path]]:
    paths, evidence = [], {}
    source_dir = Path(__file__).resolve().parent

    def relocate(match: re.Match) -> str:
        label, href = match.groups()
        target = urlsplit(href)
        if target.scheme or not target.path:
            return match.group()
        path = target.path
        anchor = "#" + target.fragment if target.fragment else ""
        if path == f"../../{PROFILE_PATH}":
            if profile is None:
                return f"{label}（設定スナップショットを取得待ち）"
            if profile.name not in evidence:
                destination = directory / "sources" / (profile.name + ".html")
                _source_evidence(profile, destination)
                evidence[profile.name] = destination
            updated = "sources/" + quote(profile.name) + ".html"
        elif path.startswith("../../../metadrive/"):
            updated = METADRIVE_REVISION_URL + quote(path.removeprefix("../../../metadrive/"), safe="/")
        elif path.startswith("../../"):
            updated = PROJECT_REVISION_URL + quote(path.removeprefix("../../"), safe="/")
        elif path == Path(path).name and path.endswith(".py") and (source_dir / path).is_file():
            if path not in evidence:
                destination = directory / "sources" / (path + ".html")
                _source_evidence(source_dir / path, destination)
                evidence[path] = destination
            updated = "sources/" + quote(path) + ".html"
        else:
            raise ValueError(f"No portable audit destination defined for {href!r}")
        return f"[{label}]({updated}{anchor})"

    for name in ("environment_audit.md", "training_audit.md", "evaluation_audit.md"):
        source = source_dir / name
        if source.is_file():
            target = directory / name
            heading, _, content = source.read_text(encoding="utf-8").partition("\n")
            content = AUDIT_LINK.sub(relocate, content)
            context = _audit_context(directory, config, profile)
            _write_text(target, f"{heading}\n{context}\n{content}")
            paths.append(target)
    return paths, list(evidence.values())
