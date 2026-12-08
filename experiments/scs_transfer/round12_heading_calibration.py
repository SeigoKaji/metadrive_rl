"""Calibrate the Round 12 heading term from archived CPU control traces."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median


ARTIFACTS = Path("docs/cpu_metadrive_artifacts")
OUTPUT = Path("outputs/round12_extension/comparison_inputs/heading_calibration.json")
CONTROLS = (
    ("ppo_round10_cpu_metadrive", "standard_1s", (1.0,), 0.60),
    ("ppo_round11_cpu_metadrive", "single_5s_w002", (5.0,), 0.02),
    ("ppo_round11_cpu_metadrive", "multi_1to5s_w005", (1.0, 2.0, 3.0, 4.0, 5.0), 0.05),
)
FIXED_POINTS_M = [5, 25, 50, 75, 100]
TRIALS = ("A", "D")
DIRECTIONS = (("X-R", 0), ("X-L", 5))
CHECKPOINTS = tuple(range(32_768, 622_593, 32_768))
CONTROL_DT_S = 0.1
HEADING_WEIGHT = 0.05
REWARD_TERMS = ("progress", "speed", "lateral_accel", "prediction", "terminal", "total")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_trace(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _verify_config(path: Path, horizons: tuple[float, ...], prediction_weight: float) -> None:
    saved = _read_json(path)
    env = saved["environment"]
    lookahead = env["lookahead"]
    host = env["host"]
    expected_horizons = tuple(lookahead.get("lookahead_times_s", [lookahead["lookahead_time_s"]]))
    if (
        saved["ppo"]["device"] != "cpu"
        or env.get("target_speed_observation", False)
        or env["route_points"]["distances_m"] != FIXED_POINTS_M
        or env["control_dt"] != CONTROL_DT_S
        or env["speed_reward_mode"] != "roach"
        or env["progress_reward_mode"] != "target_route"
        or env["arrival_reward_mode"] != "metadrive"
        or (host["success_reward"], host["driving_reward"], host["speed_reward"]) != (10.0, 1.0, 0.1)
        or (lookahead["lateral_accel_weight"], lookahead["max_lateral_accel"]) != (0.1, 0.8)
        or not lookahead["prediction_reward_enabled"]
        or (expected_horizons, lookahead["prediction_reward_weight"]) != (horizons, prediction_weight)
    ):
        raise ValueError(f"{path}: saved configuration differs from the expected Round 12 control")


def _reward_medians(rows: list[dict]) -> dict:
    return {
        "transitions": len(rows),
        "reward_medians_points_per_step": {
            term: median(row[f"reward_{term}"] for row in rows) for term in REWARD_TERMS
        },
    }


def _control_summary(root: Path, horizons: tuple[float, ...], prediction_weight: float) -> dict:
    normal_steps = []
    rollouts = 0
    for trial in TRIALS:
        for direction, seed in DIRECTIONS:
            trial_dir = root / trial
            _verify_config(trial_dir / "roach" / direction / "effective_config.json", horizons, prediction_weight)
            for step in CHECKPOINTS:
                final = step == CHECKPOINTS[-1]
                suffix = "" if final else f"-{step:08d}"
                case_id = f"{direction}-X-{seed}-roach{suffix}"
                folder = trial_dir / "evaluation" / case_id
                result = _read_json(folder / "result.json")
                if (
                    result["case_id"] != case_id
                    or result["x_timesteps"] != step
                    or result["stage"] != ("comparison_x" if final else "diagnostics")
                    or result["map_seed"] != seed
                    or result["evaluation_initial_speed_kmh"] != 0
                    or result["evaluation_episodes"] != 1
                    or result["control_dt_s"] != CONTROL_DT_S
                ):
                    raise ValueError(f"{folder}: evaluation metadata differs from the expected control")
                normal_steps.extend(
                    row for row in _read_trace(folder / "steps.jsonl.gz")
                    if row["step"] > 0 and not (row["terminated"] or row["truncated"])
                )
                rollouts += 1

    moving = [row for row in normal_steps if row["speed_kmh"] > 1.0]
    return {
        "directory": str(root),
        "horizons_s": horizons,
        "prediction_weight": prediction_weight,
        "rollouts": rollouts,
        "all_normal_transitions": _reward_medians(normal_steps),
        "speed_above_1_kmh": _reward_medians(moving),
        "speed_above_1_kmh_in_turn": _reward_medians([row for row in moving if row["turn_phase"] == "turn"]),
        "speed_below_1_kmh": _reward_medians([row for row in normal_steps if row["speed_kmh"] < 1.0]),
    }


def _example() -> dict:
    folder = ARTIFACTS / "ppo_round11_cpu_metadrive/multi_1to5s_w005/D/evaluation/X-L-X-5-roach-00589824"
    path = folder / "steps.jsonl.gz"
    step = next(row for row in _read_trace(path) if row["step"] == 90)
    terms = {term: step[f"reward_{term}"] for term in REWARD_TERMS if term != "total"}
    if not math.isclose(math.fsum(terms.values()), step["reward_total"], abs_tol=1e-10):
        raise ValueError(f"{path}: the archived example reward does not reconcile")
    angle = math.radians(30)
    heading = -HEADING_WEIGHT * angle
    progress = step["progress_reward_details"]
    speed = step["speed_reward_details"]
    return {
        "source_trace": str(path),
        "policy_step": 589_824,
        "episode_step": step["step"],
        "archived_inputs": {
            "delta_s_m": progress["delta_s_m"],
            "lateral_offset_m": progress["lateral_offset_m"],
            "lane_width_m": progress["lane_width_m"],
            "actual_speed_mps": speed["actual_speed_mps"],
            "desired_speed_mps": speed["desired_speed_mps"],
            "required_lateral_accel_mps2": step["required_lateral_accel_mps2"],
            "mean_valid_prediction_error_m": step["prediction_error_mean_m"],
        },
        "archived_reward_terms_points": terms,
        "archived_reward_total_points": step["reward_total"],
        "hypothetical_heading_error_deg": 30,
        "hypothetical_heading_error_rad": angle,
        "hypothetical_heading_reward_points": heading,
        "hypothetical_total_points_with_heading": math.fsum([*terms.values(), heading]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = {
        "control_dt_s": CONTROL_DT_S,
        "fixed_route_points_m": FIXED_POINTS_M,
        "target_speed_observation": False,
        "checkpoint_steps": CHECKPOINTS,
        "controls": {
            condition: _control_summary(ARTIFACTS / archive / condition, horizons, weight)
            for archive, condition, horizons, weight in CONTROLS
        },
        "heading_weight_points_per_rad_per_step": HEADING_WEIGHT,
        "heading_reward_samples_points_per_step": {
            str(degrees): -HEADING_WEIGHT * math.radians(degrees) for degrees in (0, 10, 30, 90, 180)
        },
        "reason_ja": (
            "通常評価の1 km/h超のステップで、30°の減点を予測減点の絶対値の中央値の範囲に収め、"
            "全条件で進捗・速度報酬の各中央値より小さくした。"
            "30°のずれが1秒続くと0.2618点を減点する。既存の到達報酬は10点。"
        ),
        "example": _example(),
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
