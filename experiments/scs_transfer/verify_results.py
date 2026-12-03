"""Cross-check the nine trained models against the raw final evaluation traces."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import tomllib
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .report_assets import expected_cases


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def _sha(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(root: Path) -> dict:
    models = {}
    usage = {}
    rollouts = {}
    reference = _json(root / "preflight/preflight.json")["effective_config"]
    reference_dt = reference["control_dt"]
    lookahead = reference["lookahead"]
    action_space = reference["action_space"]
    continuous = action_space["type"] == "Box"
    if continuous:
        _check(action_space == {"type": "Box", "shape": [2], "dtype": "float32",
                                "low": [-1.0, -1.0], "high": [1.0, 1.0]}, "continuous control bounds")
    continuous_models = {}
    profile_sha = reference["source"]["sha256"]
    frozen = root / "input_profile.toml"
    if frozen.exists():
        _check(_sha(frozen) == profile_sha, "TOML digest vs preflight")
        with frozen.open("rb") as file:
            profile = tomllib.load(file)
        _check(all(lookahead[k] == v for k, v in profile["lookahead"].items()), "preflight vs TOML")
        _check(profile["environment"]["common"]["discrete_action"] == (not continuous), "TOML control mode")
    for model in ("P", *(f"{group}-{n:02d}" for group in ("A", "C") for n in range(1, 5))):
        run = root / model
        summary = _json(run / "training_summary.json")
        config = _json(run / "effective_config.json")
        _check(config["environment"]["source"]["sha256"] == profile_sha
               and config["environment"]["lookahead"] == lookahead, f"{model}: source and reward settings")
        _check(config["environment"]["action_space"] == action_space, f"{model}: action space")
        _check(config["requested_total_timesteps"] == (150000 if model.startswith("C") else 600000),
               f"{model}: requested stage budget")
        target = 163840 if model.startswith("C") else 606208
        checks = list(range(16384, target + 1, 16384))
        _check(summary["status"] == "success" and not summary["smoke"], f"{model}: training")
        _check(summary["actual_stage_timesteps"] == target and summary["checkpoints"] == checks,
               f"{model}: rollout schedule")
        for step in checks:
            path = run / "checkpoints" / f"{step:08d}.zip"
            _check(_sha(path) == _json(path.with_suffix(".json"))["model_sha256"], str(path))
            with ZipFile(path) as archive:
                data = json.loads(archive.read("data"))
                _check(data["lookahead_config"] == lookahead, f"{model}: saved checkpoint lookahead at {step}")
                _check(data["action_space"][":type:"].endswith(f".{action_space['type']}'>"),
                       f"{model}: saved checkpoint action space at {step}")
        models[model] = _sha(run / "final.zip")
        if continuous:
            from stable_baselines3 import PPO
            from stable_baselines3.common.distributions import DiagGaussianDistribution

            trained = PPO.load(run / "final.zip", device="cpu")
            _check(isinstance(trained.policy.action_dist, DiagGaussianDistribution)
                   and tuple(trained.policy.log_std.shape) == (2,)
                   and not trained.policy.squash_output, f"{model}: Gaussian action head")
            continuous_models[model] = trained
        last_checkpoint = run / "checkpoints" / f"{target:08d}.zip"
        _check(models[model] == summary["model_sha256"] == _sha(last_checkpoint),
               f"{model}: final archive")
        seeds = (1, 5, 10) if model == "P" else ((int(model[-2:]) - 1) // 2,)
        observed = {(r["worker"], r["env_seed"]): r["steps"] for r in summary["seed_usage"]}
        _check(set(observed) == {(rank, s) for rank in range(4) for s in seeds},
               f"{model}: seed rows")
        _check(all(v > 0 for v in observed.values()) and sum(observed.values()) == target,
               f"{model}: seed counts")
        usage[model] = {s: sum(observed[r, s] for r in range(4)) for s in seeds}
        if model == "P":
            _check(max(usage[model].values()) - min(usage[model].values()) <= 2000,
                   "P: imbalance exceeds four maximum-length episodes")
        if model.startswith("C"):
            transfer = _json(run / "transfer_verification.json")
            _check(transfer["source_model_sha256"] == models["P"]
                   and transfer["source_policy_sha256"] == transfer["new_policy_sha256_after_loading"]
                   and transfer["optimizer_state_entries"] == 0, f"{model}: initialization")
        rollouts[model] = len(checks)

    reset_observations = {}
    representatives = {}
    prediction_samples = 0
    max_prediction_difference = 0.0
    max_reward_difference = 0.0
    fractional_controls = 0
    for case, expected in expected_cases().items():
        result = _json(root / "evaluation" / case / "result.json")
        model = result["experiment_id"]
        _check(all(result[k] == v for k, v in expected.items()), f"{case}: condition metadata")
        _check(result["model_sha256"] == models[model], f"{case}: evaluation model")
        key = (result["map"], result["map_seed"], result["evaluation_initial_speed_kmh"])
        initial = result["initial_observation"]
        reference_observation = reset_observations.setdefault(key, initial)
        _check(len(initial) == 262 and reference_observation == initial, f"{case}: first observation")
        with gzip.open(root / result["step_trace"], "rt", encoding="utf-8") as file:
            rows = [json.loads(line) for line in file]
        if continuous:
            _check(result["action_space_type"] == "Box" and rows[0]["requested_action"] is None,
                   f"{case}: continuous evaluation metadata")
            predicted, _ = continuous_models[model].predict(np.asarray(initial, dtype=np.float32), deterministic=True)
            _check(predicted.tolist() == rows[1]["requested_action"], f"{case}: saved model first action")
        _check(math.isclose(rows[0]["speed_kmh"], key[2], abs_tol=1e-4),
               f"{case}: initial speed")
        _check(len(rows) == 1 + result["episodes"][0]["episode_length"]
               and (rows[-1]["terminated"] or rows[-1]["truncated"]), f"{case}: episode end")
        total_rewards = []
        for i, row in enumerate(rows):
            _check(row["step"] == i and row["map_seed"] == key[1], f"{case}: trace step {i}")
            if i:
                if continuous:
                    controls = row["requested_action"]
                    applied = [row["steering"], row["accelerator"] - row["brake"]]
                    _check(row["action_id"] is None and isinstance(controls, list) and len(controls) == 2
                           and all(-1 <= v <= 1 for v in controls) and controls == applied,
                           f"{case}: steering and pedal at {i}")
                    fractional_controls += int(any(v not in (-1, 0, 1) for v in controls))
                actual = row["reward_total"]
                effective = math.fsum(row["reward_" + term] for term in
                                      ("progress", "speed", "lateral_accel", "prediction", "terminal"))
                _check(math.isclose(actual, effective, abs_tol=1e-8), f"{case}: reward at {i}")
                max_reward_difference = max(max_reward_difference, abs(actual - effective))
                expected_prediction = 0.0
                if row["prediction_skip_reason"] is None:
                    distance = math.dist(row["predicted_position_xy"], row["prediction_goal_xy"])
                    _check(math.isclose(row["prediction_error_m"], distance, abs_tol=1e-9),
                           f"{case}: lookahead distance at {i}")
                    expected_prediction = (-lookahead["prediction_reward_weight"] * reference_dt
                                           * distance / lookahead["prediction_error_scale_m"])
                    prediction_samples += 1
                difference = abs(row["reward_prediction"] - expected_prediction)
                _check(difference < 1e-8, f"{case}: weighted lookahead reward at {i}")
                max_prediction_difference = max(max_prediction_difference, difference)
                total_rewards.append(actual)
        _check(math.isclose(math.fsum(total_rewards), result["mean_total_reward"], abs_tol=1e-8),
               f"{case}: total return")
        with Image.open(root / result["gif"]) as gif:
            _check(gif.format == "GIF" and gif.n_frames == len(rows), f"{case}: episode frames")
            for frame in range(gif.n_frames):
                gif.seek(frame)
                _check(gif.info.get("duration") == 100, f"{case}: frame {frame} duration")
        representatives[case] = {"frames": len(rows), "final_step": rows[-1]["step"],
                                 "return": result["mean_total_reward"]}
    with (root / "report/ppo_metrics.csv").open(encoding="utf-8") as file:
        _check(len(list(csv.DictReader(file))) == sum(rollouts.values()), "PPO metrics row count")
    return {"status": "passed", "final_model_sha256": models, "rollout_updates": rollouts,
            "profile_sha256": profile_sha, "lookahead_settings": lookahead, "action_space": action_space,
            "steps_with_fractional_controls": fractional_controls if continuous else None,
            "evaluated_prediction_steps": prediction_samples, "max_prediction_reward_difference": max_prediction_difference,
            "max_five_term_reward_difference": max_reward_difference,
            "training_seed_transitions": usage, "initial_observation_groups": len(reset_observations),
            "total_training_transitions": sum(sum(group.values()) for group in usage.values()),
            "final_evaluations": representatives}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/scs_transfer"))
    root = parser.parse_args().output_root
    evidence = verify(root)
    path = root / "report/verification.json"
    path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(evidence['final_evaluations'])} final episodes and "
          f"{sum(evidence['rollout_updates'].values())} PPO checkpoints: {path}")


if __name__ == "__main__":
    main()
