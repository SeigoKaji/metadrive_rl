"""Test the learned Round 8 PPO Gaussian policy from a standing start."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import fcntl
import gzip
from importlib.metadata import version
import os
from pathlib import Path
from statistics import median

import numpy as np
import torch

from evaluation_results import _json_value, _write_json

from .from_rest_extension import DEFAULT_ROUND8, DIAGNOSTIC_DIR
from .round8_settings import MAP_SEEDS, POINTS_VARIANT
from .telemetry import STOP_SPEED_KMH

DEFAULT_SOURCE = DEFAULT_ROUND8 / POINTS_VARIANT.name
DEFAULT_OUTPUT = DIAGNOSTIC_DIR / "policy_sampling"
AXES = ("steering", "pedal")
MILESTONES = ("started", "turn_entered", "turn_pass", "success", "strict_success", "lane_departure")
STEP_FIELDS = (
    "step", "time_s", "speed_kmh", "x_m", "y_m", "route_s_m", "in_target_lane", "turn_phase", "turn_footprint",
    "steering", "accelerator", "brake", "reward_total", "out_of_road", "terminated", "truncated",
)
ACTION_FIELDS = ("mean", "raw", "clipped", "did_clip")


class GaussianPolicy:
    """Use SB3's sampler with an episode-local CPU RNG state."""

    def __init__(self, policy, seed: int):
        self.policy = policy
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.means: list[np.ndarray] = []
        self.raw_actions: list[np.ndarray] = []

    def predict(self, observation, deterministic):
        # Sample inside the shared driving loop, which calls predict with deterministic=True.
        observation, _ = self.policy.obs_to_tensor(observation)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.generator.get_state())
            distribution = self.policy.get_distribution(observation)
            mean = distribution.distribution.mean[0].numpy()
            raw = distribution.get_actions(deterministic=False)[0].numpy()
            self.generator.set_state(torch.get_rng_state())
        self.means.append(mean)
        self.raw_actions.append(raw)
        space = self.policy.action_space
        return np.clip(raw, space.low, space.high), None


def _drive(model, driver, case):
    from stable_baselines3.common.utils import check_for_correct_spaces

    from .evaluate import _rollout

    env = case.make_env()
    try:
        check_for_correct_spaces(env, model.observation_space, model.action_space)
        trace, episode, timing, reset, _ = _rollout(driver, env, case, None)
    finally:
        env.close()
    if trace[0]["speed_kmh"] != 0.0 or episode["initial_speed_kmh"] != 0.0:
        raise RuntimeError(f"{case.id}: the fresh simulator did not reset to exactly 0 km/h")
    return trace, episode, timing.action_duration_seconds, reset


def _action_audit(driver, model, trace, reset, seed):
    means = np.stack(driver.means)
    raw_actions = np.stack(driver.raw_actions)
    observations, _ = model.policy.obs_to_tensor(np.asarray(reset, dtype=np.float32))
    # Independently recreate the first training-style draw with SB3's policy.forward().
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator(device="cpu").manual_seed(seed).get_state())
        first, _, _ = model.policy(observations)
    if not np.array_equal(raw_actions[0], first[0].numpy()):
        raise RuntimeError(f"policy seed {seed}: first raw action differs from the SB3 reference draw")
    space = model.action_space
    clipped = np.clip(raw_actions, space.low, space.high)
    if not np.array_equal(clipped, np.asarray([step["requested_action"] for step in trace[1:]])):
        raise RuntimeError(f"policy seed {seed}: observed actions differ from the training Box clip")
    return means, raw_actions, clipped


def _clip_statistics(residuals, did_clip) -> dict:
    steps = len(residuals)
    counts = did_clip.sum(axis=0)
    any_clip = int(did_clip.any(axis=1).sum())
    return {
        "sampled_actions": steps, "any_clip_steps": any_clip, "any_clip_rate": any_clip / steps,
        **{f"{axis}_{key}": value for index, axis in enumerate(AXES) for key, value in {
            "clip_steps": int(counts[index]), "clip_rate": float(counts[index] / steps),
            "sampled_residual_std": float(np.std(residuals[:, index], dtype=np.float64)),
        }.items()},
    }


def _episode_row(case, condition, seed, trace, episode, dt, settings) -> dict:
    from .round7_report import _metrics

    metrics = _metrics({"episodes": [episode], "control_dt_s": dt}, trace, case.checkpoint)
    first_start = next((row for row in trace[1:] if row["speed_kmh"] >= STOP_SPEED_KMH), None)
    return {
        "direction": case.experiment, "trial": settings["trial"], "condition": condition, "policy_seed": seed,
        "map_seed": case.map_seed, "lane": case.target_lane_number, "model_sha256": case.expected_sha256,
        "model_transitions": case.x_timesteps, "training_initial_speed_kmh": case.condition.speed_kmh,
        "actual_reset_speed_kmh": trace[0]["speed_kmh"], "started": first_start is not None,
        "first_start_time_s": first_start["time_s"] if first_start else None,
        "turn_entrance_progress_m": trace[0]["turn_start_s_m"] - trace[0]["route_s_m"],
        **{key: metrics[key] for key in (
            *MILESTONES[1:], "in_lane_progress_m", "maximum_route_progress_m", "first_lane_departure_m",
            "episode_length", "any_noninitial_stop", "termination_reason", "peak_speed_kmh", "total_reward",
        )},
    }


def _write_steps(writer, row, trace, audit=None) -> None:
    labels = {key: row[key] for key in ("direction", "condition", "policy_seed")}
    writer.writerow({**labels, **{key: trace[0][key] for key in STEP_FIELDS}})
    for index, step in enumerate(trace[1:]):
        values = {key: step[key] for key in STEP_FIELDS}
        if audit is not None:
            means, raw, clipped = audit
            for axis_index, axis in enumerate(AXES):
                values.update({
                    f"{axis}_mean": float(means[index, axis_index]), f"{axis}_raw": float(raw[index, axis_index]),
                    f"{axis}_clipped": float(clipped[index, axis_index]),
                    f"{axis}_did_clip": bool(raw[index, axis_index] != clipped[index, axis_index]),
                })
        else:
            values.update({f"{axis}_clipped": step["requested_action"][i] for i, axis in enumerate(AXES)})
        writer.writerow({**labels, **values})


def _outcomes(episodes) -> dict:
    return {
        "count": len(episodes), **{key: sum(row[key] for row in episodes) for key in MILESTONES},
        "termination_reasons": dict(Counter(row["termination_reason"] for row in episodes)),
        **{f"{stat}_{key}": float(function(row[key] for row in episodes))
           for key in ("in_lane_progress_m", "maximum_route_progress_m", "peak_speed_kmh")
           for stat, function in (("median", median), ("max", max))},
    }


def _run_course(source, output, direction, seed_count, writer):
    from stable_baselines3.common.distributions import DiagGaussianDistribution

    from .evaluate import _load_policy, _sha256_file
    from .from_rest_evaluate import _baseline_case
    from .train import _read_json

    case = _baseline_case(source, output, direction)
    settings = _read_json(source / direction / "effective_config.json")
    if _sha256_file(case.checkpoint) != case.expected_sha256:
        raise RuntimeError(f"{case.checkpoint}: model digest differs from its Round 8 checkpoint ledger")
    model = _load_policy(case.checkpoint)
    policy = model.policy
    if (settings["ppo"]["use_sde"] is not False or model.use_sde or policy.squash_output
            or not isinstance(policy.action_dist, DiagGaussianDistribution) or model.action_space.shape != (2,)
            or model.get_vec_normalize_env() is not None):
        raise ValueError(f"{case.checkpoint}: expected two unsquashed PPO Gaussian actions without SDE or normalization")
    policy.set_training_mode(False)
    log_std = policy.log_std.detach().numpy()
    std = policy.log_std.detach().exp().numpy()
    if std.shape != (2,) or not np.isfinite(std).all() or not (std > 0).all():
        raise ValueError(f"{case.checkpoint}: invalid learned action standard deviations")
    trace, episode, dt, reset = _drive(model, model, case)
    baseline = _episode_row(case, "deterministic", None, trace, episode, dt, settings)
    _write_steps(writer, baseline, trace)
    seeds, first_actions, residuals, clip_flags = [], set(), [], []

    for seed in range(seed_count):
        driver = GaussianPolicy(policy, seed)
        trace, episode, observed_dt, observed_reset = _drive(model, driver, case)
        if observed_reset != reset or observed_dt != dt:
            raise RuntimeError(f"{case.id}, seed {seed}: simulator reset observation or control timing changed")
        audit = _action_audit(driver, model, trace, reset, seed)
        means, raw, clipped = audit
        first_action = tuple(raw[0])
        if first_action in first_actions:
            raise RuntimeError(f"{case.id}: distinct seeds produced identical first raw actions")
        first_actions.add(first_action)
        if seed == 0:
            repeat = GaussianPolicy(policy, seed)
            repeat_trace, repeat_episode, repeat_dt, repeat_reset = _drive(model, repeat, case)
            if (repeat_reset != reset or repeat_dt != dt or repeat_episode != episode
                    or _json_value(repeat_trace) != _json_value(trace)
                    or not np.array_equal(raw, repeat.raw_actions) or not np.array_equal(means, repeat.means)):
                raise RuntimeError(f"{case.id}: the repeat of policy seed 0 differs")
        residual, flags = raw - means, raw != clipped
        row = {
            **_episode_row(case, "sampled_gaussian", seed, trace, episode, dt, settings),
            **_clip_statistics(residual, flags),
            **{f"{axis}_policy_std": float(value) for axis, value in zip(AXES, std, strict=True)},
        }
        seeds.append(row)
        residuals.append(residual)
        clip_flags.append(flags)
        _write_steps(writer, row, trace, audit)
        if (seed + 1) % 4 == 0 or seed + 1 == seed_count:
            print(f"{direction}: {seed + 1}/{seed_count} sampled episodes", flush=True)

    summary = {
        "trial": settings["trial"], "model_sha256": case.expected_sha256, "model_transitions": case.x_timesteps,
        "profile_sha256": case.profile_sha256, "map_seed": case.map_seed, "lane": case.target_lane_number,
        "training_initial_speed_kmh": case.condition.speed_kmh, "control_dt_s": dt,
        "policy_log_std": dict(zip(AXES, log_std, strict=True)), "policy_std": dict(zip(AXES, std, strict=True)),
        "action_low": dict(zip(AXES, model.action_space.low, strict=True)),
        "action_high": dict(zip(AXES, model.action_space.high, strict=True)),
        "first_action_matches_training_sampler": len(first_actions), "seed_0_full_repeat_exact": True,
        "deterministic": _outcomes([baseline]),
        "sampled_gaussian": {
            **_outcomes(seeds), **_clip_statistics(np.concatenate(residuals), np.concatenate(clip_flags)),
            "best_maximum_progress_seed": max(seeds, key=lambda row: row["maximum_route_progress_m"])["policy_seed"],
            "best_in_lane_progress_seed": max(seeds, key=lambda row: row["in_lane_progress_m"])["policy_seed"],
        },
    }
    return [baseline, *seeds], summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Round 8 selected variant directory")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed-count", type=int, default=32, help="policy seeds per direction, starting at 0")
    args = parser.parse_args()
    if args.seed_count < 1:
        parser.error("--seed-count must be positive")
    source, output = args.source.resolve(), args.output_dir.resolve()
    for previous in (source, DEFAULT_ROUND8.resolve()):
        if output.is_relative_to(previous) or previous.is_relative_to(output):
            parser.error("use a separate output directory for standing-start policy sampling")
    os.environ["SCS_TRANSFER_PROFILE"] = str(source / "input_profile.toml")

    from .evaluate import EVALUATION_SEED, _csv

    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".policy_sampling.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        steps = output / "steps.csv.gz"
        pending = steps.with_suffix(".gz.tmp")
        rows, courses = [], {}
        try:
            with gzip.open(pending, "wt", encoding="utf-8", newline="", compresslevel=4) as stream:
                writer = csv.DictWriter(stream, fieldnames=("direction", "condition", "policy_seed", *STEP_FIELDS,
                    *(f"{axis}_{key}" for axis in AXES for key in ACTION_FIELDS)))
                writer.writeheader()
                for direction in MAP_SEEDS:
                    course_rows, courses[direction] = _run_course(source, output, direction, args.seed_count, writer)
                    rows.extend(course_rows)
            pending.replace(steps)
        finally:
            pending.unlink(missing_ok=True)
        _csv(output / "episodes.csv", rows)
        _write_json(output / "summary.json", {
            "source_variant": POINTS_VARIANT.name, "source": Path(os.path.relpath(source, output)),
            "device": "cpu", "torch_threads": torch.get_num_threads(), "evaluation_seed": EVALUATION_SEED,
            "policy_seeds": list(range(args.seed_count)), "evaluation_initial_speed_kmh": 0.0,
            "launch_speed_threshold_kmh": STOP_SPEED_KMH,
            "versions": {name: version(name) for name in ("stable-baselines3", "metadrive-simulator", "torch", "numpy")},
            "methods": {
                "reference": "One fresh deterministic policy-mean rollout per direction from exactly 0 km/h",
                "sampling": "Sample both actions from the stored SB3 diagonal Gaussian on the current observation",
                "seeds": "Fresh simulator per episode, fixed environment seed, separate seeded CPU policy RNG",
                "clipping": "Clip raw actions to the training Box bounds and count each axis whose value changes",
                "sampled_residual_std": "Population standard deviation of raw action minus policy mean across actions",
                "verification": "Match every seed's first raw action to SB3 policy.forward and exactly repeat seed 0",
            },
            "courses": courses,
        })


if __name__ == "__main__":
    main()
