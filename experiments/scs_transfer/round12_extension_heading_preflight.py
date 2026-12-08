"""Verify the Round 12 heading arm on the trial A right-turn course."""

from __future__ import annotations

import argparse
from contextlib import closing
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import environment
from .evaluate import EVALUATION_SEED, Case, _rollout
from .round11_followup2_audit import equal, read
from .round12_extension import COMBINED, COMBINED_SMOKE_OUTPUT, HEADING, HEADING_OPTIONS, HEADING_REWARD
from .round12_extension import HEADING_WEIGHT, SMOKE_OUTPUT, _compare_initialization, _distances, _observation_dim, _profile
from .round12_extension_preflight import CONDITION, DIRECTION, MAP_SEED, TRIAL
from .round12_preflight import OPTIONS, ROLLOUT_STEPS, SPEED_INDEX, use_profile
from .run_round9 import SPAWN_SPEED_KMH, TARGET_LANES
from .telemetry import STOP_SPEED_KMH


def _trace(profile: Path, *, heading: bool, observation_dim: int) -> list:
    options = {**OPTIONS, **(HEADING_OPTIONS if heading else {})}
    zero = np.zeros(2, dtype=np.float32)
    throttle = np.array([0.0, 1.0], dtype=np.float32)
    rows = []
    with use_profile(profile), closing(environment.make_env("X", (MAP_SEED,), SPAWN_SPEED_KMH, **options)) as env:
        host = env.unwrapped

        def capture(phase, obs, reward, terminated, truncated, info):
            lookahead = info["lookahead_learning"]
            measured = info["scs_transfer"].copy()
            terms = measured["rewards"] = measured["rewards"].copy()
            details = measured.pop("heading_reward_details", None)
            heading_term = terms.pop("heading", None)
            equal(host.agent.max_speed_km_h, 80.0, "vehicle limit")
            equal(env.observation_space.contains(obs), True, "observation space")
            equal(len(obs), observation_dim, "observation size")
            native_speed = np.float32(np.clip((host.agent.speed_km_h + 1) / (host.agent.max_speed_km_h + 1), 0, 1))
            equal(obs[SPEED_INDEX], native_speed, "native actual-speed input")
            equal("target_speed_observation" in measured, False, "current target speed input")
            equal(info["env_seed"], MAP_SEED, "map seed")
            equal(env.geometry.lane_index[-1], TARGET_LANES[DIRECTION], "target lane")
            if heading:
                np.testing.assert_allclose(reward, math.fsum(terms.values()) + heading_term, atol=1e-8, rtol=0)
                equal(details["weighted_reward"], heading_term, phase)
                if details["applied"]:
                    measured_s = measured["reference_s_m"]
                    reference = env.geometry.path.heading_at(measured_s)
                    yaw = float(host.agent.heading_theta)
                    error = (yaw - reference + math.pi) % (2 * math.pi) - math.pi
                    equal(details["reference_s_m"], measured_s, phase)
                    equal(details["skip_reason"], None, phase)
                    np.testing.assert_allclose(
                        [details["heading_ref_rad"], details["ego_heading_rad"], details["heading_error_rad"], heading_term],
                        [reference, yaw, error, -HEADING_WEIGHT * abs(error)], atol=1e-12, rtol=0,
                    )
                elif heading_term != 0.0:
                    raise ValueError(f"{phase}: a skipped heading term is nonzero")
            else:
                equal((heading_term, details), (None, None), phase)
                np.testing.assert_allclose(reward, math.fsum(terms.values()), atol=1e-8, rtol=0)
            rows.append({
                "phase": phase, "obs": obs, "reward": reward, "term": heading_term, "details": details,
                "common": {
                    "measured": measured, "terminated": terminated, "truncated": truncated,
                    "state_after": lookahead["state_after"], "action": lookahead["action_env"],
                    "prediction": lookahead["prediction"], "lateral_accel": lookahead["lateral_accel"],
                },
            })

        def reset():
            obs, info = env.reset(seed=EVALUATION_SEED)
            capture("reset", obs, 0.0, False, False, info)

        def rotate(degrees):
            s_m = env.geometry.project(host.agent.position).route_s_m
            path = env.geometry.path
            x_m, y_m = path.position_at(s_m)
            heading = path.heading_at(s_m)
            # Leave enough room for the rotated car's footprint at this outer lane.
            host.agent.set_position((x_m - 0.4 * math.sin(heading), y_m + 0.4 * math.cos(heading)))
            host.agent.set_heading_theta(heading + math.radians(degrees))

        reset()
        for _ in range(ROLLOUT_STEPS):
            capture("approach", *env.step(throttle))
        reset()
        rotate(30)
        capture("stopped_30_degrees", *env.step(zero))

        reset()
        path = env.geometry.path
        s_m = path.total_length - 0.75
        host.agent.set_position(path.position_at(s_m))
        host.agent.set_heading_theta(path.heading_at(s_m) + math.radians(5))
        capture("arrival", *env.step(zero))

        reset()
        rotate(30)
        horizon = host.config["horizon"]
        # Exercise MetaDrive's own horizon check on the next transition.
        agent_id, = host.agents
        host.episode_lengths[agent_id] = horizon - 1
        capture("timeout", *env.step(zero))
        equal(host.episode_lengths[agent_id], horizon, "native horizon counter")
    return rows


def environment_probe(*, arm: str = HEADING) -> dict:
    observation_dim = _observation_dim(arm, CONDITION)
    distances = list(_distances(arm))
    with TemporaryDirectory(prefix="round12-heading-preflight-") as scratch:
        profile = Path(scratch) / "input_profile.toml"
        profile.write_bytes(_profile(arm, CONDITION, TRIAL))
        with use_profile(profile):
            baseline = environment.env_description("X", (MAP_SEED,), SPAWN_SPEED_KMH, **OPTIONS)
            treatment = environment.env_description("X", (MAP_SEED,), SPAWN_SPEED_KMH, **OPTIONS, **HEADING_OPTIONS)
        equal(treatment, {**baseline, "heading_reward": HEADING_REWARD}, "effective environment")
        equal(treatment["route_points"]["distances_m"], distances, "active fixed-distance points")
        control_rows = _trace(profile, heading=False, observation_dim=observation_dim)
        heading_rows = _trace(profile, heading=True, observation_dim=observation_dim)
    for base, test in zip(control_rows, heading_rows, strict=True):
        np.testing.assert_array_equal(base["obs"], test["obs"], err_msg=test["phase"])
        equal(test["common"], base["common"], test["phase"])
        np.testing.assert_allclose(test["reward"], base["reward"] + test["term"], atol=1e-8, rtol=0)
        if test["phase"] == "reset":
            equal((test["details"]["applied"], test["details"]["skip_reason"]), (False, "reset"), "reset")

    by_phase = {row["phase"]: row for row in heading_rows}
    stationary = by_phase["stopped_30_degrees"]
    np.testing.assert_allclose(stationary["term"], -HEADING_WEIGHT * math.pi / 6, atol=2e-6, rtol=0)
    equal(stationary["details"]["applied"], True, stationary["phase"])
    stopped = stationary["common"]["measured"]
    equal(stopped["previous_speed_kmh"], 0.0, stationary["phase"])
    if stopped["speed_kmh"] >= STOP_SPEED_KMH:
        raise ValueError(f"{stationary['phase']}: post-step speed exceeded the stop threshold")
    goal = by_phase["arrival"]
    equal((goal["reward"], goal["term"], goal["details"]["skip_reason"]), (10.0, 0.0, "terminal"), "arrival")
    equal((goal["common"]["terminated"], goal["common"]["truncated"]), (True, False), "arrival flags")
    timeout = by_phase["timeout"]
    equal((timeout["term"], timeout["details"]["skip_reason"]), (0.0, "truncated"), "timeout shaping")
    equal((timeout["common"]["terminated"], timeout["common"]["truncated"]), (False, True), "timeout flags")
    return {
        "arm": arm, "condition": CONDITION, "trial": TRIAL, "direction": DIRECTION, "map_seed": MAP_SEED,
        "heading_reward": HEADING_REWARD, "control_dt_s": baseline["control_dt"],
        "identical_observations": len(heading_rows), "observation_dim": len(heading_rows[0]["obs"]),
        "route_point_distances_m": distances,
        "actual_speed_input_index": SPEED_INDEX, "target_speed_input": False,
        "paired_approach_steps": ROLLOUT_STEPS,
        "applied_heading_steps": sum(row["details"]["applied"] for row in heading_rows),
        "stopped_30_degrees": {**stationary["details"], "speed_kmh": stopped["speed_kmh"]},
        "arrival_reward_points": goal["reward"],
        "timeout": {"reward_points": timeout["reward"], "max_steps": baseline["host"]["horizon"],
                    "heading_reward": timeout["details"]},
    }


def smoke_outputs(trial_root: Path, *, arm: str = HEADING) -> dict:
    run = trial_root / "roach" / DIRECTION
    summary = read(run / "training_summary.json")
    equal((summary["status"], summary["smoke"], summary["checkpoints"]), ("success", True, [256, 512]), trial_root)
    config = read(run / "effective_config.json")["environment"]
    equal((config["arrival_reward_mode"], config["host"]["success_reward"]), ("metadrive", 10.0), trial_root)
    init = _compare_initialization(trial_root, CONDITION, TRIAL, DIRECTION, arm=arm)
    evaluation = trial_root / "evaluation"
    evaluated = []
    for folder, step in ((f"{DIRECTION}-X-{MAP_SEED}-roach-00000256", 256), (f"{DIRECTION}-X-{MAP_SEED}-roach", 512)):
        result = read(evaluation / folder / "result.json")
        equal(result["heading_reward"], HEADING_REWARD, folder)
        equal(result["x_timesteps"], step, folder)
        observation_dim = _observation_dim(arm, CONDITION)
        equal(len(result["initial_observation"]), observation_dim, folder)
        equal(result["route_point_distances_m"], list(_distances(arm)), folder)
        with gzip.open(trial_root / result["step_trace"], "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        amounts = [row["reward_heading"] for row in rows[1:]]
        equal(any(amount < 0.0 for amount in amounts), True, folder)
        np.testing.assert_allclose(result["episodes"][0]["reward_heading"], math.fsum(amounts), rtol=0, atol=1e-8)
        evaluated.append({"checkpoint": step, "model_sha256": result["model_sha256"],
                          "observation_dim": observation_dim, "episode_steps": len(rows) - 1,
                          "heading_reward_points": math.fsum(amounts)})
    return {"arm": arm, "initialization": init, "ordinary_evaluations": evaluated}


def pedal_probe(trial_root: Path) -> dict:
    from evaluation_results import _json_value
    from .round11_followup1_replay import _distance_to_entry, _find_branch
    from .round12_branch import EpisodeSource, load_saved_evaluation
    from .round12_evaluate import _replay

    class StraightApproach:
        def predict(self, _observation, deterministic):
            return np.array([0.0, 1.0], dtype=np.float32), None

    source = EpisodeSource(trial_root, TRIAL, DIRECTION, 512)
    result, ordinary_rows, provenance = load_saved_evaluation(source)
    case = Case(DIRECTION, "X", MAP_SEED, SPAWN_SPEED_KMH, result["stage"], Path(provenance["checkpoint"]),
                0, 0, target_lane_number=TARGET_LANES[DIRECTION], x_timesteps=source.timesteps)
    with use_profile(Path(provenance["profile"])), closing(case.make_env()) as env:
        rows, _, _, _, _ = _rollout(StraightApproach(), env, case, None)
    reference = _json_value(rows)
    branch = _find_branch(reference)
    if branch is None or branch >= len(reference) - 1:
        raise ValueError("The scripted approach did not generate an actionable 30 m state")
    prefix = reference[:branch + 1]
    prefix_digest = sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest()
    _, episode, checks = _replay(
        source, result, prefix, {**provenance, "trace_sha256": prefix_digest}, branch, recorded_prefix=True,
    )
    if checks["recorded_applied_steps"] <= 0:
        raise ValueError("The probe did not exercise the evaluation-only speed pedal")
    return {
        "checkpoint": source.timesteps, "condition": CONDITION, "trial": TRIAL, "direction": DIRECTION,
        "ordinary_smoke_reached_30m": _find_branch(ordinary_rows) is not None,
        "diagnostic_approach_action": [0.0, 1.0], "diagnostic_prefix_sha256": prefix_digest,
        "branch_step": branch, "branch_distance_m": _distance_to_entry(prefix[-1]),
        "speed_pedal_steps": checks["recorded_applied_steps"],
        "maximum_paired_prefix_differences": checks["max_saved_row_differences"],
        "intervention_heading_reward_points": episode["reward_heading"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=(HEADING, COMBINED), default=HEADING)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-smoke-evaluation", action="store_true")
    checks.add_argument("--check-pedal", action="store_true")
    args = parser.parse_args()
    root = COMBINED_SMOKE_OUTPUT if args.arm == COMBINED else SMOKE_OUTPUT
    trial = root / args.arm / CONDITION / TRIAL
    if args.check_smoke_evaluation:
        data, name = smoke_outputs(trial, arm=args.arm), "smoke_evaluation.json"
    elif args.check_pedal:
        if args.arm == COMBINED:
            parser.error("The combined arm uses the ordinary PPO evaluation.")
        data, name = pedal_probe(trial), "pedal_probe.json"
    else:
        data, name = environment_probe(arm=args.arm), "observation_reward.json"
    output = trial / "preflight" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
