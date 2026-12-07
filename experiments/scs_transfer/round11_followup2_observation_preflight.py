"""Check the Round 11 follow-up observation with paired MetaDrive rollouts."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from lookahead_learning.geometry import project_to_path
from project_paths import OUTPUT_DIR, PROJECT_ROOT

from . import environment
from .round8_settings import MAP_SEEDS
from .run_round10_lookahead import ENVIRONMENT_OPTIONS
from .run_round11 import CPU_LOOKAHEAD_OUTPUT, CPU_STANDARD_OUTPUT


CONTROL_ROOTS = {
    "standard_1s": CPU_STANDARD_OUTPUT,
    "single_5s_w002": CPU_LOOKAHEAD_OUTPUT,
    "multi_1to5s_w005": CPU_LOOKAHEAD_OUTPUT,
}
OUTPUT = OUTPUT_DIR / "round11_followup2_cpu_metadrive/preflight/observation.json"


def _expected_target(profile, state):
    projection = project_to_path(profile.path, state["position_xy"])
    if not projection.valid:
        assert projection.reason == "ambiguous_projection", projection
        return np.float32(0.0), projection.reason
    desired = profile.target_at(projection.s_proj)[0]
    return np.float32(desired / profile.max_speed_mps), None


def _trace(seed, options, *, enabled):
    rows = []
    pre_action_matches = changed_on_approach = dense_matches = skips = 0
    with closing(environment.make_env("X", (seed,), 0, target_speed_observation=enabled, **options)) as env:
        raw = env.unwrapped

        def record(observation, reward, terminated, truncated, info):
            nonlocal dense_matches, skips
            assert env.observation_space.contains(observation)
            state = info["lookahead_learning"]["state_after"]
            measured = dict(info["scs_transfer"])
            if enabled:
                target, skip = _expected_target(raw.roach_speed_profile, state)
                assert observation[-1] == target == measured.pop("target_speed_observation")
                assert measured.pop("target_speed_observation_skip_reason", None) == skip
                skips += int(skip is not None)
                desired = measured["speed_reward_details"]["desired_speed_mps"]
                if desired is not None:
                    assert target == np.float32(desired / raw.roach_speed_profile.max_speed_mps)
                    dense_matches += 1
            rows.append((observation, reward, terminated, truncated, measured, state))

        observation, info = env.reset(seed=0)
        record(observation, 0.0, False, False, info)
        reset_target = float(observation[-1]) if enabled else None
        for _ in range(raw.config["horizon"]):
            prior_observation = observation
            prior_state = info["lookahead_learning"]["state_after"]
            observation, reward, terminated, truncated, info = env.step(np.array([0.0, 1.0], dtype=np.float32))
            before = info["lookahead_learning"]["state_before"]
            assert before == prior_state
            record(observation, reward, terminated, truncated, info)
            if enabled:
                assert prior_observation[-1] == _expected_target(raw.roach_speed_profile, before)[0]
                pre_action_matches += 1
                if (info["scs_transfer"]["reference_s_m"] < env.geometry.turn_start_m
                        and observation[-1] < prior_observation[-1]):
                    changed_on_approach += 1
            if terminated or truncated:
                break
        assert terminated or truncated
        approach_steps = len(rows) - 1
        terminal_reward = reward
        terminal_target = float(observation[-1]) if enabled else None
        if enabled:
            assert changed_on_approach > 0 and dense_matches > 0

        observation, info = env.reset(seed=0)
        record(observation, 0.0, False, False, info)
        if enabled:
            assert observation[-1] == reset_target
        # Exercise the real MetaDrive arrival branch by placing the ego near
        # the route end. This check does not stand in for a policy rollout.
        path = env.geometry.path
        s_m = path.total_length - 0.75
        raw.agent.set_position(path.position_at(s_m))
        raw.agent.set_heading_theta(path.heading_at(s_m))
        observation, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        assert terminated and not truncated and raw._is_arrive_destination(raw.agent)
        assert reward == raw.config["success_reward"] == info["scs_transfer"]["rewards"]["terminal"] == 10.0
        record(observation, reward, terminated, truncated, info)
        return rows, {
            "paired_rollout_steps": approach_steps,
            "pre_action_state_matches": pre_action_matches,
            "target_decreases_before_entry": changed_on_approach,
            "dense_reward_target_matches": dense_matches,
            "fallback_states": skips,
            "reset_target_normalized": reset_target,
            "terminal_target_normalized": terminal_target,
            "terminal_reward": terminal_reward,
            "placed_arrival_probe_target_normalized": float(observation[-1]) if enabled else None,
            "placed_arrival_probe_reward": reward,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    options = {**ENVIRONMENT_OPTIONS, "arrival_reward_enabled": True, "arrival_reward_mode": "metadrive"}
    results = []
    for condition, root in CONTROL_ROOTS.items():
        profile = root / condition / "A/input_profile.toml"
        assert profile.read_bytes() == (profile.parent.parent / "D/input_profile.toml").read_bytes()
        environment.BASE_PROFILE = profile
        environment.base_selection.cache_clear()
        for direction, seed in MAP_SEEDS.items():
            baseline = environment.env_description("X", (seed,), 0, **options)
            treatment = environment.env_description("X", (seed,), 0, target_speed_observation=True, **options)
            assert treatment.pop("target_speed_observation") is True
            old_space = baseline.pop("observation_space")
            new_space = treatment.pop("observation_space")
            assert new_space["shape"] == [old_space["shape"][0] + 1]
            assert new_space["low"] == [*old_space["low"], 0.0]
            assert new_space["high"] == [*old_space["high"], 1.0]
            assert new_space["dtype"] == old_space["dtype"] == "float32"
            assert baseline == treatment
            control, _ = _trace(seed, options, enabled=False)
            variant, checks = _trace(seed, options, enabled=True)
            for (base_obs, *base_data), (new_obs, *new_data) in zip(control, variant, strict=True):
                np.testing.assert_array_equal(base_obs, new_obs[:-1])
                assert base_data == new_data
            results.append({
                "condition": condition, "direction": direction, "map_seed": seed, "reset_seed": 0,
                "profile": str(profile.relative_to(PROJECT_ROOT)),
                "profile_sha256": baseline["source"]["sha256"],
                "control_observation_dim": old_space["shape"][0],
                "feature_observation_dim": new_space["shape"][0],
                "normalization_limit_kmh": baseline["speed_reward_reference_kmh"],
                "identical_observation_prefix_and_reward_states": len(control),
                **checks,
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
