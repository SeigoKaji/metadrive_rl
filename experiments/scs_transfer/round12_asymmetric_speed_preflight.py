"""Check Round 12③ against the archived combined arm on the same real transitions."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
import math
from pathlib import Path

import numpy as np

from . import environment
from .evaluate import EVALUATION_SEED
from .round12_extension import CPU_ARCHIVE, HEADING_OPTIONS
from .round12_preflight import OPTIONS, use_profile


def trace(profile: Path, mode: str, coefficient: float) -> list[dict]:
    options = {**OPTIONS, **HEADING_OPTIONS, "speed_reward_mode": mode}
    if mode == "roach_asymmetric":
        options["speed_reward_lambda_over"] = coefficient
    records = []
    with use_profile(profile), closing(environment.make_env("X", (0,), 0.0, **options)) as env:
        def record(label, transition):
            obs, reward, terminated, truncated, info = transition
            data = info["scs_transfer"]
            details = data["speed_reward_details"]
            assert env.observation_space.contains(obs) and obs.shape == (310,)
            assert math.isclose(math.fsum(data["rewards"].values()), reward, abs_tol=1e-8)
            records.append(dict(label=label, obs=obs.copy(), reward=reward,
                                terms=data["rewards"].copy(), ended=(terminated, truncated),
                                speed=details["actual_speed_mps"], target=details["desired_speed_mps"],
                                skip=details["skip_reason"]))

        obs, info = env.reset(seed=EVALUATION_SEED)
        record("reset", (obs, 0.0, False, False, info))
        for _ in range(130):
            transition = env.step(np.array([0.0, 1.0], dtype=np.float32))
            record("approach", transition)
            if transition[2] or transition[3]:
                break
        env.reset(seed=EVALUATION_SEED)
        end = env.geometry.path.total_length - 0.75
        env.unwrapped.agent.set_position(env.geometry.path.position_at(end))
        env.unwrapped.agent.set_heading_theta(env.geometry.path.heading_at(end))
        record("arrival", env.step(np.zeros(2, dtype=np.float32)))
        env.reset(seed=EVALUATION_SEED)
        host = env.unwrapped
        agent_id, = host.agents
        host.episode_lengths[agent_id] = host.config["horizon"] - 1
        record("timeout", env.step(np.zeros(2, dtype=np.float32)))
    return records


def check(coefficient: float) -> dict:
    profile = CPU_ARCHIVE / "round12_combined/data/new/standard_1s/A/input_profile.toml"
    control = trace(profile, "roach", 0.0)
    zero = trace(profile, "roach_asymmetric", 0.0)
    treatment = trace(profile, "roach_asymmetric", coefficient)
    over = under = 0
    max_error = 0.0
    for base, symmetric, asymmetric in zip(control, zero, treatment, strict=True):
        for other in (symmetric, asymmetric):
            np.testing.assert_array_equal(base["obs"], other["obs"])
            for key in ("label", "ended", "speed", "target", "skip"):
                assert base[key] == other[key], key
            for name, value in base["terms"].items():
                if name != "speed":
                    assert other["terms"][name] == value, name
        assert base["terms"]["speed"] == symmetric["terms"]["speed"]
        assert base["reward"] == symmetric["reward"]
        extra = 0.0
        if base["skip"] is None:
            delta_kmh = (base["speed"] - base["target"]) * 3.6
            extra = -0.1 * coefficient * max(0.0, delta_kmh) / 60.0
            over += int(delta_kmh > 0)
            under += int(delta_kmh < 0)
        for actual_delta in (asymmetric["reward"] - base["reward"],
                             asymmetric["terms"]["speed"] - base["terms"]["speed"]):
            max_error = max(max_error, abs(actual_delta - extra))
    assert max_error < 1e-8 and over > 0 and under > 0
    arrival, timeout = treatment[-2:]
    assert arrival["ended"] == (True, False) and arrival["reward"] == 10.0
    assert timeout["ended"] == (False, True)
    return {"condition": "standard_1s", "trial": "A", "direction": "X-R",
            "lambda_over": coefficient, "matched_observations_per_arm": len(control),
            "observation_dim": 310, "ordinary_overspeed_samples": over,
            "ordinary_underspeed_samples": under, "max_increment_error_points": max_error,
            "same_reward_as_control_at_zero": True, "arrival_reward": arrival["reward"],
            "timeout_reward": timeout["reward"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda-over", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.lambda_over)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
