"""Compare standing still with a 15 km/h reference drive under both Round 9 rewards."""

import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path

from .round8_settings import MAP_SEEDS
from .run_round9 import DEFAULT_OUTPUT
from .telemetry import REWARD_TERMS


def run(root: Path) -> None:
    os.environ["SCS_TRANSFER_PROFILE"] = str(root / "input_profile.toml")
    from .evaluate import Case, _rollout
    from .from_rest_control_probe import LOOKAHEAD_M, TARGET_SPEED_KMH, ProbePolicy

    results = []
    for direction, seed in MAP_SEEDS.items():
        for label, steering, pedal in (("stopped", "zero", "zero"), ("tracking_15_kmh", "pursuit", "speed")):
            reference_trace = None
            for mode in ("legacy", "roach"):
                directory = root / mode / direction
                config = json.loads((directory / "effective_config.json").read_text())
                gamma = config["ppo"]["gamma"]
                case = Case(direction, "X", seed, 0, "controls", directory / "final.zip", 0, 0,
                            target_lane_number=2 if direction == "X-R" else 0)
                with closing(case.make_env()) as env:
                    # Both controllers get their actions from the environment state and action bounds.
                    controller = ProbePolicy(env, env, steering, pedal, TARGET_SPEED_KMH, LOOKAHEAD_M)
                    rows, episode, _, reset_observation, _ = _rollout(controller, env, case, None)
                comparable_terms = ("progress", "lateral_accel", "prediction", "terminal")
                matched = (reset_observation, [
                    (r["x_m"], r["y_m"], r["speed_kmh"], r["requested_action"], r["terminated"], r["truncated"],
                     *(r[f"reward_{term}"] for term in comparable_terms)) for r in rows
                ])
                if reference_trace is not None:
                    initial, steps = reference_trace
                    if initial != reset_observation or len(steps) != len(rows):
                        raise RuntimeError(f"Unmatched reference episodes for {direction}, {label}")
                    for actual, expected in zip(matched[1], steps, strict=True):
                        if actual[:6] != expected[:6] or not all(
                            a == b or (a is not None and b is not None and math.isclose(a, b, abs_tol=1e-9))
                            for a, b in zip(actual[6:], expected[6:], strict=True)
                        ):
                            raise RuntimeError(f"Unmatched motion or non-speed rewards for {direction}, {label}")
                reference_trace = matched
                executed = rows[1:]
                sums = {t: math.fsum(r[f"reward_{t}"] for r in executed) for t in REWARD_TERMS}
                discounted = {t: math.fsum(gamma**i * r[f"reward_{t}"] for i, r in enumerate(executed))
                              for t in REWARD_TERMS}
                results.append(dict(direction=direction, mode=mode, controller=label, gamma=gamma,
                                    termination_reason=episode["termination_reason"], success=episode["success"],
                                    episode_steps=len(executed), max_speed_kmh=max(r["speed_kmh"] for r in executed),
                                    sums=sums, discounted=discounted))
    path = root / "controls.json"
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().output_root.resolve())
