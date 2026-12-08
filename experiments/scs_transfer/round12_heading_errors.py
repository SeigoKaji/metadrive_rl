"""Summarize archived heading errors with equal weight for each evaluated rollout.

For each scope, take the median absolute yaw error in each rollout, then take
the median across those rollouts. Only executed, nonterminal, nontruncated
steps with recoverable heading angles contribute. ``moving`` means strictly
above 1 km/h. ``moving_on_curve`` also requires the recorded physical footprint
of the target curved road, which includes its adjacent same-direction lanes.
Rollouts without samples contribute to episode counts and have no median.
The pedal evaluation includes the PPO prefix and unchanged rollouts when the
30 m intervention did not apply. Curve and stop counts use the entire episode.
Use trial ``all`` for the combined A/D cohort. The A and D rows give its parts.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import csv
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
from statistics import median

from lookahead_learning.geometry import angle_difference
from project_paths import OUTPUT_DIR, PROJECT_ROOT

from .evaluate import Case
from .geometry import RouteGeometry
from .report_assets import write_csv
from .round8_settings import CHECKPOINTS, MAP_SEEDS
from .round12_preflight import use_profile
from .round12_report import ORDINARY, TARGET_SPEED
from .run_round9 import TARGET_LANES
from .telemetry import STOP_SPEED_KMH


DEFAULT_EPISODES = OUTPUT_DIR / "round12_extension/comparison_inputs/heading/episodes.csv"
SCOPES = {
    "all_normal": "通常ステップの全区間",
    "moving": "通常ステップのうち実速度が1 km/hを超える区間",
    "moving_on_curve": "通常ステップのうち実速度が1 km/hを超え、目標カーブの路面上にいる区間",
}
GROUP_COLUMNS = ("condition", "direction", "trial", "controller", "period", "arm", "scope")
CHECK_TOLERANCE_RAD = 1e-10


@dataclass(frozen=True)
class HeadingTrace:
    scope_samples: dict[str, tuple[int, float | None]]
    reached_curve_footprint: bool
    invalid_normal_steps: int
    checked_diagnostic_steps: int
    diagnostic_peak_error_rad: float | None


def _load_geometry(row: dict[str, str]) -> RouteGeometry:
    """Restore the exact reset route using the control configuration and profile."""
    direction = row["direction"]
    seed = MAP_SEEDS[direction]
    config = PROJECT_ROOT / row["control_effective_config"]
    profile = config.parents[2] / "input_profile.toml"
    case = Case(direction, "X", seed, 0, "comparison_x", config.with_name("final.zip"), 0, 0)
    with use_profile(profile), closing(case.make_env()) as env:
        env.reset(seed=seed)
        geometry = env.geometry
        if geometry.lane_index[-1] != TARGET_LANES[direction]:
            raise ValueError(f"{config}: the restored route has the wrong starting lane")
        return geometry


def _angles(row: dict, geometry: RouteGeometry) -> tuple[float, float] | None:
    distance = row["route_s_m"]
    yaw = row["heading_rad"]
    if distance is None or yaw is None or not (math.isfinite(distance) and math.isfinite(yaw)):
        return None
    try:
        reference = geometry.path.heading_at(distance)
    except ValueError:
        return None
    return reference, angle_difference(yaw, reference)


def _compare_diagnostic(row: dict, angles: tuple[float, float] | None, location: str) -> float | None:
    details = row["heading_reward_details"]
    if details["applied"] != (angles is not None):
        raise ValueError(f"{location}: rebuilt heading validity differs from the treatment diagnostic")
    if angles is None:
        return None
    reference, error = angles
    peak = max(abs(angle_difference(rebuilt, details[field])) for field, rebuilt in (
        ("heading_ref_rad", reference), ("heading_error_rad", error), ("ego_heading_rad", row["heading_rad"]),
    ))
    if peak > CHECK_TOLERANCE_RAD:
        raise ValueError(f"{location}: rebuilt heading angles differ from the recorded diagnostic by {peak} rad")
    return peak


def _read_trace(path: Path, geometry: RouteGeometry, direction: str, treatment: bool) -> HeadingTrace:
    scoped_errors = {scope: [] for scope in SCOPES}
    reached, invalid, checked, peak = False, 0, 0, None
    seed = MAP_SEEDS[direction]
    index = -1
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for index, line in enumerate(source):
            row = json.loads(line)
            location = f"{path}, step {index}"
            if (row["step"] != index or row["map_seed"] != seed
                    or not math.isclose(row["turn_start_s_m"], geometry.turn_start_m, rel_tol=0, abs_tol=1e-8)
                    or not math.isclose(row["turn_end_s_m"], geometry.turn_end_m, rel_tol=0, abs_tol=1e-8)):
                raise ValueError(f"{location}: saved route differs from the restored target geometry")
            reached |= row["turn_footprint"]
            if (index == 0 or row["terminated"] or row["truncated"]
                    or row["speed_reward_details"]["skip_reason"] == "terminal"):
                continue
            angles = _angles(row, geometry)
            if treatment:
                difference = _compare_diagnostic(row, angles, location)
                if difference is not None:
                    checked += 1
                    peak = max(peak or 0.0, difference)
            if angles is None:
                invalid += 1
                continue
            error_deg = math.degrees(abs(angles[1]))
            scoped_errors["all_normal"].append(error_deg)
            if row["speed_kmh"] > STOP_SPEED_KMH:
                scoped_errors["moving"].append(error_deg)
                if row["turn_footprint"]:
                    scoped_errors["moving_on_curve"].append(error_deg)
    if index < 1:
        raise ValueError(f"{path}: no executed transitions in the saved trace")
    samples = {scope: (len(errors), median(errors) if errors else None) for scope, errors in scoped_errors.items()}
    return HeadingTrace(samples, reached, invalid, checked, peak)


def _summarize(cohort: list[tuple[dict[str, str], HeadingTrace]], scope: str) -> dict:
    samples = [trace.scope_samples[scope] for _, trace in cohort]
    rollout_medians = [value for _, value in samples if value is not None]
    differences = [trace.diagnostic_peak_error_rad for _, trace in cohort if trace.diagnostic_peak_error_rad is not None]
    return {
        "scope_ja": SCOPES[scope],
        "episodes_total": len(cohort),
        "episodes_with_valid_steps": len(rollout_medians),
        "steps_with_valid_angles": sum(count for count, _ in samples),
        "median_of_episode_median_abs_heading_error_deg": median(rollout_medians) if rollout_medians else None,
        "episodes_reached_curve_footprint": sum(trace.reached_curve_footprint for _, trace in cohort),
        "episodes_stopped_until_timeout": sum(row["stopped_until_timeout"] == "True" for row, _ in cohort),
        "episodes_with_pedal_intervention": sum(row["intervention_applied"] == "True" for row, _ in cohort),
        "invalid_all_normal_steps": sum(trace.invalid_normal_steps for _, trace in cohort),
        "checked_all_normal_treatment_diagnostic_steps": sum(trace.checked_diagnostic_steps for _, trace in cohort),
        "max_all_normal_treatment_diagnostic_difference_rad": max(differences, default=None),
    }


def write_heading_errors(episodes_csv: Path, destination: Path) -> None:
    geometries = {}
    measurements = {}
    cohorts = defaultdict(list)
    seen = set()
    with episodes_csv.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            condition, direction, trial, controller, arm = (row[key] for key in GROUP_COLUMNS[:4] + ("arm",))
            step = int(row["x_timesteps"])
            if (row["phase"] != "heading" or direction not in MAP_SEEDS or trial not in {"A", "D"}
                    or controller not in {ORDINARY, TARGET_SPEED} or arm not in {"control", "treatment"}
                    or step not in CHECKPOINTS or not row["step_trace"]):
                raise ValueError(f"{episodes_csv}: unexpected heading comparison row {row['case_id']}")
            episode = (condition, direction, trial, controller, arm, step)
            if episode in seen:
                raise ValueError(f"{episodes_csv}: duplicate evaluation {episode}")
            seen.add(episode)
            if direction not in geometries:
                geometries[direction] = _load_geometry(row)
            path = PROJECT_ROOT / row["step_trace"]
            trace_key = (path, direction, arm)
            if trace_key not in measurements:
                measurements[trace_key] = _read_trace(path, geometries[direction], direction, arm == "treatment")
            period = "final" if step == CHECKPOINTS[-1] else "intermediate"
            for selected_trial in (trial, "all"):
                key = (condition, direction, selected_trial, controller, period, arm)
                cohorts[key].append((row, measurements[trace_key]))

    if not cohorts:
        raise ValueError(f"{episodes_csv}: no heading evaluations")
    rows = [
        dict(zip(GROUP_COLUMNS, (*key, scope), strict=True)) | _summarize(cohort, scope)
        for key, cohort in sorted(cohorts.items())
        for scope in SCOPES
    ]
    write_csv(destination, rows, GROUP_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, default=DEFAULT_EPISODES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    write_heading_errors(args.episodes, args.output or args.episodes.with_name("heading_errors.csv"))


if __name__ == "__main__":
    main()
