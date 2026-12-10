"""Run the two full policy A stages, training one fresh model per scene."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tomllib

from lookahead_learning.checkpoint import resolve_lookahead_config

from .report_assets import write_csv
from .run_policy_a import RECIPE, RECIPES, SCENES, _profile, current_lane_progress, default_output, run_directory


TURN_COHORTS = (("X-R", "X-L"), ("C-1", "C-5", "C-10"))
TURN_SCENES = tuple(scene for cohort in TURN_COHORTS for scene in cohort)
PARTICIPANT_SCENES = ("01", "07")
DEFAULT_JOBS = 4
PASS = "turn_passed_in_target_lane"


def _run(root: Path, scene: str, *, recipe: str = RECIPE) -> None:
    subprocess.run([
        sys.executable, "-B", "-m", "experiments.scs_transfer.run_policy_a",
        "--output-root", str(root), "--recipe", recipe, "--scene", scene, "--resume",
    ], check=True)


def _evaluation_path(root: Path, scene: str, *, recipe: str = RECIPE) -> Path:
    return run_directory(root, scene, smoke=False, recipe=recipe) / "evaluation.json"


def _summary_path(root: Path, stage: int, recipe: str) -> Path:
    full = root / "full"
    return (full if recipe == RECIPE else full / recipe) / f"stage{stage}.csv"


def _result(root: Path, scene: str, *, recipe: str = RECIPE) -> dict:
    path = _evaluation_path(root, scene, recipe=recipe)
    directory = path.parent
    if not path.is_file():
        raise FileNotFoundError(f"{path}: missing completed evaluation")
    result = json.loads(path.read_text(encoding="utf-8"))
    spec = SCENES[scene]
    plan = RECIPES[recipe]
    actual_scene = (result["map_name"], result["map_seed"], result["participant_scene"])
    environment = result["environment"]
    if (
        (result["scene_id"], result["recipe"], result["smoke"]) != (scene, recipe, False)
        or actual_scene != (spec.map_name, spec.map_seed, spec.participant_scene)
        or result["actual_training_transitions"] != plan.checkpoints(smoke=False)[-1]
        or result["evaluation_episodes"] != 1 or result["deterministic"] is not True
        or not current_lane_progress(environment)
    ):
        raise ValueError(f"{path}: evaluation does not match the current-lane run plan for {recipe}")
    lambda_over = environment.get("speed_reward_lambda_over")
    if (environment.get("speed_reward_mode") != plan.speed_reward_mode
            or isinstance(lambda_over, bool) or lambda_over != plan.speed_reward_lambda_over):
        raise ValueError(f"{path}: effective speed_reward_mode or speed_reward_lambda_over differs from {recipe}")
    profile = _profile(smoke=False, recipe=recipe)
    input_profile = tomllib.loads(profile.decode("utf-8"))
    expected_lookahead = resolve_lookahead_config(input_profile["lookahead"])
    if environment.get("lookahead") != expected_lookahead:
        raise ValueError(f"{path}: effective lookahead configuration differs from {recipe}")
    config_path = directory / "training" / scene / "effective_config.json"
    config = config_path.read_bytes()
    saved_config = json.loads(config)
    model = config_path.with_name("final.zip")
    if (
        (directory / "input_profile.toml").read_bytes() != profile
        or sha256(profile).hexdigest() != environment["source"]["sha256"]
        or sha256(config).hexdigest() != result["training_config_sha256"]
        or saved_config.get("recipe", RECIPE) != recipe
        or saved_config["environment"] != environment
        or sha256(model.read_bytes()).hexdigest() != result["model_sha256"]
    ):
        raise ValueError(f"{path}: evaluation does not match the saved profile, training configuration, and model")
    if plan.trial is not None:
        training = input_profile["training"]
        initial_rate = training["learning_rate"]
        rollout_size = plan.rollout_size(smoke=False)
        expected_ppo = {
            "batch_size": plan.batch_size,
            "n_epochs": plan.n_epochs,
            "learning_rate": initial_rate,
            "learning_rate_final": plan.learning_rate_final,
            "learning_rate_schedule": "constant" if initial_rate == plan.learning_rate_final else "linear_by_rollout",
            "num_envs": plan.num_envs,
            "n_steps": plan.n_steps,
            "checkpoint_interval_transitions": rollout_size,
            "planned_rollouts": len(plan.checkpoints(smoke=False)),
            "planned_gradient_updates_per_rollout": rollout_size // plan.batch_size * plan.n_epochs,
        }
        ppo = saved_config.get("ppo", {})
        requested = training["total_timesteps"]
        if (
            saved_config.get("trial") != plan.trial or saved_config.get("smoke") is not False
            or saved_config.get("requested_total_timesteps") != requested
            or saved_config.get("condition", {}).get("requested_total_timesteps") != requested
            or str(ppo.get("device", "")).split(":")[0] != plan.device
            or any(ppo.get(key) != value for key, value in expected_ppo.items())
        ):
            raise ValueError(f"{path}: effective PPO trial, settings, or training budget differs from {recipe}")
    return {**result, "source": str(path)}


def _cohort_results(
    root: Path, scenes: tuple[str, ...], *, train: bool, jobs: int, passed: Callable[[dict], bool], recipe: str,
) -> Iterator[tuple[dict, bool]]:
    pending = deque()
    errors = {}
    failed = False
    for scene in scenes:
        if not _evaluation_path(root, scene, recipe=recipe).is_file():
            pending.append(scene)
            continue
        try:
            result = _result(root, scene, recipe=recipe)
            accepted = passed(result)
        except Exception as exc:
            errors[scene] = exc
            continue
        failed |= not accepted
        yield result, accepted
    if errors:
        first_error = next(scene for scene in scenes if scene in errors)
        raise errors[first_error]
    if failed or not pending:
        return
    if not train:
        raise FileNotFoundError(f"{_evaluation_path(root, pending[0], recipe=recipe)}: missing completed evaluation")

    with ThreadPoolExecutor(max_workers=min(jobs, len(pending))) as pool:
        active = {}
        while active or (pending and not failed):
            ready = [future for future in active if future.done()]
            if not ready:
                while pending and not failed and len(active) < jobs:
                    scene = pending.popleft()
                    active[pool.submit(_run, root, scene, recipe=recipe)] = scene
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                ready = [future for future in active if future in done]
            for future in ready:
                scene = active.pop(future)
                try:
                    future.result()
                    result = _result(root, scene, recipe=recipe)
                    accepted = passed(result)
                except Exception as exc:
                    # Let the other launched scenes finish, and keep their evaluations.
                    errors[scene] = exc
                    failed = True
                    continue
                failed |= not accepted
                yield result, accepted
    if errors:
        first_error = next(scene for scene in scenes if scene in errors)
        raise errors[first_error]


def _turn_passed(result: dict) -> bool:
    if type(result[PASS]) is not bool:
        raise ValueError(f"{result['source']}: missing target-lane turn assessment")
    return result[PASS]


def first_failed_turn(root: Path, *, train: bool, jobs: int = DEFAULT_JOBS, recipe: str = RECIPE) -> str | None:
    rows = {}
    summary = _summary_path(root, 1, recipe)
    for cohort in TURN_COHORTS:
        failed = set()
        for result, accepted in _cohort_results(root, cohort, train=train, jobs=jobs, passed=_turn_passed, recipe=recipe):
            scene = result["scene_id"]
            rows[scene] = {key: result[key] for key in (
                "scene_id", "map_seed", "recipe", PASS, "goal_reached", "termination_reason",
                "actual_training_transitions", "source",
            )}
            if train:
                write_csv(summary, [rows[label] for label in TURN_SCENES if label in rows], ())
            if not accepted:
                failed.add(scene)
        if failed:
            return next(scene for scene in cohort if scene in failed)
    return None


def _participants_passed(result: dict) -> bool:
    return result["outcome"] == "passed_and_reached_goal"


def first_failed_participant_scene(root: Path, *, jobs: int = DEFAULT_JOBS, recipe: str = RECIPE) -> str | None:
    rows = {}
    failed = set()
    summary = _summary_path(root, 2, recipe)
    for result, accepted in _cohort_results(
        root, PARTICIPANT_SCENES, train=True, jobs=jobs, passed=_participants_passed, recipe=recipe,
    ):
        scene = result["scene_id"]
        row = {key: result[key] for key in (
            "scene_id", "map_seed", "recipe", "outcome", "termination_reason", "goal_reached",
            "passed_all_participants", "success", "arrival_lane", "wrong_lane_arrival",
            "minimum_clearance_m", "stopped_before_participant_timeout", "stop_duration_s",
            "crash_vehicle", "crash_human", "out_of_road", "actual_training_transitions", "source",
        )}
        lane_return = result["return_to_start_lane"]
        row["return_distance_from_spawn_m"] = lane_return and lane_return["route_distance_from_spawn_m"]
        row["returned_before_second_participant"] = lane_return and lane_return["before_second_participant"]
        rows[scene] = row
        write_csv(summary, [rows[label] for label in PARTICIPANT_SCENES if label in rows], ())
        if not accepted:
            failed.add(scene)
    return next((scene for scene in PARTICIPANT_SCENES if scene in failed), None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(1, 2), required=True)
    parser.add_argument("--recipe", choices=RECIPES, default=RECIPE)
    parser.add_argument("--jobs", type=int, choices=range(1, DEFAULT_JOBS + 1), default=DEFAULT_JOBS,
                        help="Maximum simultaneous scene jobs in a cohort (default: %(default)s)")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    recipe = args.recipe
    root = (args.output_root or default_output(recipe)).resolve()
    try:
        full = root / "full"
        full.mkdir(parents=True, exist_ok=True)
        with (full / ".stages.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            failed = first_failed_turn(root, train=args.stage == 1, jobs=args.jobs, recipe=recipe)
            if failed is not None:
                summary = _summary_path(root, 1, recipe).relative_to(root)
                parser.exit(1, f"{failed} did not pass the turn in the target lane. See {summary}.\n")
            print(f"All five turns passed with {recipe}.", flush=True)
            if args.stage == 2:
                failed = first_failed_participant_scene(root, jobs=args.jobs, recipe=recipe)
                if failed is not None:
                    summary = _summary_path(root, 2, recipe).relative_to(root)
                    parser.exit(1, f"{failed} did not pass all participants and reach the goal. See {summary}.\n")
    except (FileNotFoundError, BlockingIOError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
