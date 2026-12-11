"""Run the gated policy A stages or the independent static-participant study."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
from hashlib import file_digest, sha256
from html import escape
import json
from os.path import relpath
from pathlib import Path
import subprocess
import sys
import tomllib

from lookahead_learning.checkpoint import resolve_lookahead_config
from input_attribution.reporting import _write_text
from project_paths import OUTPUT_DIR

from .report_assets import write_csv
from .round8_settings import REQUESTED_TIMESTEPS
from .run_policy_a import (
    DEFAULT_STATIC_MAP, PARTICIPANT_COLLISION_KEYS, RECIPE, RECIPE_TRIAL_D, RECIPE_ZHANG, RECIPES, STATIC_GIF_NAME,
    STATIC_MAPS, _profile, current_lane_progress, default_output, environment_options, run_directory, scene_spec,
)


TURN_COHORTS = (("X-R", "X-L"), ("C-1", "C-5", "C-10"))
TURN_SCENES = tuple(scene for cohort in TURN_COHORTS for scene in cohort)
PARTICIPANT_SCENES = ("01", "02", "07")
STATIC_STUDY_OUTPUT = OUTPUT_DIR / "policy_a_static_s_010207"
LEGACY_STATIC_STUDY_OUTPUT = OUTPUT_DIR / "policy_a_static_d_010207"
DEFAULT_JOBS = 4
PASS = "turn_passed_in_target_lane"


def _run(root: Path, scene: str, *, recipe: str = RECIPE, smoke: bool = False,
         participant_collision_penalty: float | None = None, static_map: str = DEFAULT_STATIC_MAP,
         evaluate_only: bool = False) -> None:
    command = [
        sys.executable, "-B", "-m", "experiments.scs_transfer.run_policy_a",
        "--output-root", str(root), "--recipe", recipe, "--scene", scene, "--resume",
    ]
    if smoke:
        command.append("--smoke")
    if participant_collision_penalty is not None:
        command.extend(["--participant-collision-penalty", str(participant_collision_penalty)])
    if static_map != DEFAULT_STATIC_MAP:
        command.extend(["--static-map", static_map])
    if evaluate_only:
        command.append("--evaluate-only")
    subprocess.run(command, check=True)


def _evaluation_path(root: Path, scene: str, *, recipe: str = RECIPE, smoke: bool = False) -> Path:
    return run_directory(root, scene, smoke=smoke, recipe=recipe) / "evaluation.json"


def _summary_path(root: Path, stage: int, recipe: str) -> Path:
    full = root / "full"
    return (full if recipe == RECIPE else full / recipe) / f"stage{stage}.csv"


def _result(root: Path, scene: str, *, recipe: str = RECIPE, smoke: bool = False,
            participant_collision_penalty: float | None = None, static_map: str = DEFAULT_STATIC_MAP) -> dict:
    path = _evaluation_path(root, scene, recipe=recipe, smoke=smoke)
    directory = path.parent
    if not path.is_file():
        raise FileNotFoundError(f"{path}: missing completed evaluation")
    result = json.loads(path.read_text(encoding="utf-8"))
    spec = scene_spec(scene, static_map)
    plan = RECIPES[recipe]
    actual_scene = (result["map_name"], result["map_seed"], result["participant_scene"])
    environment = result["environment"]
    if (
        (result["scene_id"], result["recipe"], result["smoke"]) != (scene, recipe, smoke)
        or actual_scene != (spec.map_name, spec.map_seed, spec.participant_scene)
        or result["actual_training_transitions"] != plan.checkpoints(smoke)[-1]
        or result["evaluation_episodes"] != 1 or result["deterministic"] is not True
        or environment.get("avoidance_reference") != environment_options(recipe).get("avoidance_reference")
        or not current_lane_progress(environment)
    ):
        raise ValueError(f"{path}: evaluation does not match the current-lane run plan for {recipe}")
    lambda_over = environment.get("speed_reward_lambda_over")
    if (environment.get("speed_reward_mode") != plan.speed_reward_mode
            or isinstance(lambda_over, bool) or lambda_over != plan.speed_reward_lambda_over):
        raise ValueError(f"{path}: effective speed_reward_mode or speed_reward_lambda_over differs from {recipe}")
    profile = _profile(smoke, recipe=recipe, participant_scene=spec.participant_scene,
                       participant_collision_penalty=participant_collision_penalty)
    if participant_collision_penalty is not None:
        key = PARTICIPANT_COLLISION_KEYS[scene]
        if (environment["host"].get(key) != participant_collision_penalty
                or environment["host"].get(key.removesuffix("_penalty") + "_done") is not True):
            raise ValueError(f"{path}: effective {key} or terminal flag differs from the requested study")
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
        rollout_size = plan.rollout_size(smoke)
        expected_ppo = {
            "batch_size": plan.batch_size,
            "n_epochs": plan.n_epochs,
            "learning_rate": initial_rate,
            "learning_rate_final": plan.learning_rate_final,
            "learning_rate_schedule": "constant" if initial_rate == plan.learning_rate_final else "linear_by_rollout",
            "num_envs": plan.num_envs,
            "n_steps": plan.smoke_n_steps if smoke else plan.n_steps,
            "checkpoint_interval_transitions": rollout_size,
            "planned_rollouts": len(plan.checkpoints(smoke)),
            "planned_gradient_updates_per_rollout": rollout_size // plan.batch_size * plan.n_epochs,
        }
        ppo = saved_config.get("ppo", {})
        requested = training["total_timesteps"]
        if (
            saved_config.get("trial") != plan.trial or saved_config.get("smoke") is not smoke
            or saved_config.get("requested_total_timesteps") != requested
            or saved_config.get("condition", {}).get("requested_total_timesteps") != REQUESTED_TIMESTEPS
            or str(ppo.get("device", "")).split(":")[0] != plan.device
            or any(ppo.get(key) != value for key, value in expected_ppo.items())
        ):
            raise ValueError(f"{path}: effective PPO trial, settings, or training budget differs from {recipe}")
    return {**result, "source": str(path)}


def _has_static_gif(result: dict, directory: Path) -> bool:
    if result.get("gif") != STATIC_GIF_NAME:
        return False
    metadata = result.get("gif_metadata")
    if not isinstance(metadata, dict) or metadata.get("correspondence") != "verified":
        return False
    gif_path = directory / STATIC_GIF_NAME
    if not gif_path.is_file():
        return False
    try:
        with gif_path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest() == metadata.get("sha256")
    except FileNotFoundError:
        return False


def _cohort_results(
    root: Path, scenes: tuple[str, ...], *, train: bool, jobs: int, passed: Callable[[dict], bool], recipe: str,
    smoke: bool = False, stop_on_nonpass: bool = True, participant_collision_penalty: float | None = None,
    static_map: str = DEFAULT_STATIC_MAP, evaluate_only: bool = False, require_gif: bool = False,
) -> Iterator[tuple[dict, bool]]:
    result_options = {"recipe": recipe, "smoke": smoke}
    if participant_collision_penalty is not None:
        result_options["participant_collision_penalty"] = participant_collision_penalty
    if static_map != DEFAULT_STATIC_MAP:
        result_options["static_map"] = static_map
    run_options = dict(result_options)
    if evaluate_only:
        run_options["evaluate_only"] = True
    pending = deque()
    errors = {}
    failed = False
    for scene in scenes:
        path = _evaluation_path(root, scene, recipe=recipe, smoke=smoke)
        if not path.is_file():
            pending.append(scene)
            continue
        try:
            result = _result(root, scene, **result_options)
            if require_gif and not _has_static_gif(result, path.parent):
                # The cached evaluation has already been checked against its
                # completed model. Repair media even if the drive failed a gate.
                _run(root, scene, **{**run_options, "evaluate_only": True})
                result = _result(root, scene, **result_options)
                if not _has_static_gif(result, path.parent):
                    raise ValueError(f"{path.parent}: missing or invalid evaluation GIF")
            accepted = passed(result)
        except Exception as exc:
            errors[scene] = exc
            continue
        failed |= stop_on_nonpass and not accepted
        yield result, accepted
    if errors:
        first_error = next(scene for scene in scenes if scene in errors)
        raise errors[first_error]
    if failed or not pending:
        return
    if not train:
        path = _evaluation_path(root, pending[0], recipe=recipe, smoke=smoke)
        raise FileNotFoundError(f"{path}: missing completed evaluation")

    with ThreadPoolExecutor(max_workers=min(jobs, len(pending))) as pool:
        active = {}
        while active or (pending and not failed):
            ready = [future for future in active if future.done()]
            if not ready:
                while pending and not failed and len(active) < jobs:
                    scene = pending.popleft()
                    active[pool.submit(_run, root, scene, **run_options)] = scene
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                ready = [future for future in active if future in done]
            for future in ready:
                scene = active.pop(future)
                try:
                    future.result()
                    result = _result(root, scene, **result_options)
                    directory = _evaluation_path(root, scene, recipe=recipe, smoke=smoke).parent
                    if require_gif and not _has_static_gif(result, directory):
                        raise ValueError(f"{directory}: missing or invalid evaluation GIF")
                    accepted = passed(result)
                except Exception as exc:
                    # Let the other launched scenes finish, and keep their evaluations.
                    errors[scene] = exc
                    failed = True
                    continue
                failed |= stop_on_nonpass and not accepted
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
    if "acceptance_passed" in result:
        return bool(result["acceptance_passed"])
    return result["outcome"] == "passed_and_reached_goal" and not any(
        result.get(flag, False) for flag in ("crash_vehicle", "crash_object", "crash_human", "out_of_road")
    )


def _participant_row(result: dict, summary: Path, evaluation_directory: Path) -> dict:
    row = {key: result[key] for key in (
        "scene_id", "map_name", "map_seed", "recipe", "outcome", "termination_reason", "goal_reached",
        "passed_all_participants", "success", "arrival_lane", "wrong_lane_arrival",
        "minimum_clearance_m", "stopped_before_participant_timeout", "stop_duration_s",
        "crash_vehicle", "crash_human", "out_of_road", "episode_length", "actual_training_transitions", "source",
    )}
    row["acceptance_passed"] = _participants_passed(result)
    row["ever_contact"] = result.get("ever_contact", bool(row["crash_vehicle"] or row["crash_human"]))
    row["crash_object"] = result.get("crash_object")
    lane_return = result["return_to_start_lane"]
    row["return_distance_from_spawn_m"] = lane_return and lane_return["route_distance_from_spawn_m"]
    row["returned_before_second_participant"] = lane_return and lane_return["before_second_participant"]
    row["passed_in_start_lane"] = result.get("passed_in_start_lane")
    if result["recipe"] == RECIPE_ZHANG:
        row["planned_minimum_clearance_m"] = result["planned_minimum_clearance_m"]
        row["avoidance_task_success"] = result["avoidance_task_success"]
    pass_lane_index = result["participants"][0].get("pass_lane_index") if result["scene_id"] == "02" else None
    row["pass_lane"] = pass_lane_index[-1] if pass_lane_index else None
    if result.get("gif") == STATIC_GIF_NAME:
        row["gif"] = Path(relpath(evaluation_directory / STATIC_GIF_NAME, start=summary.parent)).as_posix()
    return row


def first_failed_participant_scene(root: Path, *, jobs: int = DEFAULT_JOBS, recipe: str = RECIPE,
                                   static_map: str = DEFAULT_STATIC_MAP) -> str | None:
    rows = {}
    failed = set()
    summary = _summary_path(root, 2, recipe)
    for result, accepted in _cohort_results(
        root, PARTICIPANT_SCENES, train=True, jobs=jobs, passed=_participants_passed, recipe=recipe,
        static_map=static_map, require_gif=True,
    ):
        scene = result["scene_id"]
        directory = _evaluation_path(root, scene, recipe=recipe).parent
        rows[scene] = _participant_row(result, summary, directory)
        write_csv(summary, [rows[label] for label in PARTICIPANT_SCENES if label in rows], ())
        if not accepted:
            failed.add(scene)
    return next((scene for scene in PARTICIPANT_SCENES if scene in failed), None)


def _write_static_gallery(path: Path, rows: list[dict], *, static_map: str, smoke: bool) -> None:
    labels = {"01": "停止車1台", "02": "歩行者1人", "07": "停止車2台"}
    outcomes = {
        "success": "ゴール到達",
        "wrong_lane_arrival": "別車線で到達",
        "crash_vehicle": "車両と衝突",
        "crash_human": "歩行者と衝突",
        "out_of_road": "道路外",
        "max_step_truncation": "時間切れ",
        "time_limit_truncation": "時間切れ",
        "stopped_before_participant_timeout": "参加者の手前で停止",
    }
    budget = "短い動作確認" if smoke else "本学習"
    title = f"静止参加者の評価・地図 {static_map}・{budget}"
    cards = []
    for row in rows:
        scene = row["scene_id"]
        label = f"{scene} {labels[scene]}"
        gif = escape(row["gif"])
        reason = row["outcome"] if row["stopped_before_participant_timeout"] else row["termination_reason"]
        outcome = escape(outcomes.get(reason, reason))
        clearance = row["minimum_clearance_m"]
        clearance_text = f"{clearance:.2f} m" if clearance is not None else "未計測"
        cards.append(
            f'<section><h2>{label}</h2><p>{outcome} ・ 最小間隔 {clearance_text}'
            f' ・ <a href="{scene}/evaluation.json">評価記録</a></p>'
            f'<a href="{gif}"><img src="{gif}" alt="{label}の評価走行" loading="lazy"></a></section>'
        )
    _write_text(path, f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
body{{margin:2rem auto;padding:0 1rem;max-width:1120px;font:1rem/1.5 system-ui,sans-serif;color:#202935}}
section{{margin:2rem 0}}img{{display:block;max-width:100%;height:auto;border:1px solid #d0d6de}}
</style>
<h1>{title}</h1>
<p>シード0。学習に使ったシーンで最終モデルを評価。<a href="static_evaluations.csv">評価一覧のCSV</a></p>
{"".join(cards)}
</html>
""")


def run_static_study(root: Path, *, smoke: bool, jobs: int = DEFAULT_JOBS, recipe: str = RECIPE_TRIAL_D,
                     participant_collision_penalty: float | None = None, static_map: str = DEFAULT_STATIC_MAP,
                     evaluate_only: bool = False) -> Path:
    penalty_options = {} if participant_collision_penalty is None else {
        "participant_collision_penalty": participant_collision_penalty,
    }
    if not smoke and not evaluate_only:
        for scene in PARTICIPANT_SCENES:
            _result(root, scene, recipe=recipe, smoke=True, static_map=static_map, **penalty_options)

    summary = root / ("smoke" if smoke else "full") / recipe / "static_evaluations.csv"
    rows = {}
    for result, _ in _cohort_results(
        root, PARTICIPANT_SCENES, train=True, jobs=jobs, passed=_participants_passed,
        recipe=recipe, smoke=smoke, stop_on_nonpass=False, static_map=static_map, evaluate_only=evaluate_only,
        require_gif=True, **penalty_options,
    ):
        scene = result["scene_id"]
        directory = _evaluation_path(root, scene, recipe=recipe, smoke=smoke).parent
        rows[scene] = _participant_row(result, summary, directory)
        write_csv(summary, [rows[scene] for scene in PARTICIPANT_SCENES if scene in rows], ())
    _write_static_gallery(summary.with_name("index.html"), [rows[scene] for scene in PARTICIPANT_SCENES],
                          static_map=static_map, smoke=smoke)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", type=int, choices=(1, 2))
    mode.add_argument("--static-study", action="store_true", help="Run only scenes 01, 02, and 07 with Round 13 trial D")
    parser.add_argument("--smoke", action="store_true", help="Use the short training budget with --static-study")
    parser.add_argument("--recipe", choices=RECIPES)
    parser.add_argument("--jobs", type=int, choices=range(1, DEFAULT_JOBS + 1), default=DEFAULT_JOBS,
                        help="Maximum simultaneous scene jobs in a cohort (default: %(default)s)")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--participant-collision-penalty", type=float,
                        help="Terminal penalty magnitude for the participant in each static scene")
    parser.add_argument("--static-map", choices=STATIC_MAPS,
                        help=f"Map for the static scenes (default: {DEFAULT_STATIC_MAP})")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Evaluate completed static runs without training")
    args = parser.parse_args()
    if args.participant_collision_penalty is not None and not args.static_study:
        parser.error("--participant-collision-penalty requires --static-study")
    if args.smoke and not args.static_study:
        parser.error("--smoke requires --static-study")
    if args.evaluate_only and not args.static_study:
        parser.error("--evaluate-only requires --static-study")
    if args.static_map is not None and args.stage == 1:
        parser.error("--static-map requires --static-study or --stage 2")
    if args.static_study and args.recipe not in (None, RECIPE_TRIAL_D, RECIPE_ZHANG):
        parser.error(f"--static-study requires {RECIPE_TRIAL_D} or {RECIPE_ZHANG}")
    if args.recipe == RECIPE_ZHANG and not args.static_study:
        parser.error(f"{RECIPE_ZHANG} requires --static-study")
    recipe = args.recipe or (RECIPE_TRIAL_D if args.static_study else RECIPE)
    static_map = args.static_map or DEFAULT_STATIC_MAP
    default_root = default_output(recipe)
    if recipe == RECIPE_ZHANG:
        default_root /= f"static_{static_map.lower()}"
    elif args.static_study:
        default_root = STATIC_STUDY_OUTPUT if static_map == DEFAULT_STATIC_MAP else LEGACY_STATIC_STUDY_OUTPUT
    if args.participant_collision_penalty is not None:
        default_root /= f"participant_collision_penalty_{args.participant_collision_penalty!r}"
    root = (args.output_root or default_root).resolve()
    try:
        full = root / "full"
        full.mkdir(parents=True, exist_ok=True)
        with (full / ".stages.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.static_study:
                summary = run_static_study(root, smoke=args.smoke, jobs=args.jobs, recipe=recipe,
                                           participant_collision_penalty=args.participant_collision_penalty,
                                           static_map=static_map, evaluate_only=args.evaluate_only)
                print(f"Completed static study with {recipe}. See {summary.with_name('index.html')}.", flush=True)
                return
            failed = first_failed_turn(root, train=args.stage == 1, jobs=args.jobs, recipe=recipe)
            if failed is not None:
                summary = _summary_path(root, 1, recipe).relative_to(root)
                parser.exit(1, f"{failed} did not pass the turn in the target lane. See {summary}.\n")
            print(f"All five turns passed with {recipe}.", flush=True)
            if args.stage == 2:
                failed = first_failed_participant_scene(root, jobs=args.jobs, recipe=recipe, static_map=static_map)
                if failed is not None:
                    summary = _summary_path(root, 2, recipe).relative_to(root)
                    parser.exit(1, f"{failed} did not pass all participants and reach the goal. See {summary}.\n")
    except (FileNotFoundError, BlockingIOError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
