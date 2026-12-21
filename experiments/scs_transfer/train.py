"""Run and resume the matched SCS-to-SXS PPO training conditions."""

from __future__ import annotations

import argparse
import csv
import fcntl
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import fmean
import sys
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import SubprocVecEnv, unwrap_vec_normalize

from configs.experiment_config import PPO_COMMON_SCALAR_KEYS
from evaluation_results import _termination_reason
from lookahead_learning.checkpoint import set_lookahead_model_metadata, validate_lookahead_model_metadata
from train import _runtime_versions, _sha256_file, _write_json

from . import round6_settings, round8_settings
from .environment import (
    ASYMMETRIC_SPEED_REWARD_MODE, BASE_PROFILE, MAX_SPEED_KMH, REWARD_KEYS, SPEED_REWARD_MODES,
    SPEED_REWARD_REFERENCE_KMH, base_selection, env_description, make_env,
)
from .geometry import STRAIGHT_MAPS
from .heading import HEADING_MODES, heading_reward_config, resolve_heading_mode
from .round12_heading_calibration import HEADING_WEIGHT


DEFAULT_OUTPUT = Path("outputs/scs_transfer")
ROLLOUT_STEPS = 4096
SMOKE_ROLLOUT_STEPS = 512
ROUND6_SMOKE_ROLLOUT_STEPS = 8
EPSILON = 1e-8
_SCENE_MAPS = {"C", *STRAIGHT_MAPS}


@dataclass(frozen=True)
class Condition:
    id: str
    map_name: str
    map_seeds: tuple[int, ...]
    speed_kmh: int
    requested_total_timesteps: int
    pretrained: bool = False


CONDITIONS = {"P": Condition("P", "SCS", (1, 5, 10), 0, 600_000)}
for group, target in (("A", 600_000), ("C", 150_000)):
    for index, (seed, speed) in enumerate(((0, 0), (0, 30), (1, 0), (1, 30)), start=1):
        condition_id = f"{group}-{index:02d}"
        CONDITIONS[condition_id] = Condition(condition_id, "SXS", (seed,), speed, target, group == "C")
ROUND8_CONDITIONS = {
    model: Condition(model, "X", (seed,), 30, round8_settings.REQUESTED_TIMESTEPS)
    for model, seed in round8_settings.MAP_SEEDS.items()
}

UPDATE_FIELDS = (
    "experiment_id", "stage_timesteps", "scs_timesteps", "sxs_timesteps",
    "rollout_updates", "optimizer_epochs", "elapsed_seconds", "rollout_episodes",
    "success_rate", "turn_stop_rate", "lane_maintenance_rate", "lane_step_rate",
    "mean_episode_reward", "mean_episode_length", "value_loss", "explained_variance",
    "entropy", "approx_kl", "clip_fraction", "policy_gradient_loss", "learning_rate", "fps",
)
ROUND6_UPDATE_FIELDS = ("gradient_updates_this_rollout", "gradient_updates")
EPISODE_FIELDS = (
    "experiment_id", "stage_timesteps", "worker", "env_seed", "episode_length",
    "episode_reward", "goal_reached", "turn_stopped", "lane_maintained",
    "lane_step_rate", "termination_reason",
)
EPISODE_REWARD_FIELDS = tuple(f"reward_{term}" for term in REWARD_KEYS)
SEED_FIELDS = ("worker", "env_seed", "steps", "episodes_started", "episodes_completed")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_speed_compatible_config(
    path: Path, vehicle_max_speed_kmh: float = MAX_SPEED_KMH, speed_reward_mode: str | None = None,
    road_speed_limit_kmh: float | None = None, *, start_lane_observation: bool = False,
    speed_reward_lambda_over: float = 0.0,
    target_speed_observation: bool = False,
    progress_reward_mode: str = "current_lane",
    use_lateral_reward: bool | None = None,
    arrival_reward_enabled: bool | None = True,
    arrival_reward_mode: str | None = None,
    heading_reward_enabled: bool = False,
    heading_mode: str | None = None,
    heading_weight: float = 0.0,
    start_lane_center_coef: float = 0.0,
) -> dict:
    if not path.is_file():
        raise ValueError(f"Cannot verify speed settings without {path}. Use a new --output-root.")
    config = _read_json(path)
    environment = config["environment"]
    vehicle_limit = environment["host"]["vehicle_config"].get("max_speed_km_h")
    # The original reward used the vehicle limit as its reference speed.
    reward_reference = environment.get("speed_reward_reference_kmh", vehicle_limit)
    if (vehicle_limit, reward_reference) != (vehicle_max_speed_kmh, SPEED_REWARD_REFERENCE_KMH):
        raise ValueError(
            f"Speed settings differ in {path}. Saved vehicle limit and reward reference are "
            f"{vehicle_limit} and {reward_reference} km/h. This run requires {vehicle_max_speed_kmh} and "
            f"{SPEED_REWARD_REFERENCE_KMH} km/h. Use a new --output-root."
        )
    saved_mode = environment.get("speed_reward_mode", "legacy")
    expected_mode = "legacy" if speed_reward_mode is None else speed_reward_mode
    if saved_mode != expected_mode:
        raise ValueError(f"Speed reward mode in {path} is {saved_mode}, expected {expected_mode}. "
                         "Use a new --output-root.")
    expected_lambda = speed_reward_lambda_over if expected_mode == ASYMMETRIC_SPEED_REWARD_MODE else None
    if environment.get("speed_reward_lambda_over") != expected_lambda:
        raise ValueError(f"Speed reward lambda differs in {path}. Use a new --output-root.")
    if environment.get("road_speed_limit_kmh") != road_speed_limit_kmh:
        raise ValueError(f"Road speed limit differs in {path}. Use a new --output-root.")
    if environment.get("start_lane_observation", False) is not start_lane_observation:
        raise ValueError(f"Start-lane observation differs in {path}. Use a new --output-root.")
    if environment.get("target_speed_observation", False) is not target_speed_observation:
        raise ValueError(f"Target-speed observation differs in {path}. Use a new --output-root.")
    if environment.get("progress_reward_mode", "current_lane") != progress_reward_mode:
        raise ValueError(f"Progress reward mode differs in {path}. Use a new --output-root.")
    if use_lateral_reward is not None and environment["host"].get("use_lateral_reward") is not use_lateral_reward:
        raise ValueError(f"Lateral reward setting differs in {path}. Use a new --output-root.")
    if (environment.get("arrival_reward_mode") != arrival_reward_mode
            or (arrival_reward_enabled is not None
                and environment.get("arrival_reward_enabled", True) is not arrival_reward_enabled)):
        raise ValueError(f"Arrival reward mode differs in {path}. Use a new --output-root.")
    heading_mode = resolve_heading_mode(heading_mode, heading_reward_enabled, heading_weight)
    if environment.get("heading_reward") != heading_reward_config(heading_mode, heading_weight):
        raise ValueError(f"Heading reward differs in {path}. Use a new --output-root.")
    if environment["host"].get("start_lane_center_coef", 0.0) != start_lane_center_coef:
        raise ValueError(f"Start-lane center reward differs in {path}. Use a new --output-root.")
    return config


def _write_csv(path: Path, fields: tuple, rows: list[dict]) -> None:
    pending = path.with_suffix(".csv.tmp")
    with pending.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def _weights_sha256(policy: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(policy.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _save_model(model: PPO, path: Path) -> str:
    pending = path.with_suffix(".tmp.zip")
    model.save(pending)
    digest = _sha256_file(pending)
    pending.replace(path)
    return digest


@contextmanager
def _run_lock(run_dir: Path):
    if run_dir.is_symlink():
        raise ValueError(f"Run directory is a symlink: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _training_env(
    condition: Condition, seed: int, rank: int, scenario_steps: dict[int, int],
    *, vehicle_max_speed_kmh: float = MAX_SPEED_KMH, speed_reward_mode: str = "legacy",
    speed_reward_lambda_over: float = 0.0,
    road_speed_limit_kmh: float | None = None, start_lane_observation: bool = False,
    target_speed_observation: bool = False,
    progress_reward_mode: str = "current_lane",
    use_lateral_reward: bool | None = None,
    arrival_reward_enabled: bool = True,
    arrival_reward_mode: str | None = None,
    heading_reward_enabled: bool = False,
    heading_mode: str | None = None,
    heading_weight: float = 0.0,
    start_lane_center_coef: float = 0.0,
    participant_scene: str | None = None,
    avoidance_reference: str | None = None,
) -> Monitor:
    env = make_env(
        condition.map_name, condition.map_seeds, condition.speed_kmh,
        rank=rank, vehicle_max_speed_kmh=vehicle_max_speed_kmh, speed_reward_mode=speed_reward_mode,
        speed_reward_lambda_over=speed_reward_lambda_over,
        road_speed_limit_kmh=road_speed_limit_kmh, start_lane_observation=start_lane_observation,
        target_speed_observation=target_speed_observation,
        progress_reward_mode=progress_reward_mode,
        use_lateral_reward=use_lateral_reward,
        arrival_reward_enabled=arrival_reward_enabled,
        arrival_reward_mode=arrival_reward_mode,
        heading_reward_enabled=heading_reward_enabled,
        heading_mode=heading_mode,
        heading_weight=heading_weight,
        start_lane_center_coef=start_lane_center_coef,
        participant_scene=participant_scene,
        avoidance_reference=avoidance_reference,
    )
    env.action_space.seed(seed + rank)
    env.observation_space.seed(seed + rank)
    env.set_compact_training_info(True)
    if scenario_steps:
        env.restore_scenario_step_counts(scenario_steps)
    if participant_scene is not None:
        from .participant_training import ParticipantTrainingMetrics

        env = ParticipantTrainingMetrics(env)
    return Monitor(env)


@dataclass
class EpisodeCounter:
    steps: int = 0
    lane_steps: int = 0
    stop_seconds: float = 0.0
    turn_stopped: bool = False
    rewards: dict[str, float] = field(default_factory=dict)


class TransitionLedger(BaseCallback):
    """Record actual seeds on transitions before SB3 applies timeout bootstrapping."""

    def __init__(
        self, condition: Condition, n_envs: int, control_dt: float, usage: list[dict],
        *, heading_reward_enabled: bool = False, start_lane_center_enabled: bool = False,
        nonterminal_contacts: tuple[str, ...] = (), truncate_as_terminate: bool = False,
    ):
        super().__init__()
        self.condition = condition
        self.control_dt = control_dt
        self.heading_reward_enabled = heading_reward_enabled
        self.start_lane_center_enabled = start_lane_center_enabled
        self.nonterminal_contacts = nonterminal_contacts
        self.truncate_as_terminate = truncate_as_terminate
        self.stop_region = "intersection_footprint" if condition.map_name == "SXS" else "turn_footprint"
        self.episodes = [EpisodeCounter() for _ in range(n_envs)]
        self.finished: list[dict] = []
        self.usage = {
            (row["worker"], row["env_seed"]): row.copy()
            for row in (usage or [
                {"worker": rank, "env_seed": seed, "steps": 0, "episodes_started": 0,
                 "episodes_completed": 0}
                for rank in range(n_envs)
                for seed in condition.map_seeds
            ])
        }

    def _on_step(self) -> bool:
        for rank, (info, done, reward) in enumerate(zip(
            self.locals["infos"], self.locals["dones"], self.locals["rewards"], strict=True
        )):
            seed = int(info["env_seed"])
            if seed not in self.condition.map_seeds:
                raise RuntimeError(f"{self.condition.id} worker {rank}: unexpected map seed {seed}")
            sample = info["scs_transfer"]
            terms = sample["rewards"]
            if self.heading_reward_enabled != ("heading" in terms):
                raise RuntimeError(f"{self.condition.id} worker {rank}: unexpected heading reward setting")
            if self.start_lane_center_enabled != ("start_lane_center" in terms):
                raise RuntimeError(f"{self.condition.id} worker {rank}: unexpected start-lane center reward setting")
            if not math.isclose(math.fsum(terms.values()), float(reward), rel_tol=1e-6, abs_tol=1e-6):
                raise RuntimeError(f"{self.condition.id} worker {rank}: reward ledger differs from VecEnv reward")
            episode = self.episodes[rank]
            if self.heading_reward_enabled or self.start_lane_center_enabled:
                for term, value in terms.items():
                    episode.rewards[term] = episode.rewards.get(term, 0.0) + value
            counter = self.usage[(rank, seed)]
            if not episode.steps:
                counter["episodes_started"] += 1
            counter["steps"] += 1
            episode.steps += 1
            episode.lane_steps += bool(sample["in_target_lane"])
            if sample[self.stop_region] and sample["speed_kmh"] < 1.0:
                episode.stop_seconds += self.control_dt
                episode.turn_stopped |= episode.stop_seconds + EPSILON >= 2.0
            else:
                episode.stop_seconds = 0.0
            if not done:
                continue
            counter["episodes_completed"] += 1
            truncated = bool(info.get("TimeLimit.truncated", False))
            reason = _termination_reason(terminated=not truncated, truncated=truncated, flags=info)
            participant_metrics = info.get("training_participant_metrics", {})
            if self.nonterminal_contacts:
                from .policy_a_evaluate import TERMINAL_FLAGS, _termination_reason as policy_a_termination

                final = {flag: bool(info.get(flag, False)) for flag in TERMINAL_FLAGS}
                reason = policy_a_termination(
                    {**final, "terminated": not truncated, "truncated": truncated},
                    truncate_as_terminate=self.truncate_as_terminate, nonterminal_contacts=self.nonterminal_contacts,
                )
            elif info.get("crash_human") and reason == "crash":
                reason = "crash_human"
            goal_reached = reason == "success"
            if participant_metrics:
                goal_reached = goal_reached or bool(info.get("arrive_dest", False))
                success = reason == "success" and not (
                    participant_metrics.get("ever_contact") or participant_metrics.get("out_of_road")
                )
                participant_metrics = {
                    **participant_metrics, "success": success,
                    "acceptance_passed": success and participant_metrics["passed_all_participants"],
                }
            episode_reward = info["episode"]["r"]
            if episode.rewards and not math.isclose(math.fsum(episode.rewards.values()), episode_reward, abs_tol=1e-6):
                raise RuntimeError(f"{self.condition.id} worker {rank}: reward terms differ from the episode return")
            self.finished.append({
                "experiment_id": self.condition.id,
                "stage_timesteps": int(self.num_timesteps),
                "worker": rank,
                "env_seed": seed,
                "episode_length": episode.steps,
                "episode_reward": episode_reward,
                "goal_reached": goal_reached,
                "turn_stopped": episode.turn_stopped,
                "lane_maintained": episode.lane_steps == episode.steps,
                "lane_step_rate": episode.lane_steps / episode.steps,
                "termination_reason": reason,
                **{f"reward_{term}": value for term, value in episode.rewards.items()},
                **participant_metrics,
            })
            self.episodes[rank] = EpisodeCounter()
        return True


class RecordedPPO(PPO):
    """Attach experiment persistence immediately after SB3 optimizes each rollout."""

    recorder = None

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "recorder"]

    def train(self) -> None:
        super().train()
        if self.recorder is not None:
            self.recorder(self)


class Round6PPO(RecordedPPO):
    """Measure the number of completed optimizer steps for each rollout."""

    gradient_updates_this_rollout = 0

    def train(self) -> None:
        self.gradient_updates_this_rollout = 0

        def count_step(_optimizer, _args, _kwargs):
            self.gradient_updates_this_rollout += 1

        hook = self.policy.optimizer.register_step_post_hook(count_step)
        try:
            super().train()
        finally:
            hook.remove()


class TrainingRun:
    # A continuation can start with separately verified rollouts from its source run.
    _inherited_rollouts = 0

    def __init__(
        self, condition: Condition, root: Path, resume: bool, smoke: bool,
        trial: str | None = None, hidden_width: int | None = None,
        *, vehicle_max_speed_kmh: float = MAX_SPEED_KMH, speed_reward_mode: str | None = None,
        speed_reward_lambda_over: float = 0.0,
        road_speed_limit_kmh: float | None = None, start_lane_observation: bool = False,
        target_speed_observation: bool = False,
        progress_reward_mode: str = "current_lane",
        use_lateral_reward: bool | None = None,
        arrival_reward_enabled: bool = True,
        arrival_reward_mode: str | None = None,
        heading_reward_enabled: bool = False,
        heading_mode: str | None = None,
        heading_weight: float = 0.0,
        start_lane_center_coef: float = 0.0,
        expected_prediction_reward_weight: float = 0.6,
        participant_scene: str | None = None,
        avoidance_reference: str | None = None,
    ):
        self.condition = condition
        self.root = root
        self.run_dir = root / condition.id
        self.checkpoints = self.run_dir / "checkpoints"
        self.summary_path = self.run_dir / "training_summary.json"
        self.config_path = self.run_dir / "effective_config.json"
        self.final_model = self.run_dir / "final.zip"
        self.resume = resume
        self.smoke = smoke
        self.trial = trial
        self.vehicle_max_speed_kmh = vehicle_max_speed_kmh
        self.speed_reward_mode = speed_reward_mode
        self.speed_reward_lambda_over = speed_reward_lambda_over
        self.road_speed_limit_kmh = road_speed_limit_kmh
        self.start_lane_observation = start_lane_observation
        self.target_speed_observation = target_speed_observation
        self.progress_reward_mode = progress_reward_mode
        self.use_lateral_reward = use_lateral_reward
        self.arrival_reward_enabled = arrival_reward_enabled
        self.arrival_reward_mode = arrival_reward_mode
        self.heading_mode = resolve_heading_mode(heading_mode, heading_reward_enabled, heading_weight)
        self.heading_reward_enabled = self.heading_mode != "off"
        self.heading_weight = heading_weight
        self.start_lane_center_coef = start_lane_center_coef
        self.participant_scene = participant_scene
        self.avoidance_reference = avoidance_reference
        profile = base_selection().profile
        self.training = profile.training_config
        self.eval_config = profile.evaluation_defaults
        self.lookahead_config = profile.lookahead_config
        self.policy_kwargs = {}
        if hidden_width is not None:
            self.policy_kwargs["net_arch"] = {"pi": [hidden_width, hidden_width], "vf": [hidden_width, hidden_width]}
        self.n_envs = int(self.training["num_envs"])
        self.seed = int(self.training["seed"])
        self.n_steps = SMOKE_ROLLOUT_STEPS if smoke else ROLLOUT_STEPS
        self.learning_rate_schedule = "constant"
        self.ppo_kwargs = {
            **{key: self.training[key] for key in PPO_COMMON_SCALAR_KEYS},
            "learning_rate": 0.0003,
            "batch_size": 64,
            "n_epochs": 10,
        }
        self.final_learning_rate = self.ppo_kwargs["learning_rate"]
        if trial is not None:
            if (
                not condition.id.startswith("A-") and condition.id not in ROUND8_CONDITIONS
                and condition.map_name not in _SCENE_MAPS
            ):
                raise ValueError("The PPO trials support the SXS A series, round 8 X conditions, C, S, and SSS")
            if (profile.train_env_config["discrete_action"]
                    or self.lookahead_config["prediction_reward_weight"] != expected_prediction_reward_weight):
                raise ValueError("Set SCS_TRANSFER_PROFILE to the round 4 continuous PPO profile at weight "
                                 f"{expected_prediction_reward_weight}")
            settings = round6_settings.TRIALS[trial]
            self.n_envs = round6_settings.NUM_ENVS
            self.n_steps = ROUND6_SMOKE_ROLLOUT_STEPS if smoke else round6_settings.N_STEPS
            self.final_learning_rate = settings.final_learning_rate
            self.ppo_kwargs.update(batch_size=settings.batch_size, n_epochs=settings.n_epochs,
                                   learning_rate=round6_settings.INITIAL_LEARNING_RATE)
            if self.final_learning_rate != self.ppo_kwargs["learning_rate"]:
                self.learning_rate_schedule = "linear_by_rollout"
        self.ppo_kwargs["n_steps"] = self.n_steps
        self.rollout_size = self.n_envs * self.n_steps
        self.requested = condition.requested_total_timesteps
        if smoke:
            self.requested = self.rollout_size if trial is None else 2 * self.rollout_size
        self.expected_rollouts = (self.requested + self.rollout_size - 1) // self.rollout_size
        self.expected_steps = self.expected_rollouts * self.rollout_size
        self.history: list[dict] = []
        self.started_at = time.perf_counter()
        self.elapsed_before_resume = 0.0
        self.scs_source_steps = 0
        self.source_model_sha256 = None
        self.ledger: TransitionLedger | None = None

    def _read_history(self) -> None:
        for path in sorted(self.checkpoints.glob("*.json")):
            if not path.stem.isdigit():
                continue
            entry = _read_json(path)
            archive = path.with_suffix(".zip")
            expected_step = (len(self.history) + 1) * self.rollout_size
            if (
                int(path.stem) != expected_step
                or entry["update"]["stage_timesteps"] != expected_step
                or _sha256_file(archive) != entry["model_sha256"]
            ):
                raise RuntimeError(f"Invalid saved checkpoint or missing transition interval: {path}")
            self.history.append(entry)

    def _stage_split(self, step: int) -> dict[str, int]:
        scs = step if self.condition.id == "P" else self.scs_source_steps
        sxs = step if self.condition.map_name == "SXS" else 0
        if self.condition.map_name == "X":
            return {"scs_timesteps": scs, "sxs_timesteps": sxs, "x_timesteps": step,
                    "cumulative_timesteps": scs + step}
        if self.condition.map_name in _SCENE_MAPS:
            return {"scs_timesteps": scs, "sxs_timesteps": sxs, "cumulative_timesteps": scs + step}
        return {"scs_timesteps": scs, "sxs_timesteps": sxs, "cumulative_timesteps": scs + sxs}

    def _write_summary(self, status: str, **extra) -> None:
        latest = self.history[-1] if self.history else {}
        update = latest.get("update", {})
        step = update.get("stage_timesteps", 0)
        trial_details = {}
        if self.trial is not None:
            trial_details = {"trial": self.trial, "gradient_updates": update.get("gradient_updates", 0)}
        _write_json(self.summary_path, {
            **asdict(self.condition),
            **trial_details,
            "status": status,
            "smoke": self.smoke,
            "requested_total_timesteps": self.requested,
            "actual_stage_timesteps": step,
            **self._stage_split(step),
            "rollout_updates": len(self.history),
            "optimizer_epochs": update.get("optimizer_epochs", 0),
            "elapsed_seconds": self.elapsed_before_resume + time.perf_counter() - self.started_at,
            "source_model_sha256": self.source_model_sha256,
            "seed_usage": latest.get("seed_usage", []),
            "checkpoints": [entry["update"]["stage_timesteps"] for entry in self.history],
            **extra,
        })

    def _refresh_csv(self) -> None:
        fields = UPDATE_FIELDS if self.trial is None else (*UPDATE_FIELDS, *ROUND6_UPDATE_FIELDS)
        _write_csv(self.run_dir / "ppo_updates.csv", fields, [entry["update"] for entry in self.history])
        episode_fields = EPISODE_FIELDS
        if self.heading_reward_enabled or self.start_lane_center_coef != 0.0:
            episode_fields += EPISODE_REWARD_FIELDS
        if self.heading_reward_enabled:
            episode_fields += ("reward_heading",)
        if self.start_lane_center_coef != 0.0:
            episode_fields += ("reward_start_lane_center",)
        episodes = [row for entry in self.history for row in entry["episodes"]]
        if any("participants" in row for row in episodes):
            from .participant_training import PARTICIPANT_EPISODE_FIELDS

            episode_fields += ("rollout_update", *PARTICIPANT_EPISODE_FIELDS)
            episodes = [
                {**row, "participants": json.dumps(row["participants"])} if "participants" in row else row
                for row in episodes
            ]
        _write_csv(self.run_dir / "training_episodes.csv", episode_fields, episodes)
        _write_csv(self.run_dir / "seed_usage.csv", SEED_FIELDS, self.history[-1]["seed_usage"] if self.history else [])

    def _record(self, model: RecordedPPO) -> None:
        assert self.ledger is not None
        step = int(model.num_timesteps)
        episodes = self.ledger.finished
        if self.participant_scene is not None:
            for episode in episodes:
                episode["rollout_update"] = len(self.history) + 1
        stage_split = self._stage_split(step)
        values = model.logger.name_to_value
        update = {
            "experiment_id": self.condition.id,
            "stage_timesteps": step,
            "scs_timesteps": stage_split["scs_timesteps"],
            "sxs_timesteps": stage_split["sxs_timesteps"],
            "rollout_updates": len(self.history) + 1,
            "optimizer_epochs": int(model._n_updates),
            "elapsed_seconds": self.elapsed_before_resume + time.perf_counter() - self.started_at,
            "rollout_episodes": len(episodes),
            "success_rate": fmean(row["goal_reached"] for row in episodes) if episodes else None,
            "turn_stop_rate": fmean(row["turn_stopped"] for row in episodes) if episodes else None,
            "lane_maintenance_rate": fmean(row["lane_maintained"] for row in episodes) if episodes else None,
            "lane_step_rate": fmean(row["lane_step_rate"] for row in episodes) if episodes else None,
            "mean_episode_reward": fmean(row["episode_reward"] for row in episodes) if episodes else None,
            "mean_episode_length": fmean(row["episode_length"] for row in episodes) if episodes else None,
            "value_loss": float(values["train/value_loss"]),
            "explained_variance": float(values["train/explained_variance"]),
            "entropy": -float(values["train/entropy_loss"]),
            "approx_kl": float(values["train/approx_kl"]),
            "clip_fraction": float(values["train/clip_fraction"]),
            "policy_gradient_loss": float(values["train/policy_gradient_loss"]),
            "learning_rate": float(values["train/learning_rate"]),
            "fps": (
                self.rollout_size
                / (time.perf_counter() - self.started_at + self.elapsed_before_resume
                   - (self.history[-1]["update"]["elapsed_seconds"] if self.history else 0))
            ),
        }
        if not math.isfinite(update["explained_variance"]):
            update["explained_variance"] = None
        if isinstance(model, Round6PPO):
            previous_total = self.history[-1]["update"]["gradient_updates"] if self.history else 0
            update["gradient_updates_this_rollout"] = model.gradient_updates_this_rollout
            update["gradient_updates"] = previous_total + model.gradient_updates_this_rollout
        if sum(row["steps"] for row in self.ledger.usage.values()) != step:
            raise RuntimeError("Logged scenario transitions differ from SB3 num_timesteps")
        checkpoint = self.checkpoints / f"{step:08d}.zip"
        digest = _save_model(model, checkpoint)
        entry = {
            "update": update,
            "episodes": episodes,
            "seed_usage": [row.copy() for row in self.ledger.usage.values()],
            "model_sha256": digest,
        }
        _write_json(checkpoint.with_suffix(".json"), entry)
        self.history.append(entry)
        self.ledger.finished = []
        self._refresh_csv()
        self._write_summary("running")
        for name, value in update.items():
            if name != "experiment_id" and value is not None:
                model.logger.record(f"experiment/{name}", value)
        model.logger.dump(step)
        print(
            f"{self.condition.id} transitions={step}/{self.requested} "
            f"updates={len(self.history)} fps={update['fps']:.1f}",
            flush=True,
        )

    def _source(self) -> Path | None:
        if not self.condition.pretrained:
            return None
        source_run = self.root / "P"
        source = source_run / "final.zip"
        details = _read_json(source_run / "training_summary.json")
        _read_speed_compatible_config(source_run / "effective_config.json", self.vehicle_max_speed_kmh,
                                      self.speed_reward_mode, self.road_speed_limit_kmh,
                                      speed_reward_lambda_over=self.speed_reward_lambda_over,
                                      start_lane_observation=self.start_lane_observation,
                                      target_speed_observation=self.target_speed_observation,
                                      progress_reward_mode=self.progress_reward_mode,
                                      use_lateral_reward=self.use_lateral_reward,
                                      arrival_reward_enabled=self.arrival_reward_enabled,
                                      arrival_reward_mode=self.arrival_reward_mode,
                                      heading_mode=self.heading_mode,
                                      heading_weight=self.heading_weight,
                                      start_lane_center_coef=self.start_lane_center_coef)
        self.source_model_sha256 = _sha256_file(source)
        self.scs_source_steps = int(details["actual_stage_timesteps"])
        if (
            details["status"] != "success"
            or bool(details["smoke"]) != self.smoke
            or self.source_model_sha256 != details["model_sha256"]
        ):
            raise ValueError("Pretraining requires the verified completed P/final.zip from this run collection")
        return source

    def _effective(self, model: PPO, environment: dict, source: Path | None) -> dict:
        trial_details = {}
        trial_ppo = {}
        stage_counter = {"X": "x_counter", **dict.fromkeys(_SCENE_MAPS, "scene_counter")}.get(
            self.condition.map_name, "sxs_counter",
        )
        if self.trial is not None:
            trial_details = {"trial": self.trial}
            trial_ppo = {
                "learning_rate_final": self.final_learning_rate,
                "planned_rollouts": self.expected_rollouts,
                "planned_gradient_updates_per_rollout": self.rollout_size // model.batch_size * model.n_epochs,
            }
        return {
            "condition": asdict(self.condition),
            **trial_details,
            "environment": environment,
            "smoke": self.smoke,
            "requested_total_timesteps": self.requested,
            "versions": _runtime_versions(),
            "profile": str(BASE_PROFILE),
            "ppo": {
                **self.ppo_kwargs,
                **trial_ppo,
                "policy": self.training["policy"],
                "num_envs": self.n_envs,
                "device": str(model.device),
                "rl_seed": self.seed,
                "ppo_seed_argument": None,
                "learning_rate_schedule": self.learning_rate_schedule,
                "clip_range_vf": model.clip_range_vf,
                "use_sde": model.use_sde,
                "sde_sample_freq": model.sde_sample_freq,
                "target_kl": model.target_kl,
                "policy_architecture": str(model.policy),
                "net_arch": model.policy.net_arch,
                "policy_kwargs": model.policy_kwargs,
                "optimizer": type(model.policy.optimizer).__name__,
                "optimizer_kwargs": model.policy.optimizer_kwargs,
                "observation_space": str(model.observation_space),
                "action_space": str(model.action_space),
                "vec_normalize": unwrap_vec_normalize(model.get_env()) is not None,
                "checkpoint_interval_transitions": self.rollout_size,
            },
            "evaluation": {
                "deterministic": bool(self.eval_config["deterministic"]),
                "episodes_per_condition": 1,
                "basis": "Existing evaluate.py runs one episode for each configured scenario in deterministic mode.",
            },
            "transfer": {
                "source": None if source is None else str(source.relative_to(self.root)),
                "source_model_sha256": self.source_model_sha256,
                "scs_source_timesteps": self.scs_source_steps,
                "actor_and_critic": "fresh initialization" if source is None else "copied from P",
                "optimizer": "fresh Adam with empty moment state",
                "observation_reward_normalization_statistics": None,
                stage_counter: "stage starts at 0",
            },
        }

    def _create_model(self, env: SubprocVecEnv, source: Path | None) -> PPO:
        device = str(self.training["device"])
        model_class = RecordedPPO if self.trial is None else Round6PPO
        if self.history:
            step = self.history[-1]["update"]["stage_timesteps"]
            return model_class.load(self.checkpoints / f"{step:08d}.zip", env=env, device=device)
        ppo_kwargs = self.ppo_kwargs.copy()
        if self.learning_rate_schedule == "linear_by_rollout":
            ppo_kwargs["learning_rate"] = round6_settings.LinearRolloutLearningRate(
                self.final_learning_rate, self.expected_rollouts
            )
        model = model_class(self.training["policy"], env, device=device, policy_kwargs=self.policy_kwargs, **ppo_kwargs)
        set_lookahead_model_metadata(model, self.lookahead_config)
        if source is not None:
            pretrained = PPO.load(source, device=device)
            validate_lookahead_model_metadata(pretrained, self.lookahead_config)
            if (pretrained.observation_space != env.observation_space
                    or pretrained.action_space != env.action_space):
                raise ValueError("P and SXS use different observation or action spaces")
            initial_digest = _weights_sha256(model.policy)
            source_digest = _weights_sha256(pretrained.policy)
            model.policy.load_state_dict(pretrained.policy.state_dict(), strict=True)
            target_digest = _weights_sha256(model.policy)
            if source_digest != target_digest or model.policy.optimizer.state:
                raise RuntimeError("C initialization did not copy P weights with a fresh optimizer")
            _write_json(self.run_dir / "transfer_verification.json", {
                "source_model_sha256": self.source_model_sha256,
                "source_policy_sha256": source_digest,
                "new_policy_sha256_before_loading": initial_digest,
                "new_policy_sha256_after_loading": target_digest,
                "optimizer_state_entries": len(model.policy.optimizer.state),
            })
        return model

    def run(self) -> None:
        with _run_lock(self.run_dir):
            config = None
            if self.config_path.exists() or self.final_model.exists():
                config = _read_speed_compatible_config(self.config_path, self.vehicle_max_speed_kmh,
                                                       self.speed_reward_mode, self.road_speed_limit_kmh,
                                                       speed_reward_lambda_over=self.speed_reward_lambda_over,
                                                       start_lane_observation=self.start_lane_observation,
                                                       target_speed_observation=self.target_speed_observation,
                                                       progress_reward_mode=self.progress_reward_mode,
                                                       use_lateral_reward=self.use_lateral_reward,
                                                       arrival_reward_enabled=self.arrival_reward_enabled,
                                                       arrival_reward_mode=self.arrival_reward_mode,
                                                       heading_mode=self.heading_mode,
                                                       heading_weight=self.heading_weight,
                                                       start_lane_center_coef=self.start_lane_center_coef)
            else:
                for path in self.root.glob("*/effective_config.json"):
                    _read_speed_compatible_config(path, self.vehicle_max_speed_kmh, self.speed_reward_mode,
                                                  self.road_speed_limit_kmh,
                                                  speed_reward_lambda_over=self.speed_reward_lambda_over,
                                                  start_lane_observation=self.start_lane_observation,
                                                  target_speed_observation=self.target_speed_observation,
                                                  progress_reward_mode=self.progress_reward_mode,
                                                  use_lateral_reward=self.use_lateral_reward,
                                                  arrival_reward_enabled=self.arrival_reward_enabled,
                                                  arrival_reward_mode=self.arrival_reward_mode,
                                                  heading_mode=self.heading_mode,
                                                  heading_weight=self.heading_weight,
                                                  start_lane_center_coef=self.start_lane_center_coef)
            if not self.resume and any(path.name != ".training.lock" for path in self.run_dir.iterdir()):
                raise FileExistsError(f"Use --resume for previously started runs: {self.run_dir}")
            if config is not None:
                if config.get("trial") != self.trial:
                    raise ValueError(f"Trial differs from {self.config_path}. Use a new --output-root.")
                if config["environment"]["source"]["sha256"] != base_selection().source_sha256:
                    raise ValueError(f"Source TOML differs from {self.config_path}. Use a new --output-root.")
                if config["ppo"].get("policy_kwargs", {}) != self.policy_kwargs:
                    raise ValueError(f"Policy configuration differs from {self.config_path}. Use a new --output-root.")
            if self.summary_path.exists():
                previous = _read_json(self.summary_path)
                if previous.get("trial") != self.trial:
                    raise ValueError(f"Trial differs from {self.summary_path}. Use a new --output-root.")
                if previous["smoke"] != self.smoke:
                    raise ValueError("A smoke run and a regular run cannot share the same directory")
                if previous["status"] == "success":
                    if _sha256_file(self.final_model) != previous["model_sha256"]:
                        raise RuntimeError(f"Completed model digest is invalid: {self.final_model}")
                    print(f"{self.condition.id} already complete: {self.final_model}", flush=True)
                    return
            source = self._source()
            self.checkpoints.mkdir(exist_ok=True)
            self._read_history()
            if self.history:
                if config is None and len(self.history) != self._inherited_rollouts:
                    raise ValueError(
                        f"Cannot verify the original reward settings. Restore {self.config_path} before resuming."
                    )
                self.elapsed_before_resume = self.history[-1]["update"]["elapsed_seconds"]
            self._write_summary("running")
            try:
                self._learn(source)
            except KeyboardInterrupt:
                self._write_summary("interrupted")
                raise
            except Exception as error:
                self._write_summary("failed", error=f"{type(error).__name__}: {error}")
                raise

    def _learn(self, source: Path | None) -> None:
        metadata = env_description(
            self.condition.map_name, self.condition.map_seeds, self.condition.speed_kmh,
            vehicle_max_speed_kmh=self.vehicle_max_speed_kmh, speed_reward_mode=self.speed_reward_mode,
            speed_reward_lambda_over=self.speed_reward_lambda_over,
            road_speed_limit_kmh=self.road_speed_limit_kmh, start_lane_observation=self.start_lane_observation,
            target_speed_observation=self.target_speed_observation,
            progress_reward_mode=self.progress_reward_mode,
            use_lateral_reward=self.use_lateral_reward,
            arrival_reward_enabled=self.arrival_reward_enabled,
            arrival_reward_mode=self.arrival_reward_mode,
            heading_mode=self.heading_mode,
            heading_weight=self.heading_weight,
            start_lane_center_coef=self.start_lane_center_coef,
            participant_scene=self.participant_scene,
            avoidance_reference=self.avoidance_reference,
        )
        set_random_seed(self.seed)
        usage = self.history[-1]["seed_usage"] if self.history else []
        factories = []
        for rank in range(self.n_envs):
            scenario_steps = {row["env_seed"]: row["steps"] for row in usage if row["worker"] == rank}
            factories.append(partial(
                _training_env, self.condition, self.seed, rank, scenario_steps,
                vehicle_max_speed_kmh=self.vehicle_max_speed_kmh,
                speed_reward_mode="legacy" if self.speed_reward_mode is None else self.speed_reward_mode,
                speed_reward_lambda_over=self.speed_reward_lambda_over,
                road_speed_limit_kmh=self.road_speed_limit_kmh, start_lane_observation=self.start_lane_observation,
                target_speed_observation=self.target_speed_observation,
                progress_reward_mode=self.progress_reward_mode,
                use_lateral_reward=self.use_lateral_reward,
                arrival_reward_enabled=self.arrival_reward_enabled,
                arrival_reward_mode=self.arrival_reward_mode,
                heading_mode=self.heading_mode,
                heading_weight=self.heading_weight,
                start_lane_center_coef=self.start_lane_center_coef,
                participant_scene=self.participant_scene,
                avoidance_reference=self.avoidance_reference,
            ))
        # Use anonymous pipes on Linux, where the workspace sandbox blocks
        # forkserver's local socket. Each child initializes its own physics engine.
        env = SubprocVecEnv(factories, start_method="fork")
        logger = None
        try:
            model = self._create_model(env, source)
            validate_lookahead_model_metadata(model, self.lookahead_config)
            config = self._effective(model, metadata, source)
            if self.config_path.exists():
                saved = _read_json(self.config_path)
                # The same source TOML may have been moved with its output directory.
                saved["profile"] = config["profile"]
                saved_environment = saved["environment"]
                saved_environment["source"]["path"] = config["environment"]["source"]["path"]
                saved_environment.setdefault(
                    "speed_reward_reference_kmh", saved_environment["host"]["vehicle_config"]["max_speed_km_h"]
                )
                if "speed_reward_mode" in config["environment"]:
                    saved_environment.setdefault("speed_reward_mode", "legacy")
                if saved != json.loads(json.dumps(config)):
                    raise ValueError(f"Existing run configuration differs: {self.config_path}")
            else:
                _write_json(self.config_path, config)
            actual = int(model.num_timesteps)
            self.ledger = TransitionLedger(
                self.condition, self.n_envs, float(metadata["control_dt"]), usage,
                heading_reward_enabled=self.heading_reward_enabled,
                start_lane_center_enabled=self.start_lane_center_coef != 0.0,
            )
            self._refresh_csv()
            # The trial schedule ends on a complete rollout even when the
            # requested number of transitions is not a multiple of its size.
            learn_target = self.requested if self.trial is None else self.expected_steps
            remaining = learn_target - actual
            if remaining > 0:
                session_dir = self.run_dir / "logs" / f"from_{actual:08d}_{time.time_ns()}"
                logger = configure(str(session_dir), ["stdout", "tensorboard"])
                model.set_logger(logger)
                model.recorder = self._record
                set_random_seed((self.seed + actual) % 2**32)
                model.learn(total_timesteps=remaining, callback=self.ledger,
                            reset_num_timesteps=not self.history,
                            log_interval=int(self.training["log_interval"]))
            if int(model.num_timesteps) != self.expected_steps:
                raise RuntimeError(f"{self.condition.id}: expected {self.expected_steps} optimized transitions")
            pending = self.final_model.with_suffix(".tmp.zip")
            shutil.copyfile(self.checkpoints / f"{self.expected_steps:08d}.zip", pending)
            reloaded = PPO.load(pending, device=str(model.device))
            validate_lookahead_model_metadata(reloaded, self.lookahead_config)
            if _weights_sha256(model.policy) != _weights_sha256(reloaded.policy):
                raise RuntimeError(f"Reloaded policy does not match in-memory policy: {pending}")
            digest = _sha256_file(pending)
            pending.replace(self.final_model)
            self._write_summary("success", model_sha256=digest, model=str(self.final_model))
        finally:
            env.close()
            if logger is not None:
                logger.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", action="append", choices=(*CONDITIONS, *ROUND8_CONDITIONS, "all"), required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--trial", choices=round6_settings.TRIALS, help="Use a round 6 PPO hyperparameter trial")
    parser.add_argument("--hidden-width", type=int, help="Width of both hidden layers in actor and critic")
    parser.add_argument("--resume", action="store_true", help="Continue from the last fully updated checkpoint")
    parser.add_argument("--smoke", action="store_true",
                        help="Run one 512-step rollout, or two 8-step rollouts with --trial")
    heading = parser.add_mutually_exclusive_group()
    heading.add_argument("--heading-reward-enabled", action="store_true", help="Legacy current-position heading reward")
    heading.add_argument("--heading-mode", choices=HEADING_MODES, help="Fixed-route heading reward (default: off)")
    parser.add_argument("--heading-weight", type=float,
                        help=f"Points per radian (default: {HEADING_WEIGHT} with --heading-mode, otherwise 0)")
    parser.add_argument("--speed-reward-mode", choices=SPEED_REWARD_MODES, help="Select the speed reward formula")
    parser.add_argument("--speed-reward-lambda-over", type=float, default=0.0,
                        help="Extra penalty multiplier for excess speed in roach_asymmetric mode")
    args = parser.parse_args(argv)
    if args.hidden_width is not None and args.hidden_width <= 0:
        parser.error("--hidden-width must be positive")
    if args.heading_weight is None:
        args.heading_weight = HEADING_WEIGHT if args.heading_mode is not None else 0.0
    if not math.isfinite(args.heading_weight) or args.heading_weight < 0.0:
        parser.error("--heading-weight must be finite and non-negative")
    mode = resolve_heading_mode(args.heading_mode, args.heading_reward_enabled, args.heading_weight)
    custom_run = (args.smoke or args.trial is not None or args.hidden_width is not None or mode != "off"
                  or args.speed_reward_mode is not None or args.speed_reward_lambda_over != 0.0)
    if custom_run and args.output_root.resolve() == DEFAULT_OUTPUT.resolve():
        parser.error("Custom training settings require a separate --output-root")
    supported_ids = list(CONDITIONS) if args.trial is None else [name for name in CONDITIONS if name.startswith("A-")]
    round8_ids = [name for name in args.id if name in ROUND8_CONDITIONS]
    if round8_ids and (args.trial not in {"A", "D"} or args.hidden_width not in {64, 256}):
        parser.error("Round 8 X models require --trial A or D and --hidden-width 64 or 256")
    if any(name not in supported_ids and name not in ROUND8_CONDITIONS and name != "all" for name in args.id):
        parser.error("--trial supports A-01 through A-04 and the round 8 X models")
    requested_ids = [*supported_ids, *round8_ids] if "all" in args.id else args.id
    conditions = {**CONDITIONS, **ROUND8_CONDITIONS}
    torch.set_num_threads(1)
    for condition_id in dict.fromkeys(requested_ids):
        try:
            TrainingRun(conditions[condition_id], args.output_root, args.resume, args.smoke,
                        args.trial, args.hidden_width, heading_mode=mode,
                        heading_weight=args.heading_weight, speed_reward_mode=args.speed_reward_mode,
                        speed_reward_lambda_over=args.speed_reward_lambda_over).run()
        except KeyboardInterrupt:
            print(f"{condition_id} interrupted; the last saved update can be resumed", file=sys.stderr)
            return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
