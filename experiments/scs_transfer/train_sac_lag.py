"""Train SAC or SAC-Lag on one static participant scene, then evaluate it on the same scene.

Stage 1 uses the policy A static study with trial-D rewards. Stage 2 uses the
standard MetaDrive reward and observation with nonterminal contacts and PID SAC-Lag.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import fcntl
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from statistics import fmean
import sys
import time

import numpy as np

from project_paths import OUTPUT_DIR

from .run_policy_a import (
    EVALUATION_SEED, RECIPE_TRIAL_D, STATIC_GIF_NAME, _profile, environment_options, scene_spec,
)
from .run_round9 import SPAWN_SPEED_KMH, _freeze_profile
from .sac_lag import SACLag


SCENES = ("01", "02", "07")
ARMS = ("sac", "sac-lag")
DEFAULT_OUTPUT = OUTPUT_DIR / "sac_lag_static_s"
STAGE2_OUTPUT = OUTPUT_DIR / "sac_lag_static_s_stage2"
STAGES = (1, 2)
COLLISION_PENALTY = 20.0
RL_SEED = 0
N_ENVS = 4
NET_WIDTH = 256
REPLAY_COLUMNS = ("observations", "next_observations", "actions", "rewards", "costs", "dones", "timeouts")
UPDATE_METRICS = (
    "actor_loss", "critic_loss", "ent_coef", "ent_coef_loss", "cost_critic_loss", "cost_q_pi",
    "lagrange_multiplier", "recent_episode_cost",
)


@dataclass(frozen=True)
class Budget:
    total: int
    checkpoint: int
    learning_starts: int
    lagrange_update_interval: int | None = None

    @property
    def checkpoints(self) -> list[int]:
        return list(range(self.checkpoint, self.total + 1, self.checkpoint))


# 19 checkpoints of 32,768 transitions match the 19 PPO trial-D rollouts.
FULL = Budget(total=622_592, checkpoint=32_768, learning_starts=10_000, lagrange_update_interval=2_048)
SMOKE = Budget(total=8_192, checkpoint=4_096, learning_starts=1_024, lagrange_update_interval=512)
STAGE2_FULL = Budget(total=500_000, checkpoint=25_000, learning_starts=10_000)
STAGE2_SMOKE = Budget(total=SMOKE.total, checkpoint=SMOKE.checkpoint, learning_starts=SMOKE.learning_starts)


def stage_arms(stage: int) -> tuple[str, ...]:
    return ARMS if stage == 1 else ("sac-lag",)


def stage_output(stage: int) -> Path:
    return DEFAULT_OUTPUT if stage == 1 else STAGE2_OUTPUT


def stage_environment(stage: int, participant_scene: str) -> tuple[bytes, dict]:
    if stage == 1:
        return (
            _profile(False, RECIPE_TRIAL_D, participant_scene=participant_scene,
                     participant_collision_penalty=COLLISION_PENALTY),
            {**environment_options(RECIPE_TRIAL_D), "participant_scene": participant_scene},
        )
    content = _profile(False, RECIPE_TRIAL_D, participant_scene=participant_scene)
    before, lookahead, rest = content.partition(b"[lookahead]\n")
    _, training, after = rest.partition(b"[training]\n")
    if not lookahead or not training:
        raise ValueError("Expected lookahead and training tables in the trial-D profile")
    content = before + training + after
    content = content.replace(b"horizon = 500\n", b"horizon = 1500\n", 1)
    content = content.replace(b"use_lateral_reward = true\n", b"use_lateral_reward = false\n", 1)
    content = content.replace(
        b"[environment.common]\n",
        b"[environment.common]\n"
        b"driving_reward = 1.0\nspeed_reward = 0.1\nsuccess_reward = 10.0\n"
        b"crash_vehicle_penalty = 5.0\ncrash_object_penalty = 5.0\n"
        b"crash_vehicle_done = false\ncrash_object_done = false\ncrash_human_done = false\n",
        1,
    )
    return content, {"speed_reward_mode": "metadrive", "participant_scene": participant_scene}


class RecordedSACLag(SACLag):
    """Save checkpoints after gradient updates so the optimizer and replay buffer agree."""

    recorder = None

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "recorder"]

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        super().train(gradient_steps, batch_size)
        if self.recorder is not None:
            self.recorder(self)


def sac_parameters(arm: str, budget: Budget, stage: int = 1) -> dict:
    parameters = {
        "learning_rate": 0.0003, "gamma": 0.99, "batch_size": 256, "tau": 0.005,
        "buffer_size": budget.total, "learning_starts": budget.learning_starts,
        "train_freq": (1, "step"), "gradient_steps": 1, "ent_coef": "auto", "target_entropy": "auto",
        "target_update_interval": 1, "optimize_memory_usage": False, "use_sde": False,
        "cost_limit": 0.1, "cost_gamma": 0.99, "lagrange_multiplier_init": 0.0,
        "lagrange_multiplier_max": 100.0, "lagrange_learning_rate": 0.1,
        "lagrange_update_interval": budget.lagrange_update_interval, "cost_window_episodes": 50,
        "lagrange_fixed": arm == "sac",
    }
    if stage == 2:
        parameters.update(
            learning_rate=0.0001, buffer_size=STAGE2_FULL.total, ent_coef="auto_1.0", cost_limit=1.0,
            lagrange_multiplier_init=1e-8, lagrange_multiplier_max=300.0, cost_window_episodes=5,
            lagrange_pid=(5.0, 0.01, 0.1), normalize_actor_loss=True,
        )
        del parameters["lagrange_update_interval"], parameters["lagrange_learning_rate"]
    return parameters


def run_directory(output: Path, arm: str, scene: str, smoke: bool) -> Path:
    return output.resolve() / ("smoke" if smoke else "full") / arm / scene


LEADING_FIELDS = ("scene_id", "experiment_id", "arm", "stage_timesteps", "worker", "env_seed")


def _write_rows(path: Path, rows: list[dict]) -> None:
    # Checkpoint ledgers are stored with sorted keys, so fix the order for resumed runs.
    keys = {key for row in rows for key in row}
    fields = [key for key in LEADING_FIELDS if key in keys] + sorted(keys.difference(LEADING_FIELDS))
    pending = path.with_suffix(".csv.tmp")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def _cost_training_env(*args, **kwargs):
    from .safety_cost import SafetyCostInfo
    from .train import _training_env

    return SafetyCostInfo(_training_env(*args, **kwargs))


class Trainer:
    def __init__(self, root: Path, scene: str, arm: str, smoke: bool, options: dict, profile_sha256: str, stage: int):
        from .environment import base_selection
        from .train import Condition

        self.root = root
        self.scene = scene_spec(scene)
        self.arm = arm
        self.stage = stage
        self.smoke = smoke
        self.options = options
        self.profile_sha256 = profile_sha256
        full_budget, smoke_budget = (FULL, SMOKE) if stage == 1 else (STAGE2_FULL, STAGE2_SMOKE)
        self.budget = smoke_budget if smoke else full_budget
        self.parameters = sac_parameters(arm, self.budget, stage)
        self.condition = Condition(scene, self.scene.map_name, (self.scene.map_seed,), SPAWN_SPEED_KMH, self.budget.total)
        self.profile = base_selection().profile
        self.checkpoints = root / "checkpoints"
        self.replay = root / "replay"
        self.summary_path = root / "training_summary.json"
        self.config_path = root / "effective_config.json"
        self.final_model = root / "final.zip"
        self.history: list[dict] = []
        self.started = time.monotonic()
        self.elapsed_before_resume = 0.0

    @property
    def last_step(self) -> int:
        return self.history[-1]["update"]["stage_timesteps"] if self.history else 0

    def _paths(self, step: int) -> tuple[Path, Path, Path]:
        stem = f"{step:08d}"
        return self.checkpoints / f"{stem}.zip", self.checkpoints / f"{stem}.json", self.replay / f"{stem}.npz"

    def effective_config(self, environment: dict) -> dict:
        from train import _runtime_versions

        return {
            "algorithm": "SACLag", "stage": self.stage, "arm": self.arm, "scene_id": self.condition.id, **asdict(self.scene),
            "smoke": self.smoke, "condition": asdict(self.condition), "environment": environment,
            "profile_sha256": self.profile_sha256, "versions": _runtime_versions(),
            "budget": asdict(self.budget), "checkpoints": self.budget.checkpoints,
            "sac": {
                **self.parameters, "policy": "MlpPolicy", "rl_seed": RL_SEED, "num_envs": N_ENVS, "device": "cpu",
                "net_arch": {"pi": [NET_WIDTH, NET_WIDTH], "qf": [NET_WIDTH, NET_WIDTH]},
                "activation_fn": "Tanh", "n_critics": 2, "cost_critics": 2, "replay_buffer": "CostReplayBuffer",
                "cost": "safety_cost: crash_vehicle, crash_object, crash_human or out_of_road in the step",
            },
            **({"participant_collision_penalty": COLLISION_PENALTY} if self.stage == 1 else {}),
        }

    def _write_summary(self, status: str, **extra) -> None:
        from train import _write_json

        last = self.history[-1]["update"] if self.history else {}
        _write_json(self.summary_path, {
            "scene_id": self.condition.id, "stage": self.stage, "arm": self.arm, "status": status, "smoke": self.smoke,
            "requested_total_timesteps": self.budget.total, "actual_stage_timesteps": self.last_step,
            "gradient_updates": last.get("gradient_updates", 0),
            "lagrange_multiplier": last.get("lagrange_multiplier"),
            "elapsed_seconds": self.elapsed_before_resume + time.monotonic() - self.started,
            "checkpoints": [record["update"]["stage_timesteps"] for record in self.history], **extra,
        })

    def _refresh_csv(self) -> None:
        _write_rows(self.root / "sac_updates.csv", [record["update"] for record in self.history])
        episodes = [row for record in self.history for row in record["episodes"]]
        if episodes:
            _write_rows(self.root / "training_episodes.csv", episodes)

    def _read_history(self) -> None:
        from .train import _read_json
        from train import _sha256_file

        for index, ledger in enumerate(sorted(path for path in self.checkpoints.glob("*.json") if path.stem.isdecimal())):
            step = int(ledger.stem)
            checkpoint, _, replay = self._paths(step)
            record = _read_json(ledger)
            if (index >= len(self.budget.checkpoints) or step != self.budget.checkpoints[index]
                    or record["update"]["stage_timesteps"] != step or record["replay_start"] != self.last_step
                    or _sha256_file(checkpoint) != record["model_sha256"] or not replay.is_file()):
                raise ValueError(f"Invalid SAC-Lag checkpoint at {ledger}")
            self.history.append(record)

    def _load_replay(self, model) -> None:
        from train import _sha256_file

        buffer = model.replay_buffer
        for record in self.history:
            step = record["update"]["stage_timesteps"]
            path = self._paths(step)[2]
            if _sha256_file(path) != record["replay_sha256"]:
                raise ValueError(f"Replay archive differs from its checkpoint ledger: {path}")
            start, end = record["replay_start"] // N_ENVS, step // N_ENVS
            with np.load(path, allow_pickle=False) as data:
                for column in REPLAY_COLUMNS:
                    destination = getattr(buffer, column)[start:end]
                    if destination.shape != data[column].shape or destination.dtype != data[column].dtype:
                        raise ValueError(f"Invalid replay {column} in {path}")
                    destination[:] = data[column]
        buffer.full = self.last_step == self.parameters["buffer_size"]
        buffer.pos = self.last_step // N_ENVS % buffer.buffer_size

    def _record(self, model) -> None:
        from .train_sac import _rng_state
        from .train import _save_model
        from train import _sha256_file, _write_json

        step = int(model.num_timesteps)
        if len(self.history) >= len(self.budget.checkpoints) or step != self.budget.checkpoints[len(self.history)]:
            return
        buffer = model.replay_buffer
        expected_updates = (step - self.budget.learning_starts) // N_ENVS
        if buffer.size() * N_ENVS != step or model._n_updates != expected_updates:
            raise RuntimeError("SAC-Lag optimizer, transition and replay counters differ")
        episodes = self.ledger.finished
        update = {
            "scene_id": self.condition.id, "arm": self.arm, "stage_timesteps": step,
            "gradient_updates": model._n_updates,
            "elapsed_seconds": self.elapsed_before_resume + time.monotonic() - self.started,
            "episodes": len(episodes), "completed_episodes_total": model.completed_episodes,
            "lagrange_updates": model.lagrange_updates,
        }
        for name, key in (("success_rate", "success"), ("mean_episode_reward", "episode_reward"),
                          ("mean_episode_cost", "episode_cost"),
                          ("approach_rate", "approached_participant_10m"),
                          ("pass_rate", "passed_all_participants"), ("contact_rate", "ever_contact"),
                          ("acceptance_rate", "acceptance_passed")):
            update[name] = fmean(float(row[key]) for row in episodes) if episodes else None
        for reason in sorted({row["termination_reason"] for row in episodes}):
            update[f"end_{reason}"] = sum(row["termination_reason"] == reason for row in episodes)
        for name in ("stalled_without_passing", "stopped_after_approach"):
            update[name] = sum(row[name] for row in episodes)
        update.update({name: float(model.logger.name_to_value.get(f"train/{name}", float("nan")))
                       for name in UPDATE_METRICS})
        update["lagrange_multiplier"] = model.lagrange_multiplier
        update["recent_episode_cost"] = model.recent_episode_cost
        checkpoint, ledger, replay = self._paths(step)
        begin, end = self.last_step // N_ENVS, step // N_ENVS
        pending = replay.with_suffix(".npz.tmp")
        with pending.open("wb") as stream:
            np.savez(stream, **{column: getattr(buffer, column)[begin:end] for column in REPLAY_COLUMNS})
        pending.replace(replay)
        model.sac_training_rng = _rng_state()
        record = {
            "update": update, "episodes": episodes, "seed_usage": [row.copy() for row in self.ledger.usage.values()],
            "model_sha256": _save_model(model, checkpoint), "replay_start": self.last_step,
            "replay_sha256": _sha256_file(replay),
        }
        _write_json(ledger, record)
        self.history.append(record)
        self.ledger.finished = []
        self._refresh_csv()
        self._write_summary("running")
        print(f"{self.arm} {self.condition.id} {step:,}/{self.budget.total:,} lambda={model.lagrange_multiplier:.3f} "
              f"episode_cost={update['mean_episode_cost']} success={update['success_rate']}", flush=True)

    def _learn(self, environment: dict) -> None:
        import torch
        from stable_baselines3.common.logger import configure
        from stable_baselines3.common.utils import set_random_seed
        from stable_baselines3.common.vec_env import SubprocVecEnv

        from lookahead_learning.checkpoint import set_lookahead_model_metadata, validate_lookahead_model_metadata
        from train import _sha256_file

        from .train import _weights_sha256
        from .train_sac import _restore_rng
        from .safety_cost import CONTACT_FLAGS

        usage = self.history[-1]["seed_usage"] if self.history else []
        workers = [partial(_cost_training_env, self.condition, RL_SEED, rank,
                           {row["env_seed"]: row["steps"] for row in usage if row["worker"] == rank},
                           **self.options)
                   for rank in range(N_ENVS)]
        set_random_seed(RL_SEED)
        env = SubprocVecEnv(workers, start_method="fork")
        logger = None
        try:
            if self.history:
                model = RecordedSACLag.load(self._paths(self.last_step)[0], env=env, device="cpu")
                self._load_replay(model)
                _restore_rng(model.sac_training_rng)
            else:
                model = RecordedSACLag(
                    "MlpPolicy", env, device="cpu", seed=RL_SEED, **self.parameters,
                    policy_kwargs={"net_arch": {"pi": [NET_WIDTH, NET_WIDTH], "qf": [NET_WIDTH, NET_WIDTH]},
                                   "activation_fn": torch.nn.Tanh},
                )
                set_lookahead_model_metadata(model, self.profile.lookahead_config)
            validate_lookahead_model_metadata(model, self.profile.lookahead_config)
            host_config = environment["host"]
            self.ledger = CostLedger(
                self.condition, N_ENVS, float(environment["control_dt"]), usage,
                heading_reward_enabled=self.options.get("heading_reward_enabled", False),
                nonterminal_contacts=tuple(flag for flag in CONTACT_FLAGS if not host_config[f"{flag}_done"]),
                truncate_as_terminate=host_config["truncate_as_terminate"],
            )
            remaining = self.budget.total - self.last_step
            if remaining > 0:
                logger = configure(str(self.root / "logs" / f"from_{self.last_step:08d}_{time.time_ns()}"),
                                   ["stdout", "tensorboard"])
                model.set_logger(logger)
                model.recorder = self._record
                model.learn(total_timesteps=remaining, callback=self.ledger, reset_num_timesteps=not self.history,
                            log_interval=1_000_000)
            if model.num_timesteps != self.budget.total or self.last_step != self.budget.total:
                raise RuntimeError(f"SAC-Lag stopped before finishing {self.budget.total} transitions")
            # An interruption after the last ledger can leave the CSV files one interval behind.
            self._refresh_csv()
            pending = self.final_model.with_suffix(".tmp.zip")
            shutil.copyfile(self._paths(self.last_step)[0], pending)
            reloaded = RecordedSACLag.load(pending, device="cpu", custom_objects={"buffer_size": N_ENVS})
            validate_lookahead_model_metadata(reloaded, self.profile.lookahead_config)
            if _weights_sha256(model.policy) != _weights_sha256(reloaded.policy):
                raise ValueError(f"Reloaded SAC-Lag policy differs from its saved checkpoint: {pending}")
            digest = _sha256_file(pending)
            pending.replace(self.final_model)
            self._write_summary("success", model_sha256=digest, model=str(self.final_model))
        finally:
            env.close()
            if logger is not None:
                logger.close()

    def run(self) -> None:
        from train import _write_json

        from .environment import env_description
        from .train import _read_json

        environment = env_description(self.scene.map_name, (self.scene.map_seed,), SPAWN_SPEED_KMH, **self.options)
        effective = json.loads(json.dumps(self.effective_config(environment)))
        if self.config_path.exists():
            stored = _read_json(self.config_path)
            stored["environment"]["source"]["path"] = effective["environment"]["source"]["path"]
            if stored != effective:
                raise ValueError(f"Effective configuration differs from {self.config_path}. Use a new --output-root.")
        else:
            _write_json(self.config_path, effective)
        self.checkpoints.mkdir(exist_ok=True)
        self.replay.mkdir(exist_ok=True)
        self._read_history()
        if self.history:
            self.elapsed_before_resume = self.history[-1]["update"]["elapsed_seconds"]
        if self.summary_path.exists() and _read_json(self.summary_path)["status"] == "success":
            if self.last_step != self.budget.total or not self.final_model.is_file():
                raise ValueError(f"Invalid completed SAC-Lag run at {self.root}")
            print(f"{self.arm} {self.condition.id} already trained: {self.final_model}", flush=True)
            return
        self._write_summary("running")
        try:
            self._learn(environment)
        except KeyboardInterrupt:
            self._write_summary("interrupted")
            raise
        except Exception as error:
            self._write_summary("failed", error=f"{type(error).__name__}: {error}")
            raise


def _cost_ledger_class():
    from .train import TransitionLedger

    class _CostLedger(TransitionLedger):
        """Add episode costs and stalls to each completed episode row."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.costs = [self._empty() for _ in self.episodes]

        @staticmethod
        def _empty() -> dict:
            return {"episode_cost": 0.0, "cost_crash_vehicle": 0, "cost_crash_object": 0,
                    "cost_crash_human": 0, "cost_out_of_road": 0}

        def _on_step(self) -> bool:
            before = len(self.finished)
            completed = {}
            for rank, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"], strict=True)):
                totals = self.costs[rank]
                totals["episode_cost"] += float(info["safety_cost"])
                for name, flag in info["safety_cost_components"].items():
                    totals[f"cost_{name}"] += int(flag)
                if done:
                    completed[rank] = totals
                    self.costs[rank] = self._empty()
            result = super()._on_step()
            for row in self.finished[before:]:
                row.update(completed[row["worker"]])
                # A timeout without cost or passing every participant.
                stalled = (row["termination_reason"] == "max_step_truncation" and row["episode_cost"] == 0.0
                           and not row.get("passed_all_participants", False))
                row["stalled_without_passing"] = stalled
                # The same end after coming within 10 m of a participant is a stop in front of it.
                row["stopped_after_approach"] = stalled and bool(row.get("approached_participant_10m", False))
            return result

    return _CostLedger


def CostLedger(*args, **kwargs):  # noqa: N802 - factory that imports the environment lazily
    return _cost_ledger_class()(*args, **kwargs)


def evaluate(root: Path, scene_id: str, arm: str, smoke: bool, options: dict) -> dict:
    from contextlib import closing

    from stable_baselines3.common.utils import set_random_seed

    from lookahead_learning.checkpoint import validate_lookahead_model_metadata
    from train import _sha256_file

    from .environment import make_env
    from .policy_a_evaluate import evaluate_policy_a
    from .train import _read_json

    scene = scene_spec(scene_id)
    summary = _read_json(root / "training_summary.json")
    config = _read_json(root / "effective_config.json")
    if summary["status"] != "success" or summary["model_sha256"] != _sha256_file(root / "final.zip"):
        raise ValueError(f"{root}: expected a completed final model")
    model = RecordedSACLag.load(root / "final.zip", device="cpu", custom_objects={"buffer_size": N_ENVS})
    validate_lookahead_model_metadata(model, config["environment"]["lookahead"])
    # SACLag.load seeds the global generators. Set the evaluation seed after loading.
    set_random_seed(EVALUATION_SEED)
    started = time.perf_counter()
    with closing(make_env(scene.map_name, (scene.map_seed,), SPAWN_SPEED_KMH, **options)) as env:
        if model.observation_space != env.observation_space or model.action_space != env.action_space:
            raise ValueError(f"{root}: model and evaluation environment use different spaces")
        result = evaluate_policy_a(model, env, seed=scene.map_seed, gif_path=root / STATIC_GIF_NAME)
    return {
        **result, **asdict(scene), "scene_id": scene_id, "stage": config["stage"], "arm": arm, "smoke": smoke,
        "evaluation_rl_seed": EVALUATION_SEED, "environment": config["environment"],
        "model_sha256": summary["model_sha256"], "training_transitions": summary["actual_stage_timesteps"],
        "final_lagrange_multiplier": model.lagrange_multiplier,
        "training_elapsed_seconds": summary["elapsed_seconds"],
        "evaluation_elapsed_seconds": time.perf_counter() - started,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--stage", type=int, choices=STAGES, default=1)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Train 8,192 transitions, then evaluate one episode")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.arm not in stage_arms(args.stage):
        parser.error(f"Stage {args.stage} supports only {', '.join(stage_arms(args.stage))}")
    scene = scene_spec(args.scene)
    content, options = stage_environment(args.stage, scene.participant_scene)
    root = run_directory(args.output_root or stage_output(args.stage), args.arm, args.scene, args.smoke)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        profile = _freeze_profile(root, content)
        os.environ.update(
            SCS_TRANSFER_PROFILE=str(profile), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
            MPLBACKEND="Agg", MPLCONFIGDIR=str(root / ".mplconfig"), SDL_VIDEODRIVER="dummy",
            SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1",
        )
        import torch

        from train import _write_json

        from .environment import BASE_PROFILE

        if BASE_PROFILE != profile:
            raise RuntimeError("Load the frozen experiment profile before importing the training environment")
        torch.set_num_threads(1)
        trainer = Trainer(root, args.scene, args.arm, args.smoke, options, sha256(content).hexdigest(), args.stage)
        try:
            if not args.evaluate_only:
                trainer.run()
        except KeyboardInterrupt:
            print(f"{args.arm} {args.scene} interrupted. Rerun to resume from the latest checkpoint.", file=sys.stderr)
            return 130
        result = evaluate(root, args.scene, args.arm, args.smoke, options)
        _write_json(root / "evaluation.json", result)
        print(f"{args.arm} {args.scene} passed={result['passed']} goal={result['goal_reached']} "
              f"end={result['termination_reason']} lambda={result['final_lagrange_multiplier']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
