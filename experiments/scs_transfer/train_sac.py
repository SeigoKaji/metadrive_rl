"""Train the four SXS A conditions with SAC and recover each committed checkpoint."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import random
import shutil
from statistics import fmean
import sys
import time

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import SubprocVecEnv

from lookahead_learning.checkpoint import set_lookahead_model_metadata, validate_lookahead_model_metadata
from train import _runtime_versions, _sha256_file, _write_json

from .environment import BASE_PROFILE, base_selection, env_description
from .train import (
    CONDITIONS, EPISODE_FIELDS, SEED_FIELDS, Condition, TransitionLedger,
    _read_json, _run_lock, _save_model, _training_env, _weights_sha256, _write_csv,
)


A_IDS = tuple(name for name in CONDITIONS if name.startswith("A-"))
DEFAULT_OUTPUT = Path("outputs/sac_sxs_a_w0p6")
REPLAY_COLUMNS = ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")
METRICS = ("actor_loss", "critic_loss", "ent_coef", "ent_coef_loss", "learning_rate")
UPDATE_FIELDS = (
    "experiment_id", "stage_timesteps", "sxs_timesteps", "gradient_updates", "elapsed_seconds",
    "episodes", "success_rate", "turn_stop_rate", "lane_maintenance_rate", "mean_episode_reward", *METRICS,
)
SAC_PARAMETERS = {
    "learning_rate": 0.0003, "gamma": 0.99, "batch_size": 64, "tau": 0.005,
    "buffer_size": 600_000, "learning_starts": 100, "train_freq": (1, "step"),
    "gradient_steps": 1, "n_steps": 1, "ent_coef": "auto", "target_entropy": "auto",
    "target_update_interval": 1, "optimize_memory_usage": False, "use_sde": False,
}
NET_ARCH = {"pi": [64, 64], "qf": [64, 64]}


class RecordedSAC(SAC):
    """Save checkpoints after updates so the optimizer and replay buffer agree."""

    recorder = None

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "recorder"]

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        super().train(gradient_steps, batch_size)
        if self.recorder is not None:
            self.recorder(self)


def _rng_state() -> dict:
    engine, keys, position, has_gauss, gauss = np.random.get_state()
    return {"numpy": [engine, keys.tolist(), position, has_gauss, gauss],
            "torch": torch.get_rng_state().tolist(), "python": random.getstate()}


def _restore_rng(state: dict) -> None:
    engine, keys, position, has_gauss, gauss = state["numpy"]
    np.random.set_state((engine, np.asarray(keys, dtype=np.uint32), position, has_gauss, gauss))
    torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))
    version, internal, gaussian = state["python"]
    random.setstate((version, tuple(internal), gaussian))


class SACRun:
    def __init__(self, condition: Condition, root: Path, *, resume: bool, smoke: bool):
        self.condition = condition
        self.run_dir = root / condition.id
        self.checkpoints = self.run_dir / "checkpoints"
        self.replay = self.run_dir / "replay"
        self.summary = self.run_dir / "training_summary.json"
        self.config = self.run_dir / "effective_config.json"
        self.final_model = self.run_dir / "final.zip"
        self.resume = resume
        self.smoke = smoke
        self.requested = 512 if smoke else condition.requested_total_timesteps
        self.interval = 256 if smoke else 16_384
        self.profile = base_selection().profile
        self.n_envs = int(self.profile.training_config["num_envs"])
        self.seed = int(self.profile.training_config["seed"])
        self.parameters = {**SAC_PARAMETERS, "buffer_size": self.requested}
        self.save_steps = [*range(self.interval, self.requested, self.interval), self.requested]
        self.history: list[dict] = []
        self.started = time.monotonic()
        self.elapsed_before_resume = 0.0

    @property
    def last_step(self) -> int:
        return self.history[-1]["update"]["stage_timesteps"] if self.history else 0

    def _paths(self, step: int) -> tuple[Path, Path, Path]:
        stem = f"{step:08d}"
        return (self.checkpoints / f"{stem}.zip", self.checkpoints / f"{stem}.json", self.replay / f"{stem}.npz")

    def _effective(self, environment: dict) -> dict:
        return {
            "algorithm": "SAC", "condition": asdict(self.condition), "environment": environment,
            "profile": str(BASE_PROFILE), "smoke": self.smoke, "requested_total_timesteps": self.requested,
            "versions": _runtime_versions(),
            "sac": {
                **self.parameters, "policy": "MlpPolicy", "rl_seed": self.seed, "num_envs": self.n_envs,
                "device": "cpu", "net_arch": NET_ARCH, "activation_fn": "Tanh", "n_critics": 2,
                "vec_normalize": False, "replay_buffer": "ReplayBuffer",
                "handle_timeout_termination": True, "target_entropy_resolved": -2.0,
                "learning_rate_schedule": "constant", "checkpoint_interval_transitions": self.interval,
            },
            "evaluation": {"deterministic": True, "episodes_per_condition": 1, "seed": 0},
            "transfer": {"source": None, "source_model_sha256": None},
        }

    def _write_summary(self, status: str, **extra) -> None:
        last = self.history[-1] if self.history else {}
        _write_json(self.summary, {
            **asdict(self.condition), "status": status, "smoke": self.smoke, "algorithm": "SAC",
            "requested_total_timesteps": self.requested, "actual_stage_timesteps": self.last_step,
            "scs_timesteps": 0, "sxs_timesteps": self.last_step, "cumulative_timesteps": self.last_step,
            "gradient_updates": last.get("update", {}).get("gradient_updates", 0),
            "elapsed_seconds": self.elapsed_before_resume + time.monotonic() - self.started,
            "source_model_sha256": None, "seed_usage": last.get("seed_usage", []),
            "checkpoints": [item["update"]["stage_timesteps"] for item in self.history], **extra,
        })

    def _refresh_csv(self) -> None:
        _write_csv(self.run_dir / "sac_updates.csv", UPDATE_FIELDS, [record["update"] for record in self.history])
        _write_csv(self.run_dir / "training_episodes.csv", EPISODE_FIELDS,
                   [row for record in self.history for row in record["episodes"]])
        usage = self.history[-1]["seed_usage"] if self.history else []
        _write_csv(self.run_dir / "seed_usage.csv", SEED_FIELDS, usage)

    def _read_history(self) -> None:
        ledgers = sorted(path for path in self.checkpoints.glob("*.json") if path.stem.isdecimal())
        for index, ledger in enumerate(ledgers):
            step = int(ledger.stem)
            checkpoint, _, replay = self._paths(step)
            record = _read_json(ledger)
            if (index >= len(self.save_steps) or step != self.save_steps[index]
                    or record["update"]["stage_timesteps"] != step or record["replay_start"] != self.last_step
                    or _sha256_file(checkpoint) != record["model_sha256"]
                    or not replay.is_file()):
                raise ValueError(f"Invalid SAC checkpoint at {ledger}")
            self.history.append(record)

    def _load_replay(self, model: RecordedSAC) -> None:
        buffer = model.replay_buffer
        assert buffer is not None
        for record in self.history:
            step = record["update"]["stage_timesteps"]
            _, _, path = self._paths(step)
            if _sha256_file(path) != record["replay_sha256"]:
                raise ValueError(f"Replay archive differs from its checkpoint ledger: {path}")
            start, end = record["replay_start"] // self.n_envs, step // self.n_envs
            with np.load(path, allow_pickle=False) as data:
                for column in REPLAY_COLUMNS:
                    destination = getattr(buffer, column)[start:end]
                    values = data[column]
                    if destination.shape != values.shape or destination.dtype != values.dtype:
                        raise ValueError(f"Invalid replay {column} in {path}")
                    destination[:] = values
        buffer.full = self.last_step == self.parameters["buffer_size"]
        buffer.pos = self.last_step // self.n_envs % buffer.buffer_size

    def _record(self, model: RecordedSAC) -> None:
        step = int(model.num_timesteps)
        if step != self.save_steps[len(self.history)]:
            return
        buffer = model.replay_buffer
        assert buffer is not None
        if (buffer.size() * self.n_envs != step or model._n_updates != (step - self.parameters["learning_starts"]) // self.n_envs
                or sum(row["steps"] for row in self.ledger.usage.values()) != step):
            raise RuntimeError("SAC optimizer, simulator transition and replay counters differ")
        episodes = self.ledger.finished
        update = {
            "experiment_id": self.condition.id, "stage_timesteps": step, "sxs_timesteps": step,
            "gradient_updates": model._n_updates, "elapsed_seconds": self.elapsed_before_resume + time.monotonic() - self.started,
            "episodes": len(episodes),
        }
        for metric, key in (("success_rate", "goal_reached"), ("turn_stop_rate", "turn_stopped"),
                            ("lane_maintenance_rate", "lane_maintained"), ("mean_episode_reward", "episode_reward")):
            update[metric] = fmean(row[key] for row in episodes) if episodes else None
        update.update({name: float(model.logger.name_to_value[f"train/{name}"]) for name in METRICS})
        checkpoint, ledger, replay = self._paths(step)
        begin, end = self.last_step // self.n_envs, step // self.n_envs
        with replay.with_suffix(".npz.tmp").open("wb") as stream:
            np.savez(stream, **{column: getattr(buffer, column)[begin:end] for column in REPLAY_COLUMNS})
        replay.with_suffix(".npz.tmp").replace(replay)
        model.sac_training_rng = _rng_state()
        checkpoint_hash = _save_model(model, checkpoint)
        record = {
            "update": update, "episodes": episodes, "seed_usage": [row.copy() for row in self.ledger.usage.values()],
            "model_sha256": checkpoint_hash, "replay_start": self.last_step, "replay_sha256": _sha256_file(replay),
        }
        _write_json(ledger, record)
        self.history.append(record)
        self.ledger.finished = []
        self._refresh_csv()
        self._write_summary("running")
        for name, value in update.items():
            if name != "experiment_id" and value is not None:
                model.logger.record(f"experiment/{name}", value)
        model.logger.dump(step)
        print(f"{self.condition.id} {step:,}/{self.requested:,} transitions "
              f"and {model._n_updates:,} gradient updates", flush=True)

    def _learn(self, environment: dict) -> None:
        usage = self.history[-1]["seed_usage"] if self.history else []
        workers = [partial(_training_env, self.condition, self.seed, rank,
                           {row["env_seed"]: row["steps"] for row in usage if row["worker"] == rank})
                   for rank in range(self.n_envs)]
        set_random_seed(self.seed)
        env = SubprocVecEnv(workers, start_method="fork")
        logger = None
        try:
            if self.history:
                model = RecordedSAC.load(self._paths(self.last_step)[0], env=env, device="cpu")
                self._load_replay(model)
                _restore_rng(model.sac_training_rng)
            else:
                model = RecordedSAC("MlpPolicy", env, device="cpu", seed=self.seed, **self.parameters,
                                    policy_kwargs={"net_arch": NET_ARCH, "activation_fn": torch.nn.Tanh})
                set_lookahead_model_metadata(model, self.profile.lookahead_config)
            validate_lookahead_model_metadata(model, self.profile.lookahead_config)
            self.ledger = TransitionLedger(self.condition, self.n_envs, float(environment["control_dt"]), usage)
            remaining = self.requested - self.last_step
            if remaining > 0:
                logger = configure(str(self.run_dir / "logs" / f"from_{self.last_step:08d}_{time.time_ns()}"),
                                   ["stdout", "tensorboard"])
                model.set_logger(logger)
                model.recorder = self._record
                model.learn(total_timesteps=remaining, callback=self.ledger, reset_num_timesteps=not self.history)
            if model.num_timesteps != self.requested or self.last_step != self.requested:
                raise RuntimeError(f"SAC stopped before finishing {self.requested} transitions")
            pending = self.final_model.with_suffix(".tmp.zip")
            shutil.copyfile(self._paths(self.last_step)[0], pending)
            reloaded = SAC.load(pending, device="cpu")
            validate_lookahead_model_metadata(reloaded, self.profile.lookahead_config)
            if _weights_sha256(model.policy) != _weights_sha256(reloaded.policy):
                raise ValueError(f"Reloaded SAC policy differs from its saved checkpoint: {pending}")
            digest = _sha256_file(pending)
            pending.replace(self.final_model)
            self._write_summary("success", model_sha256=digest, model=str(self.final_model))
        finally:
            env.close()
            if logger is not None:
                logger.close()

    def run(self) -> None:
        if self.n_envs != 4 or self.seed != 0:
            raise ValueError("The matched A-series comparison requires four environments and seed 0")
        with _run_lock(self.run_dir):
            if not self.resume and any(path.name != ".training.lock" for path in self.run_dir.iterdir()):
                raise FileExistsError(f"Existing training run requires --resume: {self.run_dir}")
            environment = env_description(self.condition.map_name, self.condition.map_seeds, self.condition.speed_kmh)
            if environment["action_space"] != {"type": "Box", "shape": [2], "dtype": "float32",
                                                "low": [-1.0, -1.0], "high": [1.0, 1.0]}:
                raise ValueError("SAC requires the continuous two-channel MetaDrive environment")
            effective = json.loads(json.dumps(self._effective(environment)))
            if self.config.exists():
                stored = _read_json(self.config)
                stored["profile"] = effective["profile"]
                stored["environment"]["source"]["path"] = effective["environment"]["source"]["path"]
                if stored != effective:
                    raise ValueError(f"Effective configuration differs from {self.config}")
            else:
                _write_json(self.config, effective)
            self.checkpoints.mkdir(exist_ok=True)
            self.replay.mkdir(exist_ok=True)
            self._read_history()
            if self.history:
                self.elapsed_before_resume = self.history[-1]["update"]["elapsed_seconds"]
            if self.summary.exists():
                previous = _read_json(self.summary)
                if previous["status"] == "success":
                    if (_sha256_file(self.final_model) != previous["model_sha256"]
                            or self.last_step != self.requested):
                        raise ValueError(f"Invalid completed SAC model at {self.run_dir}")
                    print(f"{self.condition.id} already complete: {self.final_model}", flush=True)
                    return
            self._refresh_csv()
            self._write_summary("running")
            try:
                self._learn(environment)
            except KeyboardInterrupt:
                self._write_summary("interrupted")
                raise
            except Exception as error:
                self._write_summary("failed", error=f"{type(error).__name__}: {error}")
                raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", action="append", choices=A_IDS, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Use 512 transitions on a separate output root")
    args = parser.parse_args(argv)
    if args.smoke and args.output_root.resolve() == DEFAULT_OUTPUT.resolve():
        parser.error("--smoke requires a separate --output-root")
    torch.set_num_threads(1)
    for condition in dict.fromkeys(args.id):
        try:
            SACRun(CONDITIONS[condition], args.output_root, resume=args.resume, smoke=args.smoke).run()
        except KeyboardInterrupt:
            print(f"{condition} interrupted. Resume from the latest committed checkpoint.", file=sys.stderr)
            return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
