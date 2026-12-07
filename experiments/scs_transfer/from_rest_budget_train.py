"""Train one fresh standing-start PPO budget using the selected round 8 settings."""

from __future__ import annotations

import argparse
from dataclasses import replace
import fcntl
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from project_paths import OUTPUT_DIR

from .round8_settings import POINTS_VARIANT, REQUESTED_TIMESTEPS


DEFAULT_OUTPUT = OUTPUT_DIR / "r8_from_rest_budget"
DEFAULT_PROFILE = OUTPUT_DIR / "ppo_round8" / POINTS_VARIANT.name / "input_profile.toml"
BUDGETS = (REQUESTED_TIMESTEPS, 1_200_000)
TRIALS = {"X-R": "D", "X-L": "A"}


def _freeze_profile(root: Path, source: Path | None) -> Path:
    frozen = root / "input_profile.toml"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".profile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if frozen.is_file():
            if source is not None and source.read_bytes() != frozen.read_bytes():
                raise ValueError(f"Input profile differs from {frozen}. Use a separate output root.")
        else:
            content = (source or DEFAULT_PROFILE).read_bytes()
            with NamedTemporaryFile(dir=root, delete=False) as stream:
                pending = Path(stream.name)
                try:
                    stream.write(content)
                    stream.close()
                    pending.replace(frozen)
                finally:
                    pending.unlink(missing_ok=True)
    return frozen


def _train(
    root: Path, model_id: str, budget: int, *, resume: bool, smoke: bool, trial: str | None = None,
    require_cuda: bool = False, expected_prediction_reward_weight: float = 0.6, **environment_options,
) -> None:
    selected_trial = TRIALS[model_id] if trial is None else trial
    if selected_trial not in TRIALS.values():
        raise ValueError(f"Standing-start budget trials support A or D, got {selected_trial!r}")

    import torch

    from .train import ROUND8_CONDITIONS, TrainingRun, _weights_sha256, _write_json

    class StandingStartRun(TrainingRun):
        def _create_model(self, env, source):
            if source is not None:
                raise RuntimeError("Standing-start budget trials require a fresh PPO model")
            model = super()._create_model(env, source)
            if require_cuda and (
                model.device.type != "cuda"
                or model.rollout_buffer.device.type != "cuda"
                or any(parameter.device.type != "cuda" for parameter in model.policy.parameters())
            ):
                raise RuntimeError("This experiment requires GPU PPO training. CPU fallback is disabled.")
            if self.history:
                return model
            log_std = model.policy.log_std
            std = log_std.detach().exp().cpu().tolist()
            optimizer_entries = len(model.policy.optimizer.state)
            if model.num_timesteps != 0 or optimizer_entries or std != [1.0, 1.0] or not log_std.requires_grad:
                raise RuntimeError("Expected timestep zero, empty Adam state, and trainable steering and pedal stds of 1")
            if model.action_space.low.tolist() != [-1.0, -1.0] or model.action_space.high.tolist() != [1.0, 1.0]:
                raise RuntimeError("Expected the standard steering and pedal action bounds [-1, 1]")
            _write_json(self.run_dir / "initialization.json", {
                "source_model_sha256": self.source_model_sha256,
                "rl_seed": self.seed,
                "timesteps": int(model.num_timesteps),
                "policy_sha256": _weights_sha256(model.policy),
                "optimizer": type(model.policy.optimizer).__name__,
                "optimizer_state_entries": optimizer_entries,
                "steer_std": std[0],
                "pedal_std": std[1],
                "log_std_trainable": log_std.requires_grad,
                "action_low": model.action_space.low.tolist(),
                "action_high": model.action_space.high.tolist(),
            })
            return model

        def _record(self, model):
            if require_cuda and not self.history:
                optimizer = model.policy.optimizer
                states = list(optimizer.state.values())
                moment_devices = {
                    str(state[key].device)
                    for state in states for key in ("exp_avg", "exp_avg_sq")
                }
                parameter_device = str(next(model.policy.parameters()).device)
                if moment_devices != {parameter_device}:
                    raise RuntimeError(f"Expected Adam moments on {parameter_device}, got {moment_devices}")
                _write_json(self.run_dir / "training_devices.json", {
                    "policy_parameters": parameter_device,
                    "sampled_rollout_batches": str(model.rollout_buffer.device),
                    "adam_moments": sorted(moment_devices),
                    "adam_step_counters": sorted({str(state["step"].device) for state in states}),
                    "first_verified_transitions": int(model.num_timesteps),
                })
            super()._record(model)

    torch.set_num_threads(1)
    condition = replace(ROUND8_CONDITIONS[model_id], speed_kmh=0, requested_total_timesteps=budget)
    run = StandingStartRun(condition, root, resume, smoke, selected_trial, POINTS_VARIANT.hidden_width,
                           expected_prediction_reward_weight=expected_prediction_reward_weight,
                           **environment_options)
    if run.seed != 0 or not run.lookahead_config.get("route_points_enabled"):
        raise ValueError("Expected the round 8 five-point input profile with RL seed 0")
    if require_cuda and (run.training["device"] != "cuda" or torch.cuda.is_initialized()):
        raise RuntimeError("CUDA training must be configured and initialized after the simulation workers fork")
    run.run()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=TRIALS, required=True)
    parser.add_argument("--budget", type=int, choices=BUDGETS, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--profile", type=Path, help="Round 8 five-point input profile")
    parser.add_argument("--resume", action="store_true", help="Resume this budget from its latest checkpoint")
    parser.add_argument("--smoke", action="store_true", help="Use two 8-step rollouts at a separate output root")
    args = parser.parse_args()
    root = args.output_root.resolve()
    if args.smoke and root == DEFAULT_OUTPUT:
        parser.error("--smoke requires a separate --output-root")
    profile = _freeze_profile(root, args.profile)
    os.environ.update(SCS_TRANSFER_PROFILE=str(profile), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(root / ".mplconfig"),
                      SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1")
    _train(root / str(args.budget), args.model, args.budget, resume=args.resume, smoke=args.smoke)


if __name__ == "__main__":
    main()
