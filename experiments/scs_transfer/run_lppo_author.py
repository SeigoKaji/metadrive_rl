"""Train one fresh author LPPO and evaluate its saved checkpoints on its training scenes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time

from project_paths import PROJECT_ROOT

from . import lppo_author


BUDGETS = (1_000_000, 10_000_000)
EVAL_EVERY = 20_000
EVAL_SEED = 0


def _evaluate(model_path: Path, digest: str, record: bool, scenes: tuple[str, ...]) -> dict:
    """Run the standard CLI in the evaluation process, keeping MetaDrive and RNGs separate."""
    import evaluate

    accepted, gif_status = {}, {}
    for scene in scenes:
        directory = model_path.parent / scene
        code = evaluate.main([
            "--lppo-scene", scene, "--model", str(model_path), "--lppo-output-dir", str(directory),
            "--seed", str(EVAL_SEED), "--device", "cpu", "--deterministic",
            "--record-gif" if record else "--no-record-gif",
        ])
        if code != 0:
            raise RuntimeError(f"evaluate.py exited with {code} for {scene}")
        result = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
        episodes = result["episodes"]
        if (result["evaluation_status"] != "success" or result["model"]["sha256"] != digest
                or result["scene_id"] != scene or result["rl_seed"] != EVAL_SEED
                or result["deterministic"] is not True or len(episodes) != 1
                or episodes[0]["scene_id"] != scene or type(episodes[0]["acceptance_passed"]) is not bool):
            raise RuntimeError(f"Unexpected evaluation result for {scene} at {directory}")
        accepted[scene] = episodes[0]["acceptance_passed"]
        # evaluate.py deliberately reports recording errors separately from policy success.
        gif_status[scene] = result.get("gif", {}).get("status", "missing")
    return {"acceptance_passed": accepted, "gif_status": gif_status}


def _checkpoint(root: Path, model, evaluator, *, final: bool, record: bool) -> dict:
    from train import _sha256_file

    directory = root / "checkpoints" / f"{model.num_timesteps:08d}"
    directory.mkdir(parents=True)
    path = directory / "model.zip"
    model.save(path)
    digest = _sha256_file(path)
    scenes = tuple(model.training_context["training_scenes"])
    evaluation = evaluator.submit(_evaluate, path, digest, record, scenes).result()
    expected = set(scenes)
    if (not expected or evaluation["acceptance_passed"].keys() != expected
            or evaluation["gif_status"].keys() != expected):
        raise RuntimeError(f"Expected evaluation and recording results for exactly {scenes}")
    if _sha256_file(path) != digest:
        raise RuntimeError("Model changed during evaluation")
    if final:
        shutil.copyfile(path, root / "final.zip")
        if _sha256_file(root / "final.zip") != digest:
            raise RuntimeError("Final model differs from the evaluated checkpoint")
    return {**evaluation, "model_sha256": digest, "all_passed": all(evaluation["acceptance_passed"].values())}


def _config(model, every: int, record_final: bool) -> dict:
    import stable_baselines3
    import torch
    from train import _runtime_versions, _sha256_file
    from . import lppo_metrics, lppo_scenes

    scenes = model.training_context["training_scenes"]
    versions = _runtime_versions()
    # Distribution metadata can refer to stock SB3 while this process uses the source checkout.
    versions["installed_stable_baselines3"] = versions["stable_baselines3"]
    versions["stable_baselines3"] = stable_baselines3.__version__
    files = (
        Path(__file__), Path(lppo_author.__file__), Path(lppo_scenes.__file__),
        Path(lppo_metrics.__file__), PROJECT_ROOT / "evaluate.py",
    )
    return {
        **model.training_context, "algorithm": "LPPO", "lppo": lppo_author.describe(model),
        "runtime_versions": versions, "torch_threads": torch.get_num_threads(),
        "code_sha256": {str(path.relative_to(PROJECT_ROOT)): _sha256_file(path) for path in files},
        "scene_specs": {scene: asdict(lppo_scenes.SCENE_SPECS[scene]) for scene in scenes},
        "scene_selection": "At reset choose the fewest transitions, breaking ties in training_scenes order.",
        "horizon": lppo_scenes.HORIZON, "max_speed_kmh": lppo_scenes.MAX_SPEED_KMH,
        "evaluation": {
            "scenes": scenes, "every_steps": every, "after_update": True,
            "seed": EVAL_SEED, "device": "cpu", "deterministic": True, "episodes_per_scene": 1,
            "entrypoint": "evaluate.py", "separate_process": True, "record_final": record_final,
        },
    }


def _initialization(model, env) -> dict:
    from torch.nn.utils import parameters_to_vector

    policy = model.policy
    if (model.num_timesteps or model._n_updates or model.mu_values.any() or any(model.recent_losses)
            or policy.actor_optimizer.state or policy.critic_optimizer.state or any(env.scene_steps.values())):
        raise RuntimeError("Expected a fresh learner and environment")
    weights = parameters_to_vector(policy.parameters()).detach().cpu().numpy()
    return {
        **model.training_context, "source_model_sha256": None,
        "policy_sha256": sha256(weights.tobytes()).hexdigest(), "num_timesteps": model.num_timesteps,
        "mu": model.mu_values.tolist(), "scene_steps": dict(env.scene_steps),
        "actor_optimizer_state_entries": len(policy.actor_optimizer.state),
        "critic_optimizer_state_entries": len(policy.critic_optimizer.state),
    }


def _learn(root: Path, model, env, summary: dict, every: int, record_final: bool) -> None:
    import numpy as np
    from stable_baselines3.common.callbacks import BaseCallback
    from evaluation_results import _write_json, _write_jsonl_record

    total = summary["planned_transitions"]

    class Progress(BaseCallback):
        # SB3 calls on_rollout_end *before* train(). Use the next rollout start
        # and the final training end so every saved policy includes the update.
        def _on_rollout_start(self):
            if self.num_timesteps:
                self._after_update()
            self.rewards = np.zeros(2, dtype=np.float64)
            self.episodes = 0

        def _on_step(self):
            # Capture the two raw rewards before SB3 adds timeout bootstraps.
            self.rewards += self.locals["rewards"][0]
            self.episodes += int(self.locals["dones"][0])
            return True

        def _on_training_end(self):
            self._after_update()

        def _after_update(self):
            step = self.num_timesteps
            updates = summary["rollouts_completed"] + 1
            counts = dict(env.scene_steps)
            previous = summary["scene_steps"]
            if (step != updates * model.n_steps or model._n_updates != updates * model.n_epochs
                    or sum(counts.values()) != step or counts.keys() != previous.keys()
                    or any(counts[s] < previous[s] for s in counts)):
                raise RuntimeError(f"Unexpected training progress at {step}: {counts}")
            final = step == total
            progress = {"actual_training_transitions": step, "rollouts_completed": updates, "scene_steps": counts}
            summary.update(progress)
            row = {
                **model.training_context, **progress, "final": final,
                "training_config_sha256": summary["training_config_sha256"],
                "rollout_episodes": self.episodes, "rollout_reward_sums": self.rewards.tolist(),
                "training": dict(self.logger.name_to_value),
            }
            if step % every == 0 or final:
                evaluation = _checkpoint(root, model, evaluator, final=final, record=final and record_final)
                row.update(evaluation)
                summary.update(last_evaluation_step=step, last_evaluation=evaluation)
                if final:
                    summary.update(model_sha256=evaluation["model_sha256"], final_passed=evaluation["all_passed"])
                    summary["gif_retry_scenes"] = [
                        scene for scene, status in evaluation["gif_status"].items()
                        if record_final and status != "success"
                    ]
                    if summary["gif_retry_scenes"]:
                        print(f"gif_retry_scenes={summary['gif_retry_scenes']}", flush=True)
                print(f"group={summary['group']} seed={model.seed} steps={step}/{total} "
                      f"acceptance_passed={evaluation['acceptance_passed']}", flush=True)
            _write_jsonl_record(history, row)
            _write_json(root / "training_summary.json", summary)

    with (
        (root / "history.jsonl").open("x", encoding="utf-8") as history,
        ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as evaluator,
    ):
        # One learn() call keeps the tolerance schedule continuous across evaluations.
        model.learn(total_timesteps=total, callback=Progress(), log_interval=1)
        if model.num_timesteps != total or summary.get("last_evaluation_step") != total:
            raise RuntimeError("Training ended without the requested final evaluation")


def _train(root: Path, args: argparse.Namespace) -> None:
    from stable_baselines3.common.utils import set_random_seed
    from evaluation_results import _write_json
    from train import _sha256_file
    from .lppo_scenes import GROUPS, make_training_env

    context = {
        "group": args.group, "training_scenes": list(GROUPS[args.group]), "rl_seed": args.seed,
        "planned_transitions": args.steps, "smoke": args.smoke,
    }
    summary = {
        **context, "status": "running", "actual_training_transitions": 0,
        "rollouts_completed": 0, "scene_steps": dict.fromkeys(context["training_scenes"], 0),
    }
    every = lppo_author.SMOKE_ROLLOUT_STEPS if args.smoke else EVAL_EVERY
    started = time.monotonic()
    _write_json(root / "training_summary.json", summary)
    try:
        set_random_seed(args.seed)
        with closing(make_training_env(args.group)) as env:
            model = lppo_author.make_model(env, args.seed, smoke=args.smoke)
            model.training_context = context
            _write_json(root / "effective_config.json", _config(model, every, args.record_gif))
            summary["training_config_sha256"] = _sha256_file(root / "effective_config.json")
            _write_json(root / "initialization.json", _initialization(model, env))
            _learn(root, model, env, summary, every, args.record_gif)
        summary["status"] = "success"
    except BaseException as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        summary["elapsed_seconds"] = time.monotonic() - started
        _write_json(root / "training_summary.json", summary)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--group", choices=("A", "B", "C", "D"), required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--steps", type=int, choices=BUDGETS)
    budget.add_argument("--smoke", action="store_true", help="Run two 8-step updates and evaluate both")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--record-gif", action=argparse.BooleanOptionalAction, default=True,
                        help="Use evaluate.py's standard recording for the final checkpoint only")
    args = parser.parse_args(argv)
    if args.smoke:
        args.steps = 2 * lppo_author.SMOKE_ROLLOUT_STEPS
    budget_dir = "smoke" if args.smoke else str(args.steps)
    root = args.output_root.resolve() / args.group / budget_dir / f"seed{args.seed}"
    if root.resolve() != root:
        parser.error("Run directories must stay inside the output root")
    if root.exists():
        raise FileExistsError(root)
    lppo_author.check_source()
    root.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg",
        MPLCONFIGDIR=str(root / ".mplconfig"), SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
        PYGAME_HIDE_SUPPORT_PROMPT="1",
    )
    import torch

    torch.set_num_threads(1)
    _train(root, args)


if __name__ == "__main__":
    main()
