"""Use the author's LPPO directly, with the fork selected per process via PYTHONPATH."""

from __future__ import annotations

from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path


AUTHOR_REPOSITORY = "https://github.com/maymac00/mo-stable-baselines3"
AUTHOR_COMMIT = "b71bbdfacf9cb4f26a41cf6a1761913d68b06c58"
# Fingerprint the actual imported sources. A package version alone cannot identify the fork.
SOURCE_SHA256 = "f273def68097956d09792572d4c3be24a55fa577c8cbb6b29464bf7b67fdc20e"
BETA = (4.0, 1.0)
INITIAL_TAU = 0.005
ETA = 0.001
ROLLOUT_STEPS = 2_000
SMOKE_ROLLOUT_STEPS = 8
BATCH_SIZE = 125
N_EPOCHS = 10
ACTOR_LR = 3e-4
CRITIC_LR = 1e-3


def check_source() -> Path:
    """Accept the pinned source tree, including checkouts using Windows line endings."""
    spec = find_spec("stable_baselines3")
    if spec is None or spec.origin is None:
        raise RuntimeError(f"Set PYTHONPATH to the root of {AUTHOR_REPOSITORY} at {AUTHOR_COMMIT}")
    root = Path(spec.origin).resolve().parent
    digest = sha256()
    for path in sorted(root.rglob("*.py"), key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    if digest.hexdigest() != SOURCE_SHA256 or (root / "version.txt").read_text().strip() != "2.6.0a1":
        raise RuntimeError(
            f"Unexpected stable_baselines3 at {root}. Set PYTHONPATH to the root of "
            f"{AUTHOR_REPOSITORY} at {AUTHOR_COMMIT} for this command."
        )
    return root


def tolerance(progress_remaining: float) -> float:
    return INITIAL_TAU * progress_remaining


def make_model(env, seed: int, *, smoke: bool = False):
    """Start a new two-objective learner. The caller owns the Gymnasium environment."""
    check_source()
    from stable_baselines3.common.buffers import MoRolloutBuffer
    from stable_baselines3.common.vec_env import MoDummyVecEnv
    from stable_baselines3.lppo import LPPO

    if env.observation_space.shape != (296,) or env.action_space.shape != (2,):
        raise ValueError("Expected 296 observations and two continuous controls")
    model = LPPO(
        "MoMlpPolicy", MoDummyVecEnv([lambda: env], n_objectives=2), n_objectives=2,
        policy_kwargs={"n_objectives": 2},
        rollout_buffer_class=MoRolloutBuffer, rollout_buffer_kwargs={"n_objectives": 2},
        beta_values=list(BETA), eta_values=[ETA], tolerance=tolerance,
        learning_rate=[ACTOR_LR, CRITIC_LR],
        n_steps=SMOKE_ROLLOUT_STEPS if smoke else ROLLOUT_STEPS,
        batch_size=SMOKE_ROLLOUT_STEPS if smoke else BATCH_SIZE,
        n_epochs=N_EPOCHS, seed=seed, device="cpu",
    )
    model.author_commit = AUTHOR_COMMIT
    return model


def load_model(path: Path | str, device: str = "cpu"):
    """Load the native SB3 zip, including the fork's two optimizer states."""
    check_source()
    from stable_baselines3.lppo import LPPO

    model = LPPO.load(path, device=device)
    if (getattr(model, "author_commit", None) != AUTHOR_COMMIT or model.n_objectives != 2
            or model.observation_space.shape != (296,) or model.action_space.shape != (2,)):
        raise ValueError(f"Incompatible LPPO checkpoint: {path}")
    return model


def describe(model) -> dict:
    """Record the resolved algorithm settings, including upstream defaults."""
    return {
        "repository": AUTHOR_REPOSITORY, "commit": AUTHOR_COMMIT, "source_sha256": SOURCE_SHA256,
        "policy": type(model.policy).__name__, "rollout_buffer": type(model.rollout_buffer).__name__,
        "vec_env": type(model.get_env()).__name__, "num_envs": model.n_envs,
        "seed": model.seed, "device": str(model.device), "objectives": ["safety", "task"],
        "observation_shape": model.observation_space.shape, "action_shape": model.action_space.shape,
        "n_steps": model.n_steps, "batch_size": model.batch_size, "n_epochs": model.n_epochs,
        "actor_lr": model.policy.actor_optimizer.param_groups[0]["lr"],
        "critic_lr": model.policy.critic_optimizer.param_groups[0]["lr"], "lr_schedule": "constant",
        "beta": model.beta_values.tolist(), "eta": model.eta_values.tolist(),
        "eta_basis": (
            "Local assumption, not specified in the paper. With a -2000 failure, a long GAE trace, "
            "gamma=0.99, lambda=0.95 and 2000 transitions, one extra failure can contribute about "
            "16.8 to the mean raw loss. For a loss difference of 16.8, eta=0.001 changes mu by "
            "0.0168 versus 42 at the former local eta=2.5."
        ),
        "tau": {"initial": model.tolerance(1), "final": model.tolerance(0),
                "schedule": "linear, measured at rollout end over the full training budget"},
        "recent_losses_length": model.recent_losses[0].maxlen,
        "mu_warmup_updates": model.recent_losses[0].maxlen // 2,
        "gamma": model.gamma, "gae_lambda": model.gae_lambda, "clip_range": model.clip_range(1),
        "clip_range_vf": model.clip_range_vf, "ent_coef": model.ent_coef, "vf_coef": model.vf_coef,
        "max_grad_norm": model.max_grad_norm, "net_arch": model.policy.net_arch,
        "activation": model.policy.activation_fn.__name__, "separate_critics": model.policy.separate_critics,
        "normalize_advantage": model.normalize_advantage,
        "normalize_advantage_per_objective": model.normalize_advantage_per_objective,
        "normalize_observation": False, "normalize_reward": False,
    }
