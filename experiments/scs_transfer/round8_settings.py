"""Fixed layouts and conditions for the round 8 intersection comparison."""

from dataclasses import dataclass

from .round6_settings import N_STEPS, NUM_ENVS


MAP_SEEDS = {"X-R": 0, "X-L": 5}
REQUESTED_TIMESTEPS = 600_000
ROLLOUT_SIZE = NUM_ENVS * N_STEPS
CHECKPOINTS = tuple(range(ROLLOUT_SIZE, REQUESTED_TIMESTEPS + ROLLOUT_SIZE, ROLLOUT_SIZE))


@dataclass(frozen=True)
class Variant:
    name: str
    trial: str | None
    hidden_width: int


WIDTH_VARIANTS = (Variant("01_D_256", "D", 256), Variant("02_A_256", "A", 256))
POINTS_VARIANT = Variant("03_selected_256_points", None, 256)
BASELINES = (Variant("baseline_D_64", "D", 64), Variant("baseline_A_64", "A", 64))
VARIANTS = (*WIDTH_VARIANTS, POINTS_VARIANT, *BASELINES)
