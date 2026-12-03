"""PPO settings for the four hyperparameter trials."""

from dataclasses import dataclass


NUM_ENVS = 32
N_STEPS = 1024
INITIAL_LEARNING_RATE = 0.0003


@dataclass(frozen=True)
class Trial:
    batch_size: int
    n_epochs: int
    final_learning_rate: float = INITIAL_LEARNING_RATE


TRIALS = {
    "A": Trial(batch_size=64, n_epochs=10),
    "B": Trial(batch_size=256, n_epochs=10),
    "C": Trial(batch_size=256, n_epochs=5),
    "D": Trial(batch_size=256, n_epochs=5, final_learning_rate=0.00003),
}


@dataclass(frozen=True)
class LinearRolloutLearningRate:
    final_learning_rate: float
    rollouts: int

    def __call__(self, progress_remaining: float) -> float:
        # SB3 advances progress after collecting each rollout. The first
        # optimization takes place with exactly (rollouts - 1) / rollouts left.
        remaining_after_first = 1.0 - 1.0 / self.rollouts
        if progress_remaining >= remaining_after_first:
            return INITIAL_LEARNING_RATE
        if progress_remaining <= 0.0:
            return self.final_learning_rate
        fraction = progress_remaining / remaining_after_first
        return self.final_learning_rate + fraction * (INITIAL_LEARNING_RATE - self.final_learning_rate)
