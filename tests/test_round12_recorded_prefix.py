from gymnasium.spaces import Box
import numpy as np
import pytest

from experiments.scs_transfer.round12_evaluate import _RecordedPrefixPolicy


class FixedPolicy:
    action_space = Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def __init__(self, *actions):
        self.actions = iter(actions)

    def predict(self, observation, deterministic):
        assert deterministic
        return next(self.actions), observation


def test_recorded_prefix_preserves_ordinary_actions_and_hands_off_to_live_policy():
    archive = np.array([0.1089646518, 0.3855217993], dtype=np.float32)
    recomputed = np.array([0.1089646369, 0.3855218291], dtype=np.float32)
    next_action = np.array([-0.25, -0.50], dtype=np.float32)
    wrapped = _RecordedPrefixPolicy(FixedPolicy(recomputed, next_action),
                                     [{"step": 1, "requested_action": archive.tolist()}])

    np.testing.assert_array_equal(wrapped.predict("before", deterministic=True)[0], archive)
    action, state = wrapped.predict("branch", deterministic=True)
    np.testing.assert_array_equal(action, next_action)
    assert state == "branch"
    assert wrapped.position == wrapped.recomputed_difference_count == 1
    np.testing.assert_array_equal(wrapped.max_recomputed_error,
                                  np.abs(recomputed.astype("float64") - archive.astype("float64")))


@pytest.mark.parametrize("record", (
    {"step": 2, "requested_action": [0.0, 0.0]},
    {"step": 1, "requested_action": [0.0, 2.0]},
    {"step": 1, "requested_action": [0.1, 0.0]},
))
def test_recorded_prefix_rejects_a_missing_step_or_action_that_requires_conversion(record):
    with pytest.raises(ValueError, match="invalid or inexact"):
        _RecordedPrefixPolicy(FixedPolicy(), [record])
