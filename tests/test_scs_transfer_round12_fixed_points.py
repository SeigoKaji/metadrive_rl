from types import SimpleNamespace

import numpy as np
import pytest

from lookahead_learning.adapter import wrap_lookahead_env
from lookahead_learning.checkpoint import (
    CheckpointContractError,
    set_lookahead_model_metadata,
    validate_lookahead_model_metadata,
)
from lookahead_learning.test_prediction_env import MotionHost
from lookahead_learning.test_time_horizon_profile import PROFILE


CONTROL = [5, 25, 50, 75, 100]
DENSE = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]


def test_fixed_points_keep_the_shared_scaling_and_mask_the_route_end():
    # The ego starts at 10 m along a 55 m route, so 45 m ahead is the last valid point.
    observations = []
    for options in (PROFILE, {**PROFILE, "route_point_distances_m": DENSE}):
        env = wrap_lookahead_env(MotionHost(length=55.0, speed=10.0), **options)
        try:
            obs, _ = env.reset(seed=0)
            assert env.observation_space.contains(obs)
            observations.append(obs)
        finally:
            env.close()

    sparse, dense = observations
    np.testing.assert_array_equal(sparse[:-15], dense[:-45])
    sparse_points = sparse[-15:].reshape(-1, 3)
    dense_points = dense[-45:].reshape(-1, 3)
    for distance in sorted(set(CONTROL) & set(DENSE)):
        np.testing.assert_array_equal(sparse_points[CONTROL.index(distance)], dense_points[DENSE.index(distance)])
    for distance, point in zip(DENSE, dense_points, strict=True):
        expected = (0.5 + distance / 200, 0.5, 1) if distance <= 45 else (0.5, 0.5, 0)
        np.testing.assert_allclose(point, expected)


def test_checkpoints_distinguish_spacing_even_at_the_same_dimension():
    old, new = SimpleNamespace(), SimpleNamespace()
    settings = {**PROFILE, "route_point_distances_m": DENSE}
    set_lookahead_model_metadata(old, PROFILE)
    set_lookahead_model_metadata(new, settings)
    validate_lookahead_model_metadata(old, PROFILE)
    validate_lookahead_model_metadata(new, settings)
    assert old.route_points_spec["distances_m"] == CONTROL
    assert new.route_points_spec["distances_m"] == DENSE
    different_spacing = {**settings, "route_point_distances_m": [4, *DENSE[1:]]}
    for model, incompatible in ((old, settings), (new, PROFILE), (new, different_spacing)):
        with pytest.raises(CheckpointContractError):
            validate_lookahead_model_metadata(model, incompatible)
