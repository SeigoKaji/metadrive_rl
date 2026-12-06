"""Configuration, saved model compatibility, and host preview acceptance."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from . import geometry
from .adapter import MetaDrivePreviewProvider, wrap_lookahead_env
from .checkpoint import (
    CheckpointContractError,
    resolve_lookahead_config,
    set_lookahead_model_metadata,
    validate_lookahead_model_metadata,
)
from .test_prediction_env import MotionHost


PROFILE = {
    "lookahead_time_s": 5.0,
    "lookahead_times_s": [1.0, 2.0, 3.0, 4.0, 5.0],
    "lateral_lookahead_s": 1.0,
    "observation_normalization_m": 100.0,
    "lateral_accel_reward_enabled": True,
    "route_points_enabled": True,
}


@pytest.mark.parametrize("times", ([], [5, 2], [2, 2, 5], [1, 4], [0, 5], [True, 5], [float("nan"), 5]))
def test_config_rejects_incompatible_time_points(times):
    with pytest.raises(ValueError, match="lookahead_times_s"):
        resolve_lookahead_config({**PROFILE, "lookahead_times_s": times})


def test_checkpoint_preserves_observation_and_lateral_horizons():
    model = SimpleNamespace()
    set_lookahead_model_metadata(model, PROFILE)
    assert model.lookahead_schema_version == 6
    validate_lookahead_model_metadata(model, PROFILE)
    assert model.route_points_spec["distances_m"] == [5, 25, 50, 75, 100]
    for difference in (
        {"lookahead_times_s": [2, 3, 4, 5]},
        {"lateral_lookahead_s": 5},
        {"observation_normalization_m": 10},
    ):
        with pytest.raises(CheckpointContractError):
            validate_lookahead_model_metadata(model, {**PROFILE, **difference})
    model.lookahead_schema_version = 5
    with pytest.raises(CheckpointContractError, match="schema v6"):
        validate_lookahead_model_metadata(model, PROFILE)


def test_provider_reuses_projection_and_keeps_short_horizons_near_route_end():
    raw = MotionHost(length=55.0, speed=10.0)
    raw.reset()
    provider = MetaDrivePreviewProvider(
        lookahead_time_s=5, lookahead_times_s=[1, 2, 3, 4, 5], lateral_lookahead_s=1,
        observation_normalization_m=100, include_lateral_accel=True, route_points_enabled=True,
    )
    provider.reset(raw)
    with patch.object(geometry, "project_to_path", wraps=geometry.project_to_path) as project:
        preview = provider(raw)
    assert project.call_count == 1
    assert preview["invalid_reason"] == "lookahead_past_route_end"
    assert [point["preview_valid"] for point in preview["time_previews"]] == [True, True, True, True, False]
    np.testing.assert_allclose(
        [point["q_xy"] for point in preview["time_previews"][:4]], [(20, 0), (30, 0), (40, 0), (50, 0)],
    )
    assert preview["lateral_reference"].s_goal_m == 20
    assert preview["lateral_reference"].valid
    assert preview["route_points"].observation[2::3] == (1.0, 1.0, 0.0, 0.0, 0.0)


def test_observation_layout_has_one_group_per_time_then_the_five_spatial_points():
    raw = MotionHost(length=55.0, speed=10.0)
    multi = wrap_lookahead_env(raw, **PROFILE)
    single = wrap_lookahead_env(
        MotionHost(length=55.0, speed=10.0), **{key: value for key, value in PROFILE.items() if key != "lookahead_times_s"},
    )
    multi_obs, _ = multi.reset(seed=0)
    single_obs, _ = single.reset(seed=0)
    assert multi_obs.shape == (7 + 15 + 15,)
    assert single_obs.shape == (7 + 3 + 15,)
    assert multi.observation_space.contains(multi_obs)
    assert single.observation_space.contains(single_obs)
    np.testing.assert_allclose(
        multi_obs[7:22], [.55, .5, 1, .60, .5, 1, .65, .5, 1, .70, .5, 1, .5, .5, 0],
    )
    np.testing.assert_array_equal(single_obs[7:10], (.5, .5, 0))
    np.testing.assert_array_equal(multi_obs[-15:], single_obs[-15:])
