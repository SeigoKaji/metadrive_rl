"""Portable lookahead configuration and checkpoint compatibility contracts.

This module intentionally uses only the Python standard library.  It does not
load PPO, inspect tensors, import the host project, or write metadata.  A
runner may use :func:`resolve_lookahead_config` for the TOML-facing settings and
attach the resulting mapping to a PPO object before saving it.  Model
compatibility is checked from those ZIP-carried attributes, so this module
does not require an extra artifact or host-specific metadata.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import NotRequired, TypedDict

from .geometry import INVALID_POINT_OBSERVATION, NORMALIZATION_DISTANCE_M, ROUTE_POINT_DISTANCES_M, ROUTE_POINT_SCALE_M


class CheckpointContractError(ValueError):
    """ZIP-carried lookahead attributes violate the compatibility contract."""


class LookaheadConfig(TypedDict):
    lookahead_m: float
    lookahead_time_s: float | None
    lookahead_times_s: NotRequired[list[float]]
    lateral_lookahead_s: NotRequired[float]
    observation_normalization_m: NotRequired[float]
    prediction_reward_enabled: bool
    prediction_motion_model: str
    prediction_reward_weight: float
    prediction_error_scale_m: float
    pp_weight: float
    lateral_accel_reward_enabled: bool
    max_lateral_accel: float
    lateral_accel_weight: float
    route_points_enabled: NotRequired[bool]
    route_point_distances_m: NotRequired[list[float]]


LOOKAHEAD_DEFAULTS: LookaheadConfig = {
    "lookahead_m": 6.0,
    "lookahead_time_s": None,
    "prediction_reward_enabled": False,
    "prediction_motion_model": "constant_speed",
    "prediction_reward_weight": 0.1,
    "prediction_error_scale_m": 1.0,
    "pp_weight": 0.0,
    "lateral_accel_reward_enabled": False,
    "max_lateral_accel": 0.8,
    "lateral_accel_weight": 0.1,
}
"""Resolved defaults used whenever an explicit ``[lookahead]`` table exists."""

PREDICTION_MOTION_MODELS = ("constant_speed", "constant_acceleration")
LOOKAHEAD_MODEL_SCHEMA_VERSION = 4
ROUTE_POINTS_MODEL_SCHEMA_VERSION = 5
TIME_HORIZONS_MODEL_SCHEMA_VERSION = 6
ROUTE_POINT_DISTANCES_MODEL_SCHEMA_VERSION = 7
LOOKAHEAD_MODEL_CONFIG_ATTRIBUTE = "lookahead_config"
LOOKAHEAD_MODEL_SCHEMA_ATTRIBUTE = "lookahead_schema_version"
ROUTE_POINTS_SPEC_ATTRIBUTE = "route_points_spec"
_TIME_HORIZON_KEYS = {"lookahead_times_s", "lateral_lookahead_s", "observation_normalization_m"}
_LOOKAHEAD_KEYS = frozenset(LOOKAHEAD_DEFAULTS) | {"route_points_enabled", "route_point_distances_m"} | _TIME_HORIZON_KEYS
_MISSING = object()


def route_points_spec(distances_m: Sequence[float] = ROUTE_POINT_DISTANCES_M) -> dict[str, object]:
    """Describe the fixed observation tail for saved models and experiment logs."""

    return {
        "distances_m": list(distances_m),
        "normalization_scale_m": ROUTE_POINT_SCALE_M,
        "feature_order": ["forward_x", "left_y", "valid"],
        "invalid_observation": list(INVALID_POINT_OBSERVATION),
    }


def _lookahead_real(
    value: object,
    *,
    key: str,
    minimum: float,
    minimum_inclusive: bool,
) -> float:
    """Validate one TOML-facing finite scalar without importing root config."""

    location = f"lookahead.{key}"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{location}: boolではない有限の数値で指定してください")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{location}: 有限の数値で指定してください") from error
    if not math.isfinite(number):
        raise ValueError(f"{location}: 有限の数値で指定してください")
    too_small = (
        number < minimum
        if minimum_inclusive
        else number <= minimum
    )
    if too_small:
        comparator = "以上" if minimum_inclusive else "より大きい"
        raise ValueError(f"{location}: {minimum} {comparator}の数値で指定してください")
    return number


def resolve_lookahead_times(value: object, longest: float | None) -> list[float]:
    """Resolve explicit ascending horizons, with the scalar as the longest."""

    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("lookahead.lookahead_times_s: 正の時点を空でない配列で指定してください")
    times = [_lookahead_real(time, key="lookahead_times_s", minimum=0.0, minimum_inclusive=False)
             for time in value]
    if any(before >= after for before, after in zip(times, times[1:])):
        raise ValueError("lookahead.lookahead_times_s: 重複のない昇順で指定してください")
    if times[-1] != longest:
        raise ValueError("lookahead.lookahead_times_s: 最後の値を lookahead_time_s と一致させてください")
    return times


def resolve_route_point_distances(value: object) -> list[float]:
    """Validate an explicit list of positive and strictly increasing arc distances."""

    key = "route_point_distances_m"
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"lookahead.{key}: 正の距離を空でない配列で指定してください")
    distances = [_lookahead_real(distance, key=key, minimum=0.0, minimum_inclusive=False)
                 for distance in value]
    if any(before >= after for before, after in zip(distances, distances[1:])):
        raise ValueError(f"lookahead.{key}: 重複のない昇順で指定してください")
    return distances


def resolve_lookahead_config(value: object) -> LookaheadConfig | None:
    """Resolve an optional TOML ``[lookahead]`` table.

    ``None`` means that the feature is disabled.  Any mapping, including an
    empty one, means enabled and receives the explicit defaults.  This function
    accepts a strict bool switch and finite numeric parameters.  Even inactive
    parameters are validated; their values do not affect model compatibility.
    """

    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("lookahead: TOML tableで指定してください")
    if not all(isinstance(key, str) for key in value):
        raise ValueError("lookahead: table keyは文字列で指定してください")
    unknown = sorted(set(value) - _LOOKAHEAD_KEYS)
    if unknown:
        raise ValueError(f"lookahead: 未対応のkeyがあります: {', '.join(unknown)}")
    enabled = value.get(
        "lateral_accel_reward_enabled", LOOKAHEAD_DEFAULTS["lateral_accel_reward_enabled"]
    )
    if not isinstance(enabled, bool):
        raise ValueError("lookahead.lateral_accel_reward_enabled: boolで指定してください")
    prediction_enabled = value.get("prediction_reward_enabled", False)
    if type(prediction_enabled) is not bool:
        raise ValueError("lookahead.prediction_reward_enabled: boolで指定してください")
    route_points_enabled = value.get("route_points_enabled", False)
    if type(route_points_enabled) is not bool:
        raise ValueError("lookahead.route_points_enabled: boolで指定してください")
    motion_model = value.get("prediction_motion_model", "constant_speed")
    if not isinstance(motion_model, str) or motion_model not in PREDICTION_MOTION_MODELS:
        raise ValueError("lookahead.prediction_motion_model: constant_speed / constant_accelerationで指定してください")
    time = value.get("lookahead_time_s")
    resolved: LookaheadConfig = {
        "lookahead_time_s": None if time is None else _lookahead_real(
            time, key="lookahead_time_s", minimum=0.0, minimum_inclusive=False,
        ),
        "prediction_reward_enabled": prediction_enabled,
        "prediction_motion_model": motion_model,
        "prediction_reward_weight": _lookahead_real(
            value.get("prediction_reward_weight", LOOKAHEAD_DEFAULTS["prediction_reward_weight"]),
            key="prediction_reward_weight", minimum=0.0, minimum_inclusive=True,
        ),
        "prediction_error_scale_m": _lookahead_real(
            value.get("prediction_error_scale_m", LOOKAHEAD_DEFAULTS["prediction_error_scale_m"]),
            key="prediction_error_scale_m", minimum=0.0, minimum_inclusive=False,
        ),
        "lookahead_m": _lookahead_real(
            value.get("lookahead_m", LOOKAHEAD_DEFAULTS["lookahead_m"]),
            key="lookahead_m",
            minimum=0.0,
            minimum_inclusive=False,
        ),
        "pp_weight": _lookahead_real(
            value.get("pp_weight", LOOKAHEAD_DEFAULTS["pp_weight"]),
            key="pp_weight",
            minimum=0.0,
            minimum_inclusive=True,
        ),
        "lateral_accel_reward_enabled": enabled,
        "max_lateral_accel": _lookahead_real(
            value.get("max_lateral_accel", LOOKAHEAD_DEFAULTS["max_lateral_accel"]),
            key="max_lateral_accel",
            minimum=0.0,
            minimum_inclusive=False,
        ),
        "lateral_accel_weight": _lookahead_real(
            value.get("lateral_accel_weight", LOOKAHEAD_DEFAULTS["lateral_accel_weight"]),
            key="lateral_accel_weight",
            minimum=0.0,
            minimum_inclusive=True,
        ),
    }

    if route_points_enabled:
        resolved["route_points_enabled"] = True
    if "route_point_distances_m" in value:
        if not route_points_enabled:
            raise ValueError("lookahead.route_point_distances_m: route_points_enabled = true が必要です")
        resolved["route_point_distances_m"] = resolve_route_point_distances(value["route_point_distances_m"])
    if "lookahead_times_s" in value:
        resolved["lookahead_times_s"] = resolve_lookahead_times(value["lookahead_times_s"], resolved["lookahead_time_s"])
    if "lateral_lookahead_s" in value:
        resolved["lateral_lookahead_s"] = _lookahead_real(
            value["lateral_lookahead_s"], key="lateral_lookahead_s", minimum=0.0, minimum_inclusive=False,
        )
    if "observation_normalization_m" in value:
        resolved["observation_normalization_m"] = _lookahead_real(
            value["observation_normalization_m"], key="observation_normalization_m", minimum=0.0, minimum_inclusive=False,
        )
    if (resolved["prediction_reward_enabled"] and resolved["prediction_reward_weight"] > 0
            and resolved["lookahead_time_s"] is None):
        raise ValueError("lookahead.lookahead_time_s: 実効Onの予測報酬には時間指定が必要です")
    return resolved


def set_lookahead_model_metadata(
    model: object,
    lookahead_config: Mapping[str, object] | None,
) -> None:
    """Attach resolved settings to attributes serialized inside a PPO ZIP."""

    resolved = resolve_lookahead_config(lookahead_config)
    route_points_enabled = resolved is not None and resolved.get("route_points_enabled", False)
    if route_points_enabled:
        setattr(model, ROUTE_POINTS_SPEC_ATTRIBUTE,
                route_points_spec(resolved.get("route_point_distances_m", ROUTE_POINT_DISTANCES_M)))
    elif hasattr(model, ROUTE_POINTS_SPEC_ATTRIBUTE):
        delattr(model, ROUTE_POINTS_SPEC_ATTRIBUTE)
    schema = ROUTE_POINTS_MODEL_SCHEMA_VERSION if route_points_enabled else LOOKAHEAD_MODEL_SCHEMA_VERSION
    if resolved is not None and _TIME_HORIZON_KEYS.intersection(resolved):
        schema = TIME_HORIZONS_MODEL_SCHEMA_VERSION
    if resolved is not None and "route_point_distances_m" in resolved:
        schema = ROUTE_POINT_DISTANCES_MODEL_SCHEMA_VERSION
    setattr(model, LOOKAHEAD_MODEL_SCHEMA_ATTRIBUTE, schema)
    setattr(
        model,
        LOOKAHEAD_MODEL_CONFIG_ATTRIBUTE,
        resolved,
    )


def validate_lookahead_model_metadata(
    model: object,
    expected: Mapping[str, object] | None,
) -> None:
    """Compare effective settings; v1/v2 mean distance/Off, v3 constant speed.

    Validation never mutates a loaded model.  Off/zero-weight lateral settings
    ignore their inactive limit/weight, but active reward settings must match.
    Unknown schemas are rejected even for baseline checkpoints.
    """

    actual = getattr(model, LOOKAHEAD_MODEL_CONFIG_ATTRIBUTE, _MISSING)
    schema = getattr(model, LOOKAHEAD_MODEL_SCHEMA_ATTRIBUTE, _MISSING)
    if schema is not _MISSING and (type(schema) is not int or schema not in (1, 2, 3, 4, 5, 6, 7)):
        raise CheckpointContractError(f"unsupported lookahead schema metadata: {schema!r}")
    if schema is not _MISSING and actual is _MISSING:
        raise CheckpointContractError("incomplete lookahead schema metadata: config is missing")
    saved_spec = getattr(model, ROUTE_POINTS_SPEC_ATTRIBUTE, _MISSING)
    has_route_points = isinstance(actual, Mapping) and actual.get("route_points_enabled") is True
    has_custom_distances = isinstance(actual, Mapping) and "route_point_distances_m" in actual
    if has_custom_distances != (schema == ROUTE_POINT_DISTANCES_MODEL_SCHEMA_VERSION):
        raise CheckpointContractError("checkpoint custom route point distances require schema v7")
    if schema in (ROUTE_POINTS_MODEL_SCHEMA_VERSION, ROUTE_POINT_DISTANCES_MODEL_SCHEMA_VERSION) and not has_route_points:
        raise CheckpointContractError(f"schema v{schema} requires enabled route points")
    if has_route_points:
        if schema not in (ROUTE_POINTS_MODEL_SCHEMA_VERSION, TIME_HORIZONS_MODEL_SCHEMA_VERSION,
                          ROUTE_POINT_DISTANCES_MODEL_SCHEMA_VERSION):
            raise CheckpointContractError("checkpoint route points require schema v5, v6 or v7")
        if saved_spec is _MISSING:
            raise CheckpointContractError("checkpoint route points specification does not match")
    elif saved_spec is not _MISSING or (isinstance(actual, Mapping) and "route_points_enabled" in actual):
        raise CheckpointContractError("checkpoint route points specification requires enabled route points")
    has_time_horizons = isinstance(actual, Mapping) and bool(_TIME_HORIZON_KEYS.intersection(actual))
    if schema != ROUTE_POINT_DISTANCES_MODEL_SCHEMA_VERSION and has_time_horizons != (
        schema == TIME_HORIZONS_MODEL_SCHEMA_VERSION
    ):
        raise CheckpointContractError("checkpoint extended lookahead settings require schema v6 or v7")
    try:
        expected_config = resolve_lookahead_config(expected)
    except ValueError as error:
        raise CheckpointContractError(f"invalid expected lookahead settings: {error}") from error
    if expected_config is None:
        # Legacy baseline ZIPs have no custom attributes; newly saved baseline
        # models carry ``None``.  An active checkpoint must not pass solely on
        # an accidentally compatible observation shape.
        if actual is _MISSING or actual is None:
            return
        raise CheckpointContractError(
            "checkpoint contains active lookahead settings but the selected "
            "TOML has no [lookahead] table"
        )
    if schema is _MISSING:
        raise CheckpointContractError(
            "lookahead config is active but the checkpoint has no supported "
            "lookahead schema metadata"
        )
    if not isinstance(actual, Mapping):
        raise CheckpointContractError(
            "checkpoint lookahead settings do not match active TOML (baseline/missing config)"
        )
    if schema == 1 and set(actual) != {"lookahead_m", "pp_weight"}:
        raise CheckpointContractError("schema v1 requires exactly lookahead_m and pp_weight")
    if schema == 2 and (
        not {"lookahead_m", "pp_weight"} <= set(actual)
        or set(actual) - {"lookahead_m", "pp_weight", "lateral_accel_reward_enabled",
                          "max_lateral_accel", "lateral_accel_weight"}
    ):
        raise CheckpointContractError("schema v2 requires legacy distance/lateral settings")
    if schema == 3 and "prediction_motion_model" in actual:
        raise CheckpointContractError("schema v3 cannot contain prediction_motion_model; it means constant_speed")
    try:
        actual_config = resolve_lookahead_config(actual)
    except ValueError as error:
        raise CheckpointContractError(f"invalid checkpoint lookahead settings: {error}") from error
    assert actual_config is not None
    if has_route_points and saved_spec != route_points_spec(
        actual_config.get("route_point_distances_m", ROUTE_POINT_DISTANCES_M)
    ):
        raise CheckpointContractError("checkpoint route points specification does not match")
    if _effective_settings(actual_config) != _effective_settings(expected_config):
        raise CheckpointContractError(
            "checkpoint lookahead settings do not match the selected TOML: "
            f"expected={dict(expected_config)!r}, found={dict(actual_config)!r}"
        )


def _effective_settings(config: LookaheadConfig) -> tuple[object, ...]:
    active = config["lateral_accel_reward_enabled"] and config["lateral_accel_weight"] > 0.0
    prediction = config["prediction_reward_enabled"] and config["prediction_reward_weight"] > 0.0
    time = config["lookahead_time_s"]
    lateral_time = config.get("lateral_lookahead_s", time)
    return (
        ("distance", config["lookahead_m"]) if time is None else ("time", tuple(config.get("lookahead_times_s", [time]))),
        config.get("observation_normalization_m", NORMALIZATION_DISTANCE_M),
        config["pp_weight"], active,
        lateral_time if active else None,
        config["max_lateral_accel"] if active else None,
        config["lateral_accel_weight"] if active else None,
        prediction,
        config["prediction_motion_model"] if prediction else None,
        config["prediction_reward_weight"] if prediction else None,
        config["prediction_error_scale_m"] if prediction else None,
        tuple(config.get("route_point_distances_m", ROUTE_POINT_DISTANCES_M))
        if config.get("route_points_enabled", False) else (),
    )


__all__ = [
    "CheckpointContractError",
    "LOOKAHEAD_DEFAULTS",
    "LOOKAHEAD_MODEL_CONFIG_ATTRIBUTE",
    "LOOKAHEAD_MODEL_SCHEMA_ATTRIBUTE",
    "LOOKAHEAD_MODEL_SCHEMA_VERSION",
    "LookaheadConfig",
    "resolve_lookahead_config",
    "set_lookahead_model_metadata",
    "validate_lookahead_model_metadata",
]
