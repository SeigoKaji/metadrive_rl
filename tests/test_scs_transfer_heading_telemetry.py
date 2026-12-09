"""Exercise optional reward telemetry through the saved-case and training-ledger interfaces."""

from contextlib import closing
import csv
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.scs_transfer import environment
from experiments.scs_transfer.evaluate import Case, _rollout
from experiments.scs_transfer.telemetry import aggregate_episodes, reward_windows
from experiments.scs_transfer.train import (
    EPISODE_FIELDS,
    ROUND8_CONDITIONS,
    TrainingRun,
    TransitionLedger,
    _read_speed_compatible_config,
)
from project_paths import PROJECT_ROOT


class SteeringPolicy:
    def predict(self, observation, *, deterministic):
        return np.array([1.0, 1.0], dtype=np.float32), None


@pytest.mark.parametrize("enabled, center_coef", [(False, 0.0), (True, 0.0), (False, 0.5), (True, 0.5)])
def test_case_evaluation_records_saved_reward_settings(enabled, center_coef, tmp_path, monkeypatch):
    profile = PROJECT_ROOT / "docs/cpu_metadrive_artifacts/ppo_round10_cpu_metadrive/standard_1s/A/input_profile.toml"
    monkeypatch.setattr(environment, "BASE_PROFILE", profile)
    environment.base_selection.cache_clear()
    try:
        modes = {
            "speed_reward_mode": "roach", "start_lane_observation": True,
            "progress_reward_mode": "target_route", "arrival_reward_mode": "metadrive",
            "start_lane_center_coef": center_coef,
        }
        heading = {"heading_reward_enabled": enabled, "heading_weight": 0.05}
        config_path = tmp_path / "effective_config.json"
        description = environment.env_description("X", (0,), 0, **modes, **heading)
        config_path.write_text(json.dumps({"environment": description}), encoding="utf-8")
        case = Case("X-R", "X", 0, 0, "diagnostics", tmp_path / "final.zip", 0, 0,
                    condition=ROUND8_CONDITIONS["X-R"])

        assert _read_speed_compatible_config(config_path, **modes, **heading)["environment"] == description
        with pytest.raises(ValueError, match="Heading reward differs"):
            _read_speed_compatible_config(config_path, **modes, heading_reward_enabled=not enabled, heading_weight=0.05)
        with pytest.raises(ValueError, match="Start-lane center reward differs"):
            _read_speed_compatible_config(config_path, **{**modes, "start_lane_center_coef": 1.0}, **heading)
        with closing(case.make_env()) as env:
            rows, episode, timing, observation, _ = _rollout(SteeringPolicy(), env, case, None)

        assert len(observation) == 280
        windows = reward_windows(rows, episode, timing.action_duration_seconds)
        aggregate = aggregate_episodes([episode])
        if enabled:
            assert case.metadata(tmp_path)["heading_reward"] == {"enabled": True, "weight": 0.05}
            assert rows[0]["reward_heading"] is None
            assert rows[0]["heading_reward_details"]["weighted_reward"] == 0.0
            assert rows[0]["heading_reward_details"]["skip_reason"] == "reset"
            assert rows[-1]["reward_heading"] == 0.0
            assert episode["reward_heading"] < 0.0
            assert episode["reward_heading"] == pytest.approx(math.fsum(row["reward_heading"] for row in rows[1:]))
            assert aggregate["mean_reward_heading"] == episode["reward_heading"]
            assert windows[0]["reward_heading_sum"] <= 0.0
        else:
            assert "heading_reward" not in case.metadata(tmp_path)
            assert all("reward_heading" not in row and "heading_reward_details" not in row for row in rows)
            assert "reward_heading" not in episode and "mean_reward_heading" not in aggregate
            assert all("reward_heading_sum" not in window for window in windows)
        if center_coef:
            assert case.metadata(tmp_path)["start_lane_center_coef"] == center_coef
            assert rows[0]["reward_start_lane_center"] is None
            assert episode["reward_start_lane_center"] < 0.0
            assert episode["reward_start_lane_center"] == pytest.approx(
                math.fsum(row["reward_start_lane_center"] for row in rows[1:])
            )
            assert aggregate["mean_reward_start_lane_center"] == episode["reward_start_lane_center"]
            assert windows[0]["reward_start_lane_center_sum"] < 0.0
        else:
            assert "start_lane_center_coef" not in case.metadata(tmp_path)
            assert all("reward_start_lane_center" not in row for row in rows)
            assert "reward_start_lane_center" not in episode and "mean_reward_start_lane_center" not in aggregate
        assert episode["total_reward"] == pytest.approx(math.fsum(
            value for key, value in episode.items() if key.startswith("reward_") and key != "reward_reconciliation_max_abs_error"
        ))
    finally:
        environment.base_selection.cache_clear()


@pytest.mark.parametrize("enabled, center_enabled", [(False, False), (True, False), (False, True), (True, True)])
def test_training_episode_csv_round_trips_checkpoint_ledger(enabled, center_enabled, tmp_path):
    condition = ROUND8_CONDITIONS["X-R"]
    ledger = TransitionLedger(condition, 1, 0.1, [], heading_reward_enabled=enabled,
                              start_lane_center_enabled=center_enabled)
    dense = {"progress": 0.2, "speed": 0.1, "lateral_accel": -0.03, "prediction": -0.02, "terminal": 0.0}
    terminal = dict.fromkeys(dense, 0.0) | {"terminal": 10.0}
    if enabled:
        dense["heading"] = -0.1
        terminal["heading"] = 0.0
    if center_enabled:
        dense["start_lane_center"] = -0.05
        terminal["start_lane_center"] = 0.0
    episode_reward = round(math.fsum((*dense.values(), *terminal.values())), 6)
    for step, terms in enumerate((dense, terminal), start=1):
        done = step == 2
        info = {
            "env_seed": 0, "arrive_dest": done, "episode": {"r": episode_reward},
            "scs_transfer": {"rewards": terms, "in_target_lane": True, "turn_footprint": True, "speed_kmh": 5.0},
        }
        ledger.num_timesteps = step
        ledger.locals = {"infos": [info], "dones": [done], "rewards": [np.float32(math.fsum(terms.values()))]}
        assert ledger._on_step()

    history = json.loads(json.dumps([{"episodes": ledger.finished, "update": {}, "seed_usage": []}]))
    run = SimpleNamespace(trial="A", heading_reward_enabled=enabled, start_lane_center_coef=0.5 if center_enabled else 0.0,
                          run_dir=tmp_path, history=history)
    TrainingRun._refresh_csv(run)
    with (tmp_path / "training_episodes.csv").open(newline="") as file:
        reader = csv.DictReader(file)
        row, = reader
        assert float(row["episode_reward"]) == episode_reward
        if enabled:
            assert float(row["reward_heading"]) == -0.1
        if center_enabled:
            assert float(row["reward_start_lane_center"]) == -0.05
        if enabled or center_enabled:
            assert math.fsum(float(value) for key, value in row.items() if key.startswith("reward_")) == pytest.approx(episode_reward)
        else:
            assert tuple(reader.fieldnames) == EPISODE_FIELDS
