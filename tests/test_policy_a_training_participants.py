"""Confirm that PPO episode telemetry survives the training environment boundary."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.scs_transfer.train import Condition, TrainingRun, TransitionLedger, _training_env
from experiments.scs_transfer.safety_cost import CONTACT_FLAGS


@pytest.mark.parametrize(("scene", "poses", "passed", "valid_clearance"), [
    ("01", ((33.0, 1), (42.0, 1)), [2], 1.0),
    ("02", ((30.0, 0), (41.0, 0)), [2], 0.0),
    ("07", ((33.0, 1), (42.0, 1), (83.0, 0), (92.0, 0)), [2, 4], 1.0),
])
def test_static_training_records_each_pass_and_clearance(scene, poses, passed, valid_clearance, tmp_path):
    condition = Condition(scene, "SSS", (0,), 0, 5)
    env = _training_env(condition, 0, 0, {}, participant_scene=scene, heading_reward_enabled=True)
    ledger = TransitionLedger(condition, 1, 0.1, [], heading_reward_enabled=True)
    try:
        env.reset()
        experiment = env.env.env
        raw = env.unwrapped
        lane = experiment.geometry.path.lanes[0]
        lanes = raw.current_map.road_network.graph[lane.index[0]][lane.index[1]]
        final = experiment.geometry.path.lanes[-1]
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        for step, (s, lane_index) in enumerate((*poses, (None, 0)), start=1):
            selected = final if s is None else lanes[lane_index]
            s = final.length - 1 if s is None else s
            raw.agent.set_position(selected.position(s, 0.0))
            raw.agent.set_heading_theta(selected.heading_theta_at(s))
            _, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            assert done is (step == len(poses) + 1)
            assert ("training_participant_metrics" in info) is done
            ledger.num_timesteps = step
            ledger.locals = {"infos": [info], "dones": [done], "rewards": [reward]}
            assert ledger._on_step()
        episode, = ledger.finished
        assert episode["clearance_physics_ticks"] == raw.config["decision_repeat"] * episode["episode_length"]
        assert "step_physics_world" not in vars(raw.engine)
        assert episode["goal_reached"] and episode["approached_participant_10m"]
        assert episode["passed_all_participants"] and not episode["crash_vehicle"] and not episode["crash_human"]
        assert episode["minimum_clearance_m"] > valid_clearance
        assert episode["maximum_route_progress_m"] > 90.0
        expected_approach = [1, 3] if scene == "07" else [1]
        assert [row["approach_step"] for row in episode["participants"]] == expected_approach
        assert [row["pass_step"] for row in episode["participants"]] == passed

        episode["rollout_update"] = 1
        run = SimpleNamespace(trial="D", heading_reward_enabled=True, start_lane_center_coef=0.0,
                              run_dir=tmp_path, history=[{"episodes": [episode], "update": {}, "seed_usage": []}])
        TrainingRun._refresh_csv(run)
        with (tmp_path / "training_episodes.csv").open(newline="") as file:
            saved, = csv.DictReader(file)
        assert int(saved["rollout_update"]) == 1
        assert json.loads(saved["participants"]) == episode["participants"]
        env.reset()
        assert all(record["pass_step"] is None for record in env.env._records)
    finally:
        env.close()


def test_colliding_training_row_keeps_raw_flag_and_zero_clearance():
    env = _training_env(Condition("01", "SSS", (0,), 0, 5), 0, 0, {}, participant_scene="01")
    try:
        env.reset()
        lane = env.env.env.geometry.path.lanes[0]
        env.unwrapped.agent.set_position(lane.position(35.0, 0.0))
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        _, _, terminated, truncated, info = env.step(action)
        assert terminated or truncated
        result = info["training_participant_metrics"]
        assert result["crash_vehicle"] and not result["crash_human"]
        assert not result["passed_all_participants"] and result["minimum_clearance_m"] == 0.0
    finally:
        env.close()


def test_training_remembers_contact_before_a_clean_goal_step(tmp_path, monkeypatch):
    from configs.experiment_config import load_experiment_config
    from experiments.scs_transfer import environment
    from experiments.scs_transfer.train_sac_lag import stage_environment

    content, options = stage_environment(2, "01")
    path = tmp_path / "profile.toml"
    path.write_bytes(content)
    selection = load_experiment_config(path, allow_continuous_actions=True)
    monkeypatch.setattr(environment, "base_selection", lambda: selection)
    condition = Condition("01", "S", (0,), 0, 3)
    env = _training_env(condition, 0, 0, {}, **options)
    ledger = TransitionLedger(condition, 1, 0.1, [], nonterminal_contacts=CONTACT_FLAGS)
    try:
        env.reset()
        path = env.env.env.geometry.path
        ego = env.unwrapped.agent
        graph = env.unwrapped.current_map.road_network.graph
        first, final = path.lanes[0], path.lanes[-1]
        adjacent = graph[first.index[0]][first.index[1]][1]
        goal = graph[final.index[0]][final.index[1]][1]
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        for step, (lane, s) in enumerate(((first, 35.0), (adjacent, 42.0), (goal, goal.length - 1.0)), 1):
            ego.set_position(lane.position(s, 0.0))
            ego.set_heading_theta(lane.heading_theta_at(s))
            _, reward, terminated, truncated, info = env.step(action)
            assert info["crash_vehicle"] is (step == 1)
            assert terminated is (step == 3) and not truncated
            ledger.num_timesteps = step
            ledger.locals = {"infos": [info], "dones": [terminated], "rewards": [reward]}
            assert ledger._on_step()
        episode, = ledger.finished
        assert episode["crash_vehicle"] and episode["ever_contact"] and episode["minimum_clearance_m"] == 0.0
        assert episode["termination_reason"] == "success" and episode["goal_reached"]
        assert not episode["passed_all_participants"] and not episode["success"] and not episode["acceptance_passed"]
    finally:
        env.close()
