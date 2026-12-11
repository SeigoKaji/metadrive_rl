"""Exercise policy A classifications against simulator scenes and terminal flags."""

from contextlib import closing
from hashlib import sha256
import json
import math

import numpy as np
from PIL import Image, ImageSequence
import pytest

from experiments.scs_transfer.environment import make_env
from experiments.scs_transfer.policy_a_evaluate import TERMINAL_FLAGS, _termination_reason, evaluate_policy_a


class _PoseProbe:
    """Apply a controlled pose before each neutral action to probe the evaluator."""

    def __init__(self, env, poses=()):
        self.env = env
        self.poses = iter(poses)

    def predict(self, observation, *, deterministic):
        assert deterministic and observation.shape == self.env.observation_space.shape
        probe = next(self.poses, None)
        if probe is not None:
            position, heading = probe(self.env)
            self.env.unwrapped.agent.set_position(position)
            self.env.unwrapped.agent.set_heading_theta(heading)
        space = self.env.action_space
        return (np.zeros(space.shape, dtype=space.dtype) if space.shape else space.n // 2), None


def _straight_pose(route_s, lane_number):
    def pose(env):
        first = env.geometry.path.lanes[0]
        lanes = env.unwrapped.current_map.road_network.graph[first.index[0]][first.index[1]]
        lane = lanes[lane_number]
        return lane.position(route_s, 0.0), lane.heading_theta_at(route_s)

    return pose


def _goal_pose(lane_number):
    def pose(env):
        final = env.geometry.path.lanes[-1]
        lanes = env.unwrapped.current_map.road_network.graph[final.index[0]][final.index[1]]
        lane = lanes[lane_number]
        return lane.position(lane.length - 1, 0.0), lane.heading_theta_at(lane.length - 1)

    return pose


@pytest.mark.parametrize("early_contact", [False, True])
def test_standard_environment_accepts_another_arrival_lane_only_for_a_clean_drive(tmp_path, monkeypatch, early_contact):
    from configs.experiment_config import load_experiment_config
    from experiments.scs_transfer import environment
    from experiments.scs_transfer.train_sac_lag import stage_environment

    content, options = stage_environment(2, "01")
    path = tmp_path / "profile.toml"
    path.write_bytes(content)
    selection = load_experiment_config(path, allow_continuous_actions=True)
    monkeypatch.setattr(environment, "base_selection", lambda: selection)
    poses = (_straight_pose(35.0, 0 if early_contact else 1), _straight_pose(42.0, 1), _goal_pose(1))
    with closing(make_env("S", (0,), 0, **options)) as env:
        result = evaluate_policy_a(_PoseProbe(env, poses), env, seed=0, max_steps=3)
    assert result["episode_length"] == 3
    assert result["goal_reached"] and result["arrival_lane"] == 1
    assert result["termination_reason"] == "success"
    assert result["step_trace"][1]["crash_vehicle"] is early_contact
    assert not result["terminal_flags"]["crash_vehicle"]
    assert result["ever_contact"] is early_contact
    assert result["passed_all_participants"] is not early_contact
    assert result["success"] is not early_contact
    assert result["acceptance_passed"] is not early_contact


@pytest.mark.parametrize(("seed", "direction"), [(1, "right"), (5, "left"), (10, "left")])
def test_c_routes_have_physical_exits_before_arrival(seed, direction):
    def entry(env):
        path = env.geometry.path
        s = env.geometry.turn_start_m + 1.0
        return path.position_at(s), path.heading_at(s)

    def exit_(env):
        path = env.geometry.path
        s = env.geometry.turn_end_m + 1.0
        return path.position_at(s), path.heading_at(s)

    def goal(env):
        path = env.geometry.path
        s = path.total_length - 1.0
        return path.position_at(s), path.heading_at(s)

    env = make_env("C", (seed,), 0, progress_reward_mode="target_route", speed_reward_mode="roach")
    try:
        result = evaluate_policy_a(_PoseProbe(env, (entry, exit_, goal)), env, seed=seed, max_steps=3)
    finally:
        env.close()

    assert result["turn_direction"] == direction
    assert result["turn_passed_in_target_lane"] is True
    assert result["turn_exit_step"] == 2
    assert result["goal_reached"] is True
    assert result["episode_length"] == 3
    assert result["minimum_clearance_m"] is None


def test_scene_01_records_clearance_and_actual_lane_at_wrong_lane_goal():
    poses = (_straight_pose(35.0, 1), _straight_pose(38.0, 1), _straight_pose(42.0, 1), _goal_pose(1))
    env = make_env("SSS", (0,), 0, participant_scene="01", arrival_reward_mode="metadrive")
    try:
        result = evaluate_policy_a(_PoseProbe(env, poses), env, seed=0, max_steps=4)
        expected_clearance = env.geometry.path.lanes[0].width_at(0) - (
            env.unwrapped.agent.WIDTH + env.unwrapped.engine.lead_vehicle_manager.vehicles[0].WIDTH
        ) / 2
    finally:
        env.close()

    assert result["passed_all_participants"] is True
    assert result["participants"][0]["pass_step"] == 3
    assert result["minimum_clearance_m"] == pytest.approx(expected_clearance, abs=1e-5)
    assert result["outcome"] == "passed_and_reached_goal"
    assert result["termination_reason"] == "wrong_lane_arrival"
    assert result["arrival_lane"] == 1
    assert result["goal_reached"] and not result["success"] and result["wrong_lane_arrival"]
    assert result["step_trace"][-1]["reward"] == 10.0
    assert result["initial_speed_kmh"] == 0.0
    assert result["turn_passed_in_target_lane"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("lane_number", [0, 1])
def test_scene_02_records_circle_clearance_and_lane_at_passage(lane_number):
    poses = tuple(_straight_pose(s, lane_number) for s in (31.0, 35.0, 39.0))
    env = make_env("SSS", (0,), 0, participant_scene="02", arrival_reward_mode="metadrive")
    try:
        result = evaluate_policy_a(_PoseProbe(env, (*poses, _goal_pose(lane_number))), env, seed=0, max_steps=4)
        ego = env.unwrapped.agent
        half_length, half_width = ego.LENGTH / 2, ego.WIDTH / 2
    finally:
        env.close()

    pedestrian, = result["participants"]
    assert pedestrian["pedestrian_id"] == "static_pedestrian_0"
    assert pedestrian["radius_m"] == pytest.approx(0.35)
    assert pedestrian["front_s_m"] - pedestrian["rear_s_m"] == pytest.approx(0.70)
    assert pedestrian["pass_step"] == 3
    assert pedestrian["pass_lane_index"][-1] == lane_number
    assert result["passed_all_participants"] is True
    assert result["passed_in_start_lane"] is (lane_number == 0)
    assert result["outcome"] == "passed_and_reached_goal"
    assert result["arrival_lane"] == lane_number
    assert result["wrong_lane_arrival"] is (lane_number == 1)
    assert result["crash_human"] is False
    center_x, center_y = pedestrian["position_xy_m"]
    diagonal = result["step_trace"][1]
    alongside = result["step_trace"][2]
    lateral_gap = abs(center_y - alongside["y_m"]) - half_width
    expected_diagonal = math.hypot(center_x - diagonal["x_m"] - half_length, lateral_gap) - pedestrian["radius_m"]
    assert diagonal["participant_clearances_m"] == pytest.approx([expected_diagonal], abs=1e-5)
    assert result["minimum_clearance_m"] == pytest.approx(lateral_gap - pedestrian["radius_m"], abs=1e-5)
    json.dumps(result, allow_nan=False)


def test_scene_07_records_full_return_between_the_two_overtakes():
    poses = tuple(_straight_pose(s, lane) for s, lane in ((35, 1), (42, 1), (48, 0), (85, 0), (92, 0)))
    env = make_env("SSS", (0,), 0, participant_scene="07")
    try:
        result = evaluate_policy_a(_PoseProbe(env, (*poses, _goal_pose(0))), env, seed=0, max_steps=6)
    finally:
        env.close()

    assert result["outcome"] == "passed_and_reached_goal"
    assert [vehicle["pass_step"] for vehicle in result["participants"]] == [2, 5]
    returned = result["return_to_start_lane"]
    assert returned["step"] == 3
    assert returned["route_distance_from_spawn_m"] == pytest.approx(43.0, abs=0.01)
    assert returned["before_second_participant"] is True
    assert result["arrival_lane"] == 0


@pytest.mark.parametrize("horizon", [20, 21])
@pytest.mark.parametrize("scene", ["01", "02"])
def test_stop_classification_requires_runtime_time_limit(horizon, scene):
    env = make_env("SSS", (0,), 0, participant_scene=scene)
    env.unwrapped.config["horizon"] = horizon
    try:
        stopped = evaluate_policy_a(_PoseProbe(env), env, seed=0, max_steps=20)
    finally:
        env.close()

    assert stopped["stop_duration_s"] == pytest.approx(2.0)
    assert stopped["stopped_before_participant_timeout"] is (horizon == 20)
    assert stopped["outcome"] == ("stopped_before_participant_timeout" if horizon == 20 else "evaluation_step_limit")


def test_vehicle_contact_uses_physical_zero_clearance():
    env = make_env("SSS", (0,), 0, participant_scene="01")
    try:
        result = evaluate_policy_a(_PoseProbe(env, (_straight_pose(35.0, 0),)), env, seed=0, max_steps=1)
        assert "step_physics_world" not in vars(env.unwrapped.engine)
    finally:
        env.close()

    assert result["outcome"] == "crash_vehicle"
    assert result["minimum_clearance_m"] == 0.0
    assert result["passed_all_participants"] is False


def test_scene_02_pedestrian_contact_uses_physical_zero_clearance():
    def approach_contact(env):
        host = env.unwrapped
        pedestrian, = host.engine.static_pedestrian_manager.pedestrians
        lane = env.geometry.path.lanes[0]
        s, lateral = lane.local_coordinates(pedestrian.position)
        contact_lateral = math.copysign(abs(lateral) - host.agent.WIDTH / 2 - pedestrian.RADIUS / 2, lateral)
        host.agent.set_velocity([4.0, 0.0])
        return lane.position(s - 3.0, contact_lateral), lane.heading_theta_at(s)

    env = make_env("SSS", (0,), 0, participant_scene="02")
    try:
        result = evaluate_policy_a(_PoseProbe(env, (approach_contact,)), env, seed=0, max_steps=5)
    finally:
        env.close()

    assert result["termination_reason"] == result["outcome"] == "crash_human"
    assert result["crash_human"] is True
    assert result["crash_vehicle"] is False
    assert result["minimum_clearance_m"] == 0.0
    assert result["passed_all_participants"] is False
    assert result["passed_in_start_lane"] is False


@pytest.mark.parametrize("scene", ["01", "02"])
def test_static_clearance_captures_interior_tick_and_removes_observer(monkeypatch, scene):
    env = make_env("SSS", (0,), 0, participant_scene=scene)
    env.unwrapped.config["horizon"] = 1
    try:
        env.reset(seed=0)
        host = env.unwrapped
        engine = host.engine
        step = engine.step_physics_world
        tick = 0

        def place_at_tick():
            nonlocal tick
            step()
            tick += 1
            near_lane = 0 if scene == "02" else 1
            probe = _straight_pose(35.0, near_lane) if tick == 2 else _straight_pose(5.0, 0)
            position, heading = probe(env)
            host.agent.set_position(position)
            host.agent.set_heading_theta(heading)

        monkeypatch.setattr(engine, "step_physics_world", place_at_tick)
        result = evaluate_policy_a(_PoseProbe(env), env, seed=0)
        assert engine.step_physics_world is place_at_tick
        lane = env.geometry.path.lanes[0]
        if scene == "02":
            pedestrian, = engine.static_pedestrian_manager.pedestrians
            _, lateral = lane.local_coordinates(pedestrian.position)
            expected_clearance = abs(lateral) - host.agent.WIDTH / 2 - pedestrian.RADIUS
        else:
            expected_clearance = lane.width_at(0) - (
                host.agent.WIDTH + engine.lead_vehicle_manager.vehicles[0].WIDTH
            ) / 2
    finally:
        env.close()

    assert result["termination_reason"] == "max_step_truncation"
    assert result["clearance_physics_ticks"] == tick == 5
    assert result["physics_dt_s"] == pytest.approx(0.02)
    assert result["minimum_clearance_m"] == pytest.approx(expected_clearance, abs=1e-5)
    assert result["minimum_physics_sampled_clearance_m"] == result["minimum_clearance_m"]
    assert result["minimum_sampled_clearance_m"] > 20.0


def test_scene_02_lane_keeping_checks_between_control_samples(monkeypatch):
    env = make_env("SSS", (0,), 0, participant_scene="02")
    try:
        env.reset(seed=0)
        host = env.unwrapped
        step = host.engine.step_physics_world
        tick = 0

        def place_at_tick():
            nonlocal tick
            step()
            tick += 1
            probe = _straight_pose(39.0, int(tick == 2))
            position, heading = probe(env)
            host.agent.set_position(position)
            host.agent.set_heading_theta(heading)

        monkeypatch.setattr(host.engine, "step_physics_world", place_at_tick)
        result = evaluate_policy_a(_PoseProbe(env), env, seed=0, max_steps=1)
    finally:
        env.close()

    assert result["passed_all_participants"] is True
    assert all(row["ego_fully_in_start_lane"] for row in result["step_trace"])
    assert result["step_trace"][1]["ego_fully_in_start_lane_through_step"] is False
    assert result["passed_in_start_lane"] is False


@pytest.mark.parametrize(("map_name", "scene"), [("SSS", "02"), ("S", "02"), ("S", "07")])
def test_gif_records_the_same_episode_with_participants_at_their_simulated_positions(tmp_path, map_name, scene):
    path = tmp_path / "video" / "episode.gif"

    def drive(gif_path=None):
        with closing(make_env(map_name, (0,), 0, participant_scene=scene)) as env:
            env.unwrapped.config["horizon"] = 2
            outcome = evaluate_policy_a(_PoseProbe(env), env, seed=0, gif_path=gif_path)
            renderer = env.unwrapped.top_down_renderer
            if renderer is None:
                return outcome, []
            engine = env.unwrapped.engine
            actors = (engine.static_pedestrian_manager.pedestrians if scene == "02" else engine.lead_vehicle_manager.vehicles)
            canvas = renderer._frame_canvas
            center_x, center_y = canvas.pos2pix(*renderer.position)
            actor_pixels = [canvas.pos2pix(*actor.position) for actor in actors]
            # Add the title strip's height to the native map viewport.
            return outcome, [(x - int(center_x - 260), y - int(center_y - 285) + 38) for x, y in actor_pixels]

    baseline, _ = drive()
    recorded, actors = drive(path)
    assert recorded.pop("gif") == path.name
    metadata = recorded.pop("gif_metadata")
    assert recorded == baseline and recorded["termination_reason"] == "max_step_truncation"
    assert metadata == {
        "gif_frame_count": 3, "source_frame_count": 3, "duration_ms": 100, "total_duration_seconds": 0.3,
        "correspondence": "verified", "width_px": 840, "height_px": 608,
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }
    with Image.open(path) as gif:
        assert [frame.info["duration"] for frame in ImageSequence.Iterator(gif)] == [100, 100, 100]
        gif.seek(0)
        first = np.asarray(gif.convert("RGB"))
        gif.seek(2)
        last = np.asarray(gif.convert("RGB"))
    assert tuple(first[90, 10]) == (255, 255, 255)
    assert not np.array_equal(first, last)
    assert len(actors) == (1 if scene == "02" else 2)
    for frame in (first, last):
        for x, y in actors:
            marker = frame[y - 6:y + 7, x - 6:x + 7].astype(int)
            assert (np.abs(marker - (152, 64, 25)).sum(axis=2) < 25).any()
    assert list(path.parent.iterdir()) == [path]


def test_failed_gif_encoding_preserves_previous_finished_file(tmp_path, monkeypatch):
    from experiments.scs_transfer.evaluate import EpisodeFrames

    path = tmp_path / "finished.gif"
    path.write_bytes(b"previous completed GIF")

    def fail(self, staged, dt):
        staged.write_bytes(b"partial encoding")
        raise RuntimeError("mock GIF encoding failure")

    monkeypatch.setattr(EpisodeFrames, "save", fail)
    with closing(make_env("SSS", (0,), 0, participant_scene="01")) as env:
        with pytest.raises(RuntimeError, match="mock GIF encoding failure"):
            evaluate_policy_a(_PoseProbe(env), env, seed=0, max_steps=1, gif_path=path)
    assert path.read_bytes() == b"previous completed GIF"
    assert list(tmp_path.iterdir()) == [path]


def test_physical_arrival_is_retained_when_road_failure_clears_goal_flags(monkeypatch):
    poses = (_straight_pose(35.0, 1), _straight_pose(42.0, 1), _goal_pose(1))
    env = make_env("SSS", (0,), 0, participant_scene="01")
    try:
        host = env.unwrapped
        is_out_of_road = host._is_out_of_road
        monkeypatch.setattr(host, "_is_out_of_road",
                            lambda ego: is_out_of_road(ego) or host._is_arrive_destination(ego))
        result = evaluate_policy_a(_PoseProbe(env, poses), env, seed=0, max_steps=3)
    finally:
        env.close()

    assert result["passed_all_participants"] is True
    assert result["goal_reached"] and result["arrival_lane"] == 1
    assert not result["terminal_flags"]["arrive_dest"] and not result["wrong_lane_arrival"]
    assert result["termination_reason"] == result["outcome"] == "out_of_road"
    assert not result["success"]


@pytest.mark.parametrize(("flags", "reason"), [
    ({"crash_human": True, "crash": True, "truncated": True, "max_step": True}, "crash_human"),
    ({"out_of_road": True, "truncated": True, "max_step": True}, "out_of_road"),
    ({"terminated": True, "truncated": True, "max_step": True}, "other_termination"),
    ({"truncated": True}, "other_truncation"),
])
def test_terminal_flags_keep_unrelated_truncation_out_of_timeout(flags, reason):
    terminal = {**dict.fromkeys((*TERMINAL_FLAGS, "terminated", "truncated"), False), **flags}
    assert _termination_reason(terminal, truncate_as_terminate=False) == reason
