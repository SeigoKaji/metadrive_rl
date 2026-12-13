"""Placement, live physical contact and SB3 checkpoint regression checks."""

from contextlib import closing
from hashlib import sha256
from io import StringIO
import json
import os
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.scs_transfer import run_static_td3, sr_crpo_env
from experiments.scs_transfer.static_td3 import (
    ExplorationNoise, FIXED, TrainingEnv, isolated_rng, validate_positions,
)


class _Generator:
    def __init__(self, positions, *, generated=True):
        self.positions = positions
        self.generated = generated
        self.observed = []

    def generate(self, *, episode, step):
        return {"positions": self.positions, "generated": self.generated}

    def description(self):
        return {"generator": "test"}

    def observe(self, **kwargs):
        self.observed.append(kwargs)

    def close(self):
        pass


@pytest.mark.parametrize("scene,positions", [
    ("01", []), ("07", [[24, 0], [30, -3.5]]), ("07", [[80, 0], [30, -3.5]]),
    ("01", [[float("nan"), 0]]), ("01", [[30, 0.71]]), ("02", [[30, 1.5]]), ("01", [[96, 0]]),
])
def test_invalid_proposals_are_rejected(scene, positions):
    with pytest.raises(ValueError):
        validate_positions(scene, {"generated": True, "positions": positions})
    with pytest.raises(ValueError, match="source"):
        validate_positions("01", {"generated": False, "positions": [[21, 0]]})


@pytest.mark.parametrize("scene", FIXED)
def test_fixed_proposal_matches_evaluation_reset_and_partial_trace(scene):
    with closing(sr_crpo_env.make_env(scene)) as fixed:
        reference, _ = fixed.reset()
    placements, episodes = StringIO(), StringIO()
    generator = _Generator(FIXED[scene], generated=False)
    with closing(TrainingEnv(scene, generator=generator, steps=1, noise=None,
                             placements=placements, episodes=episodes)) as env:
        obs, _ = env.reset(seed=123)
        np.testing.assert_array_equal(obs, reference)
        env.step([0, 0])
    entry = json.loads(placements.getvalue())
    assert not entry["changed"]
    assert entry["goal_start_from_spawn_m"] == pytest.approx(111.326, abs=0.001)
    assert json.loads(episodes.getvalue())["episode_length"] == 1
    (episode,) = generator.observed
    assert not episode["terminated"] and not episode["truncated"]
    start, end = episode["trace"]
    assert start["ego"]["x"] == start["ego"]["y"] == start["action_log_prob"] == 0
    assert end["step"] == 1 and end["cost"] == 0
    assert len(end["participants"]) == len(FIXED[scene])


def test_generated_pedestrian_contact_is_terminal_and_delivered_to_generator():
    generator = _Generator([[29.25, 1.0]])
    with closing(TrainingEnv("02", generator=generator, steps=80, noise=None,
                             placements=StringIO(), episodes=StringIO())) as env:
        env.reset()
        for _ in range(80):
            _, _, terminated, truncated, info = env.step([0, 1])
            if terminated or truncated:
                break
    assert terminated and info["crash_human"] and not truncated
    (episode,) = generator.observed
    assert episode["terminated"] and episode["step"] == len(episode["trace"]) - 1
    assert episode["trace"][-1]["cost"] == 1
    for row in episode["trace"]:
        (actor,) = row["participants"]
        assert (actor["x"], actor["y"]) == pytest.approx((29.25, 1))
        if not row["crash_human"]:
            assert actor["vx"] == actor["vy"] == 0


def test_exploration_noise_and_generator_rng_isolation():
    def draw():
        return random.random(), np.random.random(), torch.rand(1).item()

    with isolated_rng():
        reference = draw()
    with isolated_rng():
        random.seed(90)
        np.random.seed(15)
        torch.random.default_generator.manual_seed(42)
        draw()
    with isolated_rng():
        assert draw() == reference
        noise = ExplorationNoise(0.1, learning_starts=1)
        np.testing.assert_array_equal(noise(), np.zeros(2))
        assert noise.log_prob == 0
        noise.reset()
        value = noise()
        assert noise.log_prob < 0
        assert noise.log_prob == pytest.approx(-0.5 * np.square(value / 0.1).sum())


def _drive(policy, scene, *, gif_path=None):
    # This stub runs only in the evaluator. The saved SB3 checkpoint still has to load on CPU.
    assert scene == "07" and policy.device.type == "cpu"
    np.random.seed(123)
    action = policy.predict(np.zeros(259, dtype=np.float32), deterministic=True)[0]
    ok = policy.num_timesteps == 4
    result = {
        "participant_scene": scene, "initial_speed_kmh": 0.0, "map_seed": 0, "deterministic": True,
        "episode_length": 1, "step_trace": [{"step": 0}, {"step": 1, "action": action.tolist()}],
        "participants": [{"pass_step": 1 if ok else None, "distance_from_spawn_m": x, "lane_index": [0, 0, i],
                          "rear_s_m": x + 3, "front_s_m": x + 7} for i, (x, _) in enumerate(FIXED[scene])],
        "passed_all_participants": ok, "acceptance_passed": ok, "goal_reached": ok,
        "total_cost": int(not ok), "total_reward": 1.0, "termination_reason": "success" if ok else "out_of_road",
        "ever_contact": False, "out_of_road": not ok, "evaluator_pid": os.getpid(),
    }
    if gif_path:
        gif_path.write_bytes(f"test {policy.num_timesteps}".encode())
        result["gif_metadata"] = {"sha256": sha256(gif_path.read_bytes()).hexdigest()}
    return result


def _read(path):
    return json.loads(path.read_bytes())


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr(sr_crpo_env, "evaluate", _drive)
    monkeypatch.setattr(run_static_td3, "os", SimpleNamespace(environ={}))
    generator = _Generator([[24, -0.3], [90, -3.25]])
    monkeypatch.setattr(run_static_td3, "_build_generator", lambda root, args: generator)
    threads = torch.get_num_threads()
    try:
        with isolated_rng():
            def run(name, every):
                root = tmp_path / name
                run_static_td3.main([
                    "--output-root", str(root), "--assets", str(tmp_path), "--method", "curricuvlm",
                    "--scene", "07", "--seed", "3", "--steps", "10", "--eval-every", str(every),
                    "--buffer-size", "6", "--batch-size", "4", "--learning-starts", "2",
                    "--train-freq", "2", "--gradient-steps", "2",
                ])
                return root / "curricuvlm" / "seed3" / "07"
            yield run, generator
    finally:
        torch.set_num_threads(threads)


def test_intermediate_evaluations_do_not_reset_the_simulator_or_change_td3_updates(runner):
    run, generator = runner
    root = run("frequent", 4)
    baseline = run("final_only", 10)
    summary = _read(root / "training_summary.json")
    assert summary["status"] == "success" and not summary["final_passed"]
    assert summary["accepted_intermediate_steps"] == [4] and summary["changed_generated_episodes"] == 1
    initial = _read(root / "initialization.json")
    assert initial["source_model_sha256"] is None and initial["replay_size"] == 0
    assert initial["critic_optimizer_state_entries"] == initial["actor_optimizer_state_entries"] == 0
    learner = summary["learner"]
    assert learner == _read(baseline / "training_summary.json")["learner"]
    assert learner["actor_sha256"] != initial["actor_sha256"]
    assert learner["critic_updates"] == 8 and learner["actor_updates"] == 4 and learner["replay_size"] == 6
    assert [r["step"] for r in generator.observed] == [10, 10]
    for episode in generator.observed:
        assert [t["action_log_prob"] for t in episode["trace"][:3]] == [0.0] * 3
        assert all(t["action_log_prob"] < 0 for t in episode["trace"][3:])
    for step in (4, 8, 10):
        checkpoint = root / "checkpoints" / f"{step:08d}"
        evaluation = _read(checkpoint / "evaluation.json")
        assert evaluation["evaluator_pid"] != os.getpid()
        assert evaluation["model_sha256"] == sha256((checkpoint / "model.zip").read_bytes()).hexdigest()
        assert (checkpoint / "episode.gif").exists() == (step != 8)
    assert summary["model_sha256"] == sha256((root / "final.zip").read_bytes()).hexdigest()
    assert summary["last_evaluation"]["gif_sha256"] == sha256((root / "episode.gif").read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        run("frequent", 4)


def test_disabled_generation_is_never_a_success(runner, tmp_path):
    run, generator = runner
    generator.positions = FIXED["07"]
    generator.generated = False
    with pytest.raises(RuntimeError, match="No generated episode"):
        run("inactive", 10)
    root = tmp_path / "inactive" / "curricuvlm" / "seed3" / "07"
    assert _read(root / "training_summary.json")["status"] == "failed"
    assert not (root / "final.zip").exists()


def test_invalid_rollout_multiple_creates_no_output(tmp_path):
    with pytest.raises(SystemExit):
        run_static_td3.main(["--method", "scene_streamer", "--scene", "02", "--assets", str(tmp_path),
                             "--output-root", str(tmp_path), "--steps", "100", "--train-freq", "3"])
    assert not list(tmp_path.iterdir())
