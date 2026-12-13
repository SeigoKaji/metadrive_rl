"""Reject inconsistent LPPO checkpoint, trajectory and recording evidence."""

from hashlib import sha256

import pytest
from stable_baselines3.common import utils

from experiments.scs_transfer import lppo_env, run_lppo
from experiments.scs_transfer.lppo import LPPO


@pytest.fixture
def checkpoint(tmp_path):
    model = tmp_path / "model.pt"
    LPPO(seed=3, obs_dim=4).save(model)
    return {
        "scene_id": "02", "rl_seed": 3, "epoch": 0, "actual_training_transitions": 0,
        "final": False, "model_sha256": sha256(model.read_bytes()).hexdigest(),
    }


def test_changed_checkpoint_is_rejected_before_loading(tmp_path, checkpoint, monkeypatch):
    with (tmp_path / "model.pt").open("ab") as model:
        model.write(b"unexpected data")
    monkeypatch.setattr(LPPO, "load", lambda path: pytest.fail("Loaded a checkpoint with a stale digest"))
    with pytest.raises(RuntimeError, match="^Checkpoint digest mismatch$"):
        run_lppo._evaluate_checkpoint(tmp_path, checkpoint, tmp_path / ".gif.lock")
    assert not (tmp_path / "evaluation.json").exists()


@pytest.mark.parametrize("mismatch, message", [
    ("trajectory", "Recording changed the accepted trajectory"),
    ("gif", "GIF digest mismatch"),
])
def test_rejected_recording_does_not_publish_an_intermediate_pass(tmp_path, checkpoint, monkeypatch, mismatch, message):
    calls = []

    def evaluate(policy, scene, *, gif_path=None):
        calls.append(gif_path)
        assert scene == "02" and policy.seed == 3
        result = {
            "acceptance_passed": True,
            "step_trace": [{"step": 0, "x_m": 5.0}, {"step": 1, "x_m": 5.1}],
        }
        if gif_path is not None:
            gif_path.write_bytes(b"test recording")
            result["gif_metadata"] = {"sha256": sha256(gif_path.read_bytes()).hexdigest()}
            if mismatch == "trajectory":
                # Both drives pass and have the same length, but one pose changed.
                result["step_trace"][1]["x_m"] = 5.11
            else:
                gif_path.write_bytes(b"changed after recording")
        return result

    # The worker runs in-process here. Keep its seeding local to this test.
    monkeypatch.setattr(utils, "set_random_seed", lambda seed: None)
    monkeypatch.setattr(lppo_env, "evaluate", evaluate)
    with pytest.raises(RuntimeError, match=f"^{message}$"):
        run_lppo._evaluate_checkpoint(tmp_path, checkpoint, tmp_path / ".gif.lock")
    assert calls == [None, tmp_path / "episode.gif"]
    assert not (tmp_path / "evaluation.json").exists()
