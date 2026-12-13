"""Asset integrity, history conditioning and real reset checks for SceneStreamer."""

from contextlib import closing
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.scs_transfer import scene_streamer
from experiments.scs_transfer.scene_streamer import WEIGHTS, build_generator
from experiments.scs_transfer.static_td3 import FIXED, TrainingEnv, validate_positions


def test_reject_changed_checkpoint_before_import_or_deserialization(tmp_path):
    (tmp_path / "streamer").mkdir()
    (tmp_path / "streamer" / WEIGHTS).write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        build_generator(scene="07", seed=0, assets=tmp_path, output_dir=tmp_path, steps=100)


def test_reject_changed_official_source_before_import(tmp_path, monkeypatch):
    root = tmp_path / "streamer"
    source = root / "official" / "scenestreamer"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("raise AssertionError('unverified source imported')\n")
    checkpoint = b"fixture checkpoint"
    (root / WEIGHTS).write_bytes(checkpoint)
    monkeypatch.setattr(scene_streamer, "WEIGHTS_SHA256", sha256(checkpoint).hexdigest())
    with pytest.raises(ValueError, match="source or configuration SHA-256"):
        build_generator(scene="02", seed=0, assets=tmp_path, output_dir=tmp_path, steps=100)


@pytest.fixture(scope="module")
def assets():
    path = os.environ.get("SCENESTREAMER_ASSETS")
    if not path:
        pytest.skip("Set SCENESTREAMER_ASSETS to the parent of the isolated streamer directory")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield Path(path)
    finally:
        torch.set_num_threads(threads)


def test_pedestrian_mask_excludes_fixed_evaluation_y(assets, tmp_path):
    with closing(build_generator(scene="02", seed=0, assets=assets, output_dir=tmp_path, steps=100)) as generator:
        tokenizer = generator.generator.model.trafficgen_tokenizer
        # The fifth relative-state token is position_y. Enumerate every possible decoded value.
        ids = generator.offset_masks[4].nonzero().flatten()
        offsets = tokenizer.de_bucketize(ids, "position_y")
        centers = generator.road["encoder/map_position"][0, generator.map_masks[0], 1]
        options = torch.unique(centers[:, None] + offsets).tolist()
        assert offsets.tolist() == [-0.75, -0.5]
        assert centers.tolist() == [1.75] * 3
        assert options == [1.0, 1.25]
        fixed_y = FIXED["02"][0][1]
        assert fixed_y == 1.4 and fixed_y not in options
        description = generator.description()["pedestrian_y_m"]
        assert description["training_options"] == options
        assert description["fixed_evaluation"] == fixed_y
        assert description["fixed_evaluation_in_training_options"] is False


@pytest.mark.parametrize("scene", ["01", "02", "07"])
def test_official_generator_and_live_static_reset(assets, tmp_path, scene):
    placements = StringIO()
    with closing(build_generator(scene=scene, seed=0, assets=assets, output_dir=tmp_path, steps=150)) as generator:
        description = generator.description()
        json.dumps(description, allow_nan=False)
        assert description["parameters"] == 4_572_632
        with closing(TrainingEnv(scene, generator=generator, steps=150, noise=None,
                                 placements=placements, episodes=StringIO())) as env:
            env.reset()
            for index in range(149):
                # Vehicle collisions may not terminate SafeMetaDrive. Steer out after
                # capturing the prefix. Drive into the pedestrian to check its static pose on contact.
                steering = 1.0 if scene != "02" and index >= 10 else 0.0
                _, _, terminated, truncated, info = env.step([steering, 1.0])
                if terminated or truncated:
                    break
            assert terminated or truncated
            if scene == "02":
                assert info["crash_human"]
            env.reset()
            env.step([0, 0])
        first, second = map(json.loads, placements.getvalue().splitlines())
        assert first["history_episode"] is None and first["ego_motion_tokens"] == []
        assert second["history_episode"] == 0 and len(second["ego_motion_tokens"]) == 2
        assert len(second["history"]) == 11 and second["history"][-1][0] > 0
        for row in (first, second):
            assert row["generated"] and row["initial_speed_kmh"] == 0
            positions = validate_positions(scene, row)
            np.testing.assert_allclose(positions, row["actual_positions"], atol=1e-5, rtol=0)
            if scene == "02":
                assert positions[0][1] in (1.0, 1.25)
                assert row["actual_positions"][0][1] in (1.0, 1.25)
            for xy, sample, fixed in zip(positions, row["agent_state_samples"], FIXED[scene], strict=True):
                assert abs(fixed[0] - xy[0]) <= 15.00001
                assert abs(fixed[1] - xy[1]) <= 0.5
                assert sample["map_id"] in sample["candidate_ids"]
                assert sum(sample["probabilities"]) == pytest.approx(1.0)
                np.testing.assert_allclose(xy, np.add(sample["map_position"], sample["offset"]))


def test_history_changes_logits_without_consuming_td3_rng(assets, tmp_path):
    with closing(build_generator(scene="07", seed=0, assets=assets, output_dir=tmp_path, steps=100)) as generator:
        def conditioned(acceleration):
            history = [{"ego": {"x": acceleration * t**2 / 200, "y": 0, "vx": acceleration * t / 10,
                                "vy": 0, "heading": 0}} for t in range(11)]
            generator.observe(episode=0, step=10, trace=history, terminated=True, truncated=False)
            return generator.generate(episode=1, step=10)

        rng = torch.get_rng_state()
        moving, stationary = conditioned(2.0), conditioned(0.0)
        assert moving["sampling_seed"] == stationary["sampling_seed"]
        assert moving["ego_motion_tokens"] != stationary["ego_motion_tokens"]
        assert moving["agent_state_samples"][0]["probabilities"] != stationary["agent_state_samples"][0]["probabilities"]
        assert moving == conditioned(2.0)
        assert torch.equal(rng, torch.get_rng_state())
