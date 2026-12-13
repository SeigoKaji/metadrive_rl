"""Static CurricuVLM geometry, analysis timing and per-training-run isolation."""

import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import time

import numpy as np
import pytest

from experiments.scs_transfer import curricuvlm as curriculum
from experiments.scs_transfer.curricuvlm_server import query, serve, write_json
from experiments.scs_transfer.static_td3 import FIXED, validate_positions


def _trace(scene, *, contact=True):
    size = (0.7, 0.7) if scene == "02" else (4.6, 1.8)
    actors = [dict(x=x, y=y, heading=0, length=size[0], width=size[1]) for x, y in FIXED[scene]]
    return [dict(
        ego=dict(x=i, y=0, heading=0, length=4.6, width=1.8), participants=actors,
        crash=contact and i == 26, arrive_dest=not contact and i == 26, out_of_road=False,
        action_log_prob=-0.05 if i else 0.0,
    ) for i in range(27)]


def test_cumulative_log_weights_handle_underflow_and_mask_finished_rollouts():
    a = np.zeros((4, 6))
    a[:, 5] = [0, -1000, -1000, -1000]
    b = a[:3].copy()
    b[1, 5] -= np.log(3)
    weights = curriculum._weights([a, b])
    np.testing.assert_allclose(weights, [[0.5, 0.75, 0.75, 1], [0.5, 0.25, 0.25, 0]])


def test_selected_collision_changes_with_vlm_sector_and_ego_heading():
    track = np.array([[0, 0, 0, 4, 2, 0]], dtype=float)
    poses = np.array([[[3, 0]], [[0, 1.9]]])
    for angle, area, chosen in [(0, "front", 0), (0, "left", 1), (np.pi/2, "front", 1)]:
        track[0, 2] = angle
        scores, reason = curriculum._score(poses, np.full(2, .5), [track], np.array([[4, 2]]), area, False)
        assert reason == "aligned_overlap"
        assert scores.argmax() == chosen
        assert np.count_nonzero(scores) == 1


def test_pedestrian_uses_disk_not_rectangle_and_no_hit_preserves_direction():
    track = np.array([[0, 0, 0, 4, 2, 0]], dtype=float)
    poses = np.array([[[2.3, 1.3]], [[2.3, -1.3]]])
    for direction, chosen in (("front-left", 0), ("front-right", 1)):
        scores, reason = curriculum._score(poses, np.full(2, .5), [track], np.array([[.7, .7]]), direction, True)
        assert reason == "aligned_approach"
        assert scores.argmax() == chosen


@pytest.mark.parametrize("scene", ["01", "02", "07"])
def test_generator_only_adapts_after_real_completed_training_events(scene, tmp_path, monkeypatch):
    queue = tmp_path / "vlm_queue"
    queue.mkdir()
    write_json(queue / "ready.json", {"server_id": "test-server"})
    calls = []

    def analyse(path, server, events):
        assert path == queue and server == "test-server"
        assert all(base64.b64decode(e["png"]).startswith(b"\x89PNG") for e in events)
        calls.append(len(events))
        return {"critical_area": "front" if len(calls) == 1 else "left", "reports": ["contact"] * len(events)}

    monkeypatch.setattr(curriculum, "query", analyse)
    output = tmp_path / "generator"
    generator = curriculum.build_generator(scene=scene, seed=7, assets=tmp_path, output_dir=output, steps=1000)
    assert generator.description()["regular_positions"] == FIXED[scene]
    for episode in range(4):
        step = 30 * episode
        original = generator.generate(episode=episode, step=step)
        assert not original["generated"] and validate_positions(scene, original) == FIXED[scene]
        generator.observe(episode=episode, step=step+30, trace=_trace(scene, contact=episode != 0),
                          terminated=episode != 1, truncated=False)
    assert calls == [2]
    audit = json.loads((output / "analysis-0001" / "analysis.json").read_text())
    assert [e["episode"] for e in audit["events"]] == [2, 3]
    for event in audit["events"]:
        png = (output / "analysis-0001" / event["image"]).read_bytes()
        assert sha256(png).hexdigest() == event["sha256"]
    for episode in range(4, 16):
        position = generator.generate(episode=episode, step=500 + 30 * episode)
        validate_positions(scene, position)
        assert position["trigger_probability"] == 0.9
        if position["generated"]:
            assert position["positions"] != FIXED[scene]
            assert position["chosen_index"] == int(np.argmax(position["scores"]))
            assert position["positions"] == position["candidate_positions"][position["chosen_index"]]
            assert sum(position["prior"]) == pytest.approx(1.0)
            assert position["critical_area"] == ("front" if episode < 6 else "left")
            assert 1 not in position["source_rollouts"]
            history = []
            for source in position["source_rollouts"]:
                with np.load(output / "rollouts" / f"{source:06d}.npz") as data:
                    history.append(data["ego"])
                    sizes = data["participants"][:, 3:5]
            replay, reason = curriculum._score(
                np.array(position["candidate_positions"]), np.array(position["prior"]), history,
                sizes, position["critical_area"], scene == "02",
            )
            np.testing.assert_array_equal(replay, position["scores"])
            assert reason == position["selection"]
        generator.observe(episode=episode, step=530 + 30 * episode, trace=_trace(scene),
                          terminated=True, truncated=False)
    assert len(generator.rollouts) == 5
    generator.close()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["analyses"] == len(calls)
    assert summary["generated_by_area"]["front"] and summary["generated_by_area"]["left"]


def test_shared_server_matches_concurrent_requests_and_rejects_stale_clients(tmp_path):
    class Echo:
        metadata = {}

        def analyse(self, events):
            return {"reports": [e["kind"] for e in events], "review": "risk", "critical_area": "front"}

    with ThreadPoolExecutor(max_workers=3) as pool:
        server = pool.submit(serve, tmp_path, Echo())
        try:
            for _ in range(100):
                if (tmp_path / "ready.json").exists():
                    break
                time.sleep(.01)
            key = json.loads((tmp_path / "ready.json").read_text())["server_id"]
            jobs = [pool.submit(query, tmp_path, key, [{"kind": scene}], timeout=5) for scene in ["01", "07"]]
            responses = [job.result() for job in jobs]
            assert [reply["reports"] for reply in responses] == [["01"], ["07"]]
            assert responses[0]["request_id"] != responses[1]["request_id"]
            with pytest.raises(RuntimeError, match="Mismatched"):
                query(tmp_path, "stale", [{"kind": "02"}], timeout=5)
        finally:
            (tmp_path / "STOP").touch()
            server.result(timeout=5)
    assert not (tmp_path / "ready.json").exists()
    assert not list(tmp_path.glob("*-*.json"))
