"""Static CurricuVLM geometry, analysis timing and per-training-run isolation."""

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from threading import Event
import time

import numpy as np
import pytest

from experiments.scs_transfer import curricuvlm as curriculum
from experiments.scs_transfer import curricuvlm_server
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
    generator = curriculum.build_generator(scene=scene, seed=7, assets=tmp_path, output_dir=output, steps=10_000)
    assert generator.description()["regular_positions"] == FIXED[scene]
    for episode in range(4):
        step = 4900 + 30 * episode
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
        position = generator.generate(episode=episode, step=9000 + 30 * episode)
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
        generator.observe(episode=episode, step=9030 + 30 * episode, trace=_trace(scene),
                          terminated=True, truncated=False)
    assert len(generator.rollouts) == 5
    generator.close()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["analyses"] == len(calls)
    assert summary["generated_by_area"]["front"] and summary["generated_by_area"]["left"]


@pytest.mark.parametrize(("learning_starts", "first"), [(52, 2), (53, 3)])
def test_warmup_and_boundary_crossing_episodes_never_enter_curriculum(tmp_path, monkeypatch, learning_starts, first):
    queue = tmp_path / "vlm_queue"
    queue.mkdir()
    write_json(queue / "ready.json", {"server_id": "warmup-test"})
    output = tmp_path / "generator"
    generator = curriculum.build_generator(scene="01", seed=4, assets=tmp_path, output_dir=output,
                                          steps=12_000, learning_starts=learning_starts)
    assert generator.description()["learning_starts"] == learning_starts
    calls = []

    def analyse(path, key, events):
        calls.append(len(events))
        return {"reports": ["contact"] * len(events), "review": "risk", "critical_area": "front"}

    monkeypatch.setattr(curriculum, "query", analyse)
    for episode in range(first + 2):
        assert not calls
        start = episode * 26
        assert not generator.generate(episode=episode, step=start)["generated"]
        rows = _trace("01")
        for i, row in enumerate(rows[1:]):
            if start + i < learning_starts:
                row["action_log_prob"] = 0.0
        generator.observe(episode=episode, step=start + 26, trace=rows, terminated=True, truncated=False)
    assert not calls
    step = learning_starts + 5000
    generator.observe(episode=first+2, step=step, trace=_trace("01", contact=False), terminated=True, truncated=False)
    assert calls == [2]
    expected = [first, first + 1]
    audit = json.loads((output / "analysis-0001" / "analysis.json").read_text())
    assert [event["episode"] for event in audit["events"]] == expected
    assert len(generator.placements) == 3
    assert sorted(int(p.stem) for p in (output / "rollouts").glob("*.npz")) == [*expected, first + 2]
    proposal = generator.generate(episode=first + 3, step=step)
    assert proposal["source_rollouts"] == [*expected, first + 2]
    assert proposal["trigger_probability"] == pytest.approx(0.9 * 2 * step / 12_000)
    generator.close()
    assert json.loads((output / "summary.json").read_text())["excluded_warmup_episodes"] == first


@pytest.mark.parametrize("failures", [1, 2, 20])
def test_full_budget_first_review_clock_and_later_intervals(tmp_path, monkeypatch, failures):
    queue = tmp_path / "vlm_queue"
    queue.mkdir()
    write_json(queue / "ready.json", {"server_id": "clock-test"})
    generator = curriculum.build_generator(scene="01", seed=0, assets=tmp_path, output_dir=tmp_path / "generator",
                                          steps=100_000, learning_starts=10_000)
    assert generator.description()["first_review_at_full_batch_or_step"] == 15_000
    assert generator.description()["analysis_interval_steps"] == 6250
    calls = []

    def analyse(path, key, events):
        calls.append(len(events))
        return {"reports": ["contact"] * len(events), "review": "risk", "critical_area": "front"}

    monkeypatch.setattr(curriculum, "query", analyse)
    episode = 0

    def observe(step, failed=True):
        nonlocal episode
        generator.observe(episode=episode, step=step, trace=_trace("01", contact=failed),
                          terminated=True, truncated=False)
        episode += 1

    for i in range(failures):
        assert not calls
        observe(10_000 + (i + 1) * 26)
    if failures == 20:
        assert calls == [20] and generator.last_analysis == 10_520
        return
    observe(14_999, failed=False)
    assert not calls
    observe(15_000, failed=False)
    if failures == 1:
        assert not calls
        observe(15_026)
        assert calls == [2] and generator.last_analysis == 15_026
        return
    assert calls == [2] and generator.last_analysis == 15_000
    assert generator.generate(episode=episode, step=15_000)["trigger_probability"] == pytest.approx(.27)
    observe(15_026)
    observe(15_052)
    observe(21_249, failed=False)
    assert calls == [2]
    observe(21_250, failed=False)
    assert calls == [2, 2] and generator.last_analysis == 21_250


def test_failed_vlm_request_does_not_publish_a_review_or_enable_generation(tmp_path, monkeypatch):
    queue = tmp_path / "vlm_queue"
    queue.mkdir()
    write_json(queue / "ready.json", {"server_id": "failed-test"})
    output = tmp_path / "generator"
    generator = curriculum.build_generator(scene="02", seed=0, assets=tmp_path, output_dir=output, steps=10_000)

    def fail(*args):
        raise OSError("request failed")

    monkeypatch.setattr(curriculum, "query", fail)
    generator.observe(episode=0, step=4974, trace=_trace("02"), terminated=True, truncated=False)
    with pytest.raises(OSError, match="request failed"):
        generator.observe(episode=1, step=5000, trace=_trace("02"), terminated=True, truncated=False)
    assert not list(output.glob("*/analysis.json"))
    assert generator.analyses == 0 and generator.area is None
    assert not generator.generate(episode=2, step=5000)["generated"]


@contextmanager
def _server(tmp_path, model):
    with ThreadPoolExecutor(max_workers=1) as pool:
        server = pool.submit(serve, tmp_path, model)
        try:
            for _ in range(100):
                if (tmp_path / "ready.json").exists():
                    break
                time.sleep(.01)
            yield json.loads((tmp_path / "ready.json").read_text())["server_id"]
        finally:
            (tmp_path / "STOP").touch()
            server.result(timeout=5)
    assert not (tmp_path / "ready.json").exists()
    assert not list(tmp_path.glob("*-*.json"))


def test_shared_server_matches_concurrent_requests_and_rejects_stale_clients(tmp_path):
    class Echo:
        metadata = {}

        def analyse(self, events):
            return {"reports": [e["kind"] for e in events], "review": "risk", "critical_area": "front"}

    with _server(tmp_path, Echo()) as key, ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(query, tmp_path, key, [{"kind": scene}], timeout=5) for scene in ["01", "07"]]
        responses = [job.result() for job in jobs]
        assert [reply["reports"] for reply in responses] == [["01"], ["07"]]
        assert responses[0]["request_id"] != responses[1]["request_id"]
        with pytest.raises(RuntimeError, match="Mismatched"):
            query(tmp_path, "stale", [{"kind": "02"}], timeout=5)


def test_query_rejects_model_failure_or_incomplete_reports(tmp_path):
    class Broken:
        metadata = {}

        def analyse(self, events):
            missing = events[0]["kind"]
            if missing == "error":
                raise RuntimeError("inference failed")
            reply = {"reports": ["contact"], "review": "risk", "critical_area": "front"}
            del reply[missing]
            return reply

    with _server(tmp_path, Broken()) as key:
        with pytest.raises(RuntimeError, match="inference failed"):
            query(tmp_path, key, [{"kind": "error"}], timeout=5)
        for field in ("critical_area", "reports", "review"):
            with pytest.raises(ValueError, match="Incomplete"):
                query(tmp_path, key, [{"kind": field}], timeout=5)


def test_query_cancels_on_timeout_or_stop(tmp_path, monkeypatch):
    write_json(tmp_path / "ready.json", {"server_id": "idle"})
    with pytest.raises(TimeoutError, match="timed out"):
        query(tmp_path, "idle", [{"kind": "contact"}], timeout=0)
    assert not list(tmp_path.glob("request-*.json"))
    monkeypatch.setattr(time, "sleep", lambda _: (tmp_path / "STOP").touch())
    with pytest.raises(RuntimeError, match="server stopped"):
        query(tmp_path, "idle", [{"kind": "contact"}], timeout=5)
    assert not list(tmp_path.glob("request-*.json"))


def test_interrupted_client_removes_both_files(tmp_path, monkeypatch):
    write_json(tmp_path / "ready.json", {"server_id": "idle"})

    def interrupt(_):
        request, = tmp_path.glob("request-*.json")
        write_json(tmp_path / request.name.replace("request-", "reply-"), {})
        raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        query(tmp_path, "idle", [{"kind": "contact"}], timeout=5)
    assert not list(tmp_path.glob("*-*.json"))


def test_interrupted_server_releases_waiting_client(tmp_path):
    class Interrupted:
        metadata = {}

        def analyse(self, events):
            raise KeyboardInterrupt

    client_released = False
    with pytest.raises(KeyboardInterrupt):
        with _server(tmp_path, Interrupted()) as key:
            with pytest.raises(RuntimeError, match="server stopped"):
                query(tmp_path, key, [{"kind": "contact"}], timeout=5)
            client_released = True
    assert client_released
    assert not list(tmp_path.glob("*.json"))
    assert not list(tmp_path.glob("*.tmp"))


def test_server_discards_late_reply_if_client_cancels_during_publication(tmp_path, monkeypatch):
    class Echo:
        metadata = {}

        def analyse(self, events):
            return {"reports": ["contact"], "review": "risk", "critical_area": "front"}

    published = Event()
    request = tmp_path / "request-late.json"

    def publish(path, data):
        if path.name == "reply-late.json":
            request.unlink()  # Client times out after the server checked for this request.
            write_json(path, data)
            published.set()
        else:
            write_json(path, data)

    monkeypatch.setattr(curricuvlm_server, "write_json", publish)
    with _server(tmp_path, Echo()) as key:
        write_json(request, {"request_id": "late", "server_id": key, "events": [{"kind": "contact"}]})
        assert published.wait(5)
    assert not list(tmp_path.glob("*.tmp"))
