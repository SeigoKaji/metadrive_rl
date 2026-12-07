import json
import sys
from types import SimpleNamespace

import pytest

from experiments.scs_transfer import run_round10_matrix as matrix


@pytest.mark.parametrize("archived", [False, True])
def test_budgets_finish_in_order_without_reusing_old_reward_conditions(tmp_path, monkeypatch, archived):
    original = tmp_path / "original"
    original.mkdir()
    (original / "input_profile.toml").write_bytes(b"test profile")
    monkeypatch.setattr(matrix, "ORIGINAL_ROUND10", original)
    checked = []
    monkeypatch.setattr(matrix, "_check_original", lambda direction, profile: checked.append(direction))
    calls = []

    def record(root, phase, budget, trial, direction):
        assert (root / str(budget) / trial / "input_profile.toml").read_bytes() == b"test profile"
        calls.append((phase, budget, trial, direction))

    monkeypatch.setattr(matrix, "_case_command", record)
    output = tmp_path / "new"
    args = ["matrix", "--output-root", str(output), "--jobs", "4"]
    if archived:
        monkeypatch.setattr(matrix, "DEFAULT_OUTPUT", output)
        args += ["--phase", "evaluate"]
    monkeypatch.setattr(sys, "argv", args)
    matrix.main()

    assert set(checked) == ({"X-R", "X-L"} if archived else set())
    long = {("A", "X-R"), ("A", "X-L"), ("D", "X-R"), ("D", "X-L")}
    short = {("A", "X-R"), ("D", "X-L")} if archived else long
    phases = ["evaluate"] if archived else ["train", "evaluate"]
    for budget, cases in ((600_000, short), (1_200_000, long)):
        count = len(phases) * len(cases)
        group, calls = calls[:count], calls[count:]
        assert all(call_budget == budget for _, call_budget, _, _ in group)
        for pair in cases:
            assert [phase for phase, _, trial, direction in group if (trial, direction) == pair] == phases
    assert not calls


@pytest.mark.parametrize("cached_mode, expected_mode", [(None, None), (False, False), (None, False), (False, None)])
def test_evaluation_cache_requires_matching_arrival_reward(tmp_path, monkeypatch, cached_mode, expected_mode):
    from experiments.scs_transfer import evaluate

    checkpoint = tmp_path / "final.zip"
    checkpoint.write_bytes(b"same model bytes")
    (tmp_path / "trace.jsonl").touch()
    directory = tmp_path / "evaluation" / "turn"
    directory.mkdir(parents=True)
    case = SimpleNamespace(
        id="turn", checkpoint=checkpoint, expected_sha256=None, algorithm="ppo",
        metadata=lambda _root: {} if expected_mode is None else {"arrival_reward_enabled": expected_mode},
    )
    cached = {
        "metrics_version": evaluate.METRICS_VERSION, "model_sha256": evaluate._sha256_file(checkpoint),
        "action_space_type": "Box", "step_trace": "trace.jsonl",
    }
    if cached_mode is not None:
        cached["arrival_reward_enabled"] = cached_mode
    (directory / "result.json").write_text(json.dumps(cached), encoding="utf-8")
    monkeypatch.setattr(evaluate, "_action_space_type", lambda: "Box")

    def load_policy(*_args):
        raise LookupError("cache skipped before policy loading")

    monkeypatch.setattr(evaluate, "_load_policy", load_policy)
    if cached_mode is expected_mode:
        assert evaluate._evaluate(case, tmp_path, record_media=False) == cached
    else:
        with pytest.raises(LookupError, match="cache skipped before policy loading"):
            evaluate._evaluate(case, tmp_path, record_media=False)
