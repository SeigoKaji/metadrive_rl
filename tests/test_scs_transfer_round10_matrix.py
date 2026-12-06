import sys

from experiments.scs_transfer import run_round10_matrix as matrix


def test_budgets_finish_in_order_and_existing_conditions_are_reused(tmp_path, monkeypatch):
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
    monkeypatch.setattr(sys, "argv", ["matrix", "--output-root", str(tmp_path / "new"), "--jobs", "4"])
    matrix.main()

    assert set(checked) == {"X-R", "X-L"}
    short = {("A", "X-R"), ("D", "X-L")}
    long = {("A", "X-R"), ("A", "X-L"), ("D", "X-R"), ("D", "X-L")}
    for budget, cases in ((600_000, short), (1_200_000, long)):
        count = 2 * len(cases)
        group, calls = calls[:count], calls[count:]
        assert all(call_budget == budget for _, call_budget, _, _ in group)
        for pair in cases:
            assert [phase for phase, _, trial, direction in group if (trial, direction) == pair] == ["train", "evaluate"]
    assert not calls
