import sys
import tomllib
from dataclasses import replace

import pytest

from experiments.scs_transfer import run_round11


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_round11_runs_all_twenty_cases_with_the_frozen_comparison_profiles(tmp_path, monkeypatch, device):
    calls = []
    weights = {
        "standard_1s": 0.6, "single_5s_w060": 0.6, "multi_1to5s_w060": 0.6,
        "single_5s_w002": 0.02, "multi_1to5s_w005": 0.05,
    }
    standard_root = tmp_path / "standard"
    lookahead_root = tmp_path / "lookahead"

    def record(trial_root, profile, label, module, *options):
        name, trial = trial_root.parts[-2:]
        direction, phase = label.rsplit("-", 1)
        assert profile == trial_root / "input_profile.toml"
        assert trial_root.parents[1] == (standard_root if name == "standard_1s" else lookahead_root)
        common = ("--model", direction, "--trial", trial, "--comparison-condition", name)
        if phase == "train":
            assert module == "run_round11"
            expected_options = (*common, "--train-case", "--resume")
            if device == "cpu":
                expected_options += ("--device", "cpu")
        else:
            assert module == "round10_matrix_evaluate"
            expected_options = (*common, "--budget", "600000")
            if device == "cpu":
                expected_options += ("--training-device", "cpu")
        assert options == expected_options
        variant = name.rsplit("_w", 1)[0]
        if name == "standard_1s":
            archive = run_round11.ROUND10_PROFILE_ARCHIVE
        else:
            archive = run_round11.ROUND10_ARCHIVE / "ppo_round10_time_lookahead" / variant / "input_profile.toml"
        expected = tomllib.loads(archive.read_text(encoding="utf-8"))
        expected["training"]["device"] = device
        expected["lookahead"]["prediction_reward_weight"] = weights[name]
        assert tomllib.loads(profile.read_text(encoding="utf-8")) == expected
        calls.append((phase, name, trial, direction))

    monkeypatch.setattr(run_round11, "_command", record)
    cuda_checks = []
    monkeypatch.setattr(run_round11, "_check_cuda", lambda: cuda_checks.append(True))
    monkeypatch.setattr(sys, "argv", [
        "run_round11", "--standard-root", str(standard_root), "--lookahead-root", str(lookahead_root),
        "--device", device, "--jobs", "4", "--resume",
    ])
    run_round11.main()

    expected = {(name, trial, direction) for name in weights
                for trial in ("A", "D") for direction in ("X-R", "X-L")}
    assert len(calls) == 40
    assert set(calls[:20]) == {("train", *case) for case in expected}
    assert set(calls[20:]) == {("evaluate", *case) for case in expected}
    assert cuda_checks == ([True] if device == "cuda" else [])


def test_round11_cpu_worker_uses_metadrive_arrival_reward(tmp_path, monkeypatch):
    name = "multi_1to5s_w005"
    worker_root = tmp_path / name / "D"
    worker_root.mkdir(parents=True)
    condition = run_round11.CONDITIONS[name]
    (worker_root / "input_profile.toml").write_bytes(run_round11._profile(condition, "cpu"))
    calls = []
    monkeypatch.setattr(run_round11, "_train_configured_case", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(sys, "argv", [
        "run_round11", "--train-case", "--output-root", str(worker_root), "--device", "cpu",
        "--comparison-condition", name, "--trial", "D", "--model", "X-L", "--resume",
    ])

    run_round11.main()

    assert calls == [((worker_root, "X-L", "D", condition.observation_dim), {
        "smoke": False, "resume": True, "prediction_weight": 0.05, "device": "cpu", "arrival_reward_mode": "metadrive",
    })]


@pytest.mark.parametrize("name", ["single_5s_w002", "multi_1to5s_w005"])
def test_ppo_trainer_requires_the_intended_prediction_weight(tmp_path, monkeypatch, name):
    from experiments.scs_transfer import environment
    from experiments.scs_transfer.run_round10_lookahead import ENVIRONMENT_OPTIONS
    from experiments.scs_transfer.train import ROUND8_CONDITIONS, TrainingRun

    selected = run_round11.CONDITIONS[name]
    profile = tmp_path / "input_profile.toml"
    profile.write_bytes(run_round11._profile(selected))
    monkeypatch.setattr(environment, "BASE_PROFILE", profile)
    environment.base_selection.cache_clear()
    condition = replace(ROUND8_CONDITIONS["X-L"], speed_kmh=0, requested_total_timesteps=600_000)
    try:
        with pytest.raises(ValueError, match=r"at weight 0\.6"):
            TrainingRun(condition, tmp_path, False, True, "A", 256, **ENVIRONMENT_OPTIONS)
        run = TrainingRun(condition, tmp_path, False, True, "A", 256,
                          expected_prediction_reward_weight=selected.prediction_weight, **ENVIRONMENT_OPTIONS)
        assert run.lookahead_config["prediction_reward_weight"] == selected.prediction_weight
        assert run.arrival_reward_enabled is False and run.seed == 0
    finally:
        environment.base_selection.cache_clear()
