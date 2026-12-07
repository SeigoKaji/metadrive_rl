import json
from hashlib import sha256
from shutil import copyfile

import pytest

from experiments.scs_transfer import round11_report, run_round11


def test_cpu_report_checks_arrival_mode_and_links_final_gif(tmp_path):
    condition = "standard_1s"
    source = round11_report.DEFAULT_ASSETS / condition / "A"
    baseline = tmp_path / "round10"
    trial = baseline / condition / "A"
    directory = trial / "roach/X-R"
    directory.mkdir(parents=True)
    config_path = directory / "effective_config.json"
    copyfile(source / "roach/X-R/effective_config.json", config_path)

    html = tmp_path / "reports/cpu.html"
    lookahead = tmp_path / "round11"
    with pytest.raises(ValueError, match="arrival_reward_mode"):
        round11_report.write_report(lookahead, baseline, html, None, partial=True, training_device="cpu")

    profile = run_round11._profile(run_round11.CONDITIONS[condition], "cpu")
    (trial / "input_profile.toml").write_bytes(profile)
    profile_hash = sha256(profile).hexdigest()
    config = json.loads(config_path.read_text())
    config["environment"].pop("arrival_reward_enabled")
    config["environment"]["arrival_reward_mode"] = "metadrive"
    config["environment"]["source"]["sha256"] = profile_hash
    config["ppo"]["device"] = "cpu"
    config_path.write_text(json.dumps(config))

    for relative in ("training_summary.json", "initialization.json", "checkpoints/00622592.json"):
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source / "roach/X-R" / relative, target)
    final = "evaluation/X-R-X-0-roach"
    (trial / final).mkdir(parents=True)
    result = json.loads((source / final / "result.json").read_text())
    result.pop("arrival_reward_enabled")
    result.update(arrival_reward_mode="metadrive", profile_sha256=profile_hash, training_device="cpu")
    (trial / final / "result.json").write_text(json.dumps(result))
    for key in ("gif", "step_trace"):
        copyfile(source / result[key], trial / result[key])

    round11_report.write_report(lookahead, baseline, html, None, partial=True, training_device="cpu")
    report = html.read_text()
    assert "MetaDrive標準の到達報酬・CPU" in report
    assert "1/380" in report
    assert f'../round10/{condition}/A/{result["gif"]}' in report
    assert f'../round10/{condition}/A/input_profile.toml' in report
