import gzip
import json
from hashlib import sha256
from shutil import copyfile

import pytest
from PIL import Image

from experiments.scs_transfer import round11_report, run_round11


def _write_short_evaluation(trial, condition, config, summary):
    case_id = "X-R-X-0-roach"
    directory = trial / "evaluation" / case_id
    directory.mkdir(parents=True)
    gif = directory / "episode_0001.gif"
    step_trace = directory / "steps.jsonl.gz"

    # One control step from rest, followed by a step-limit truncation.
    approach = {
        "episode": 1,
        "map_seed": 0,
        "in_target_lane": True,
        "on_route_road": True,
        "turn_start_s_m": 50.0,
        "turn_phase": "before",
        "turn_footprint": False,
        "speed_reward_details": {"desired_speed_mps": 60.0 / 3.6},
    }
    rows = (
        dict(approach, step=0, speed_kmh=0.0, route_s_m=5.0, requested_action=None),
        dict(approach, step=1, speed_kmh=0.85, route_s_m=5.02, requested_action=[0.0, 0.5]),
    )
    with gzip.open(step_trace, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    first_frame = Image.new("RGB", (2, 2), "black")
    second_frame = Image.new("RGB", (2, 2), "white")
    first_frame.save(gif, save_all=True, append_images=[second_frame], duration=100, loop=0)

    settings = run_round11.CONDITIONS[condition]
    result = {
        "status": "success",
        "case_id": case_id,
        "x_timesteps": summary["actual_stage_timesteps"],
        "trial": "A",
        "map_seed": 0,
        "target_lane_number": 2,
        "evaluation_initial_speed_kmh": 0,
        "evaluation_episodes": 1,
        "deterministic": True,
        "requested_total_timesteps": config["requested_total_timesteps"],
        "experiment_round": settings.experiment_round,
        "comparison_condition": condition,
        "lookahead_variant": settings.variant,
        "prediction_horizons_s": [1.0],
        "prediction_reward_weight": settings.prediction_weight,
        "training_device": "cpu",
        "evaluation_device": "cpu",
        "arrival_reward_mode": "metadrive",
        "profile_sha256": config["environment"]["source"]["sha256"],
        "model_sha256": summary["model_sha256"],
        "initial_observation": [0.0] * settings.observation_dim,
        "control_dt_s": 0.1,
        "gif": gif.relative_to(trial).as_posix(),
        "step_trace": step_trace.relative_to(trial).as_posix(),
        "episodes": [{
            "episode_length": len(rows) - 1,
            "termination_reason": "max_step_truncation",
            "success": False,
            "out_of_road": False,
            "turn_pass": False,
            "stops": [],
            "timeout": True,
            "stopped_until_timeout": False,
        }],
    }
    (directory / "result.json").write_text(json.dumps(result))
    return result["gif"]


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

    for name in ("training_summary.json", "initialization.json"):
        copyfile(source / "roach/X-R" / name, directory / name)
    summary = json.loads((directory / "training_summary.json").read_text())
    step = summary["actual_stage_timesteps"]
    ledger = directory / "checkpoints" / f"{step:08d}.json"
    ledger.parent.mkdir()
    ledger.write_text(json.dumps({"model_sha256": summary["model_sha256"],
                                  "update": {"experiment_id": "X-R", "stage_timesteps": step}}))
    gif = _write_short_evaluation(trial, condition, config, summary)

    round11_report.write_report(lookahead, baseline, html, None, partial=True, training_device="cpu")
    report = html.read_text()
    assert "MetaDrive標準の到達報酬・CPU" in report
    assert "1/380" in report
    assert f'href="../round10/{condition}/A/{gif}"' in report
    assert f'src="../round10/{condition}/A/{gif}"' in report
    assert f'../round10/{condition}/A/input_profile.toml' in report
