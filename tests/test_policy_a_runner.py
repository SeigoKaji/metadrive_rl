from dataclasses import asdict, replace
from hashlib import sha256
import tomllib

import pytest

from experiments.scs_transfer import run_round13
from experiments.scs_transfer.run_policy_a import (
    DEFAULT_OUTPUT, ENVIRONMENT_OPTIONS, PLAN, RECIPE, RECIPE_5S, RECIPE_OVER1, RECIPE_TRIAL_A, RECIPE_TRIAL_D,
    RECIPE_TRIAL_D_OVER1, RECIPE_ZHANG, RECIPES, SCENES, Scene, _check_config, _profile, _train, default_output, environment_options,
    run_directory, scene_spec,
)


@pytest.mark.parametrize(("smoke", "n_steps", "requested", "actual"), [
    (False, 4096, 600000, 606208),
    (True, 16, 128, 128),
])
def test_policy_a_profile_preserves_base_except_native_progress(smoke, n_steps, requested, actual):
    profile_bytes = _profile(smoke)
    assert _profile(smoke, RECIPE) == profile_bytes
    profile = tomllib.loads(profile_bytes.decode())
    reference = tomllib.loads(run_round13._profile(smoke).decode())
    assert reference["environment"]["common"]["use_lateral_reward"] is False
    reference["environment"]["common"]["use_lateral_reward"] = True
    assert profile == reference
    assert ENVIRONMENT_OPTIONS["progress_reward_mode"] == "current_lane"
    assert ENVIRONMENT_OPTIONS["use_lateral_reward"] is True
    training, lookahead = profile["training"], profile["lookahead"]
    assert (training["seed"], training["n_steps"], training["total_timesteps"]) == (0, n_steps, requested)
    assert PLAN.checkpoints(smoke)[-1] == actual
    assert (training["num_envs"], training["batch_size"], training["n_epochs"], training["device"]) == (
        4, 64, 10, "cuda",
    )
    assert (PLAN.trial, PLAN.heading_weight, PLAN.learning_rate_final) == (None, 0.05, 0.0003)
    assert (PLAN.speed_reward_mode, PLAN.speed_reward_lambda_over) == ("roach_asymmetric", 0.5)
    assert lookahead["lookahead_times_s"] == [1, 2, 3, 4, 5]
    assert lookahead["prediction_reward_weight"] == 0.05
    assert not lookahead["lateral_accel_reward_enabled"]
    assert len(lookahead["route_point_distances_m"]) == 15


@pytest.mark.parametrize("scene", ["01", "02", "07"])
def test_participant_profile_only_overrides_common_termination_settings(scene):
    reference = tomllib.loads(_profile(False, RECIPE_TRIAL_D).decode())
    common = reference["environment"]["common"]
    assert (common["out_of_road_penalty"], common["start_lane_objective"]) == (200.0, "return")
    assert common["out_of_road_done"] is True
    common.update(out_of_road_penalty=5.0, start_lane_objective="off")
    assert tomllib.loads(_profile(False, RECIPE_TRIAL_D, participant_scene=scene).decode()) == reference


@pytest.mark.parametrize("assignment", [
    b"out_of_road_penalty = 200.0\n",
    b'start_lane_objective = "return"\n',
])
@pytest.mark.parametrize("problem", ["missing", "duplicate", "moved"])
def test_participant_profile_rejects_settings_missing_or_duplicated_in_common(monkeypatch, assignment, problem):
    source = run_round13._profile(False)
    if problem == "duplicate":
        source = source.replace(assignment, assignment * 2)
    else:
        source = source.replace(assignment, b"")
        if problem == "moved":
            source = source.replace(b"[environment.train]\n", b"[environment.train]\n" + assignment)
    monkeypatch.setattr(run_round13, "_profile", lambda *args, **kwargs: source)

    key = assignment.decode().split(" = ")[0]
    with pytest.raises(ValueError, match=rf"\[environment\.common\]\.{key}\b"):
        _profile(False, participant_scene="01")


def test_participant_profile_overwrites_valid_changes_to_common_values(monkeypatch):
    source = run_round13._profile(False).replace(
        b"out_of_road_penalty = 200.0\n", b"out_of_road_penalty\t= 40  # road boundary\n",
    ).replace(
        b'start_lane_objective = "return"\n', b"start_lane_objective = 'strict'\n",
    )
    monkeypatch.setattr(run_round13, "_profile", lambda *args, **kwargs: source)
    generated = _profile(False, participant_scene="02")
    assert b"out_of_road_penalty\t= 5.0  # road boundary\n" in generated
    assert b'start_lane_objective = "off"\n' in generated


@pytest.mark.parametrize("section", ["train", "evaluation"])
def test_participant_profile_rejects_stage_overrides(monkeypatch, section):
    header = f"[environment.{section}]\n".encode()
    source = run_round13._profile(False).replace(header, header + b"out_of_road_penalty = 200.0\n")
    monkeypatch.setattr(run_round13, "_profile", lambda *args, **kwargs: source)

    with pytest.raises(ValueError, match=rf"\[environment\.{section}\] overrides .*out_of_road_penalty"):
        _profile(False, participant_scene="07")


@pytest.mark.parametrize("smoke", [False, True])
def test_policy_a_single_prediction_preserves_other_settings(smoke):
    single = tomllib.loads(_profile(smoke, RECIPE_5S).decode())
    expected = tomllib.loads(_profile(smoke).decode())
    del expected["lookahead"]["lookahead_times_s"]
    expected["lookahead"]["prediction_reward_weight"] = 0.02
    assert single == expected
    lookahead = single["lookahead"]
    assert lookahead["lookahead_time_s"] == 5.0
    assert lookahead["lateral_lookahead_s"] == 1.0
    assert lookahead["observation_normalization_m"] == 100.0
    plan = RECIPES[RECIPE_5S]
    assert plan.observation_dim == 310
    assert plan.prediction_horizons_s == (5.0,)
    assert plan.environment_options == PLAN.environment_options
    assert plan.checkpoints(smoke) == PLAN.checkpoints(smoke)


@pytest.mark.parametrize(("original_recipe", "over1_recipe"), [
    (RECIPE_5S, RECIPE_OVER1), (RECIPE_TRIAL_D, RECIPE_TRIAL_D_OVER1),
])
@pytest.mark.parametrize("smoke", [False, True])
def test_policy_a_over1_differs_from_single_prediction_only_in_speed_penalty(smoke, original_recipe, over1_recipe):
    assert _profile(smoke, over1_recipe) == _profile(smoke, original_recipe)
    assert RECIPES[over1_recipe] == replace(RECIPES[original_recipe], speed_reward_lambda_over=1.0)
    original = environment_options(original_recipe)
    assert original == environment_options(RECIPE) == ENVIRONMENT_OPTIONS
    assert original["speed_reward_lambda_over"] == 0.5
    assert environment_options(over1_recipe) == {**original, "speed_reward_lambda_over": 1.0}


@pytest.mark.parametrize(("recipe", "trial", "batch_size", "n_epochs", "final_lr", "schedule", "lambda_over"), [
    (RECIPE_TRIAL_A, "A", 64, 10, 0.0003, "constant", 0.5),
    (RECIPE_TRIAL_D, "D", 256, 5, 0.00003, "linear_by_rollout", 0.5),
    (RECIPE_TRIAL_D_OVER1, "D", 256, 5, 0.00003, "linear_by_rollout", 1.0),
])
@pytest.mark.parametrize(("smoke", "n_steps", "requested", "actual", "rollouts"), [
    (True, 8, 512, 512, 2), (False, 1024, 600000, 622592, 19),
])
def test_policy_a_trials_keep_environment_and_apply_canonical_ppo(
    tmp_path, monkeypatch, recipe, trial, batch_size, n_epochs, final_lr, schedule, lambda_over, smoke, n_steps,
    requested, actual, rollouts,
):
    from configs.experiment_config import load_experiment_config
    from experiments.scs_transfer import environment, train

    profile = _profile(smoke, recipe)
    reference = tomllib.loads(_profile(smoke, RECIPE_5S).decode())
    reference["training"].update(
        num_envs=32, n_steps=n_steps, total_timesteps=requested, batch_size=batch_size, n_epochs=n_epochs,
    )
    assert reference["training"]["device"] == "cuda"
    assert tomllib.loads(profile.decode()) == reference
    options = environment_options(recipe)
    assert options == {**environment_options(RECIPE_5S), "speed_reward_lambda_over": lambda_over}
    plan = RECIPES[recipe]
    assert (plan.observation_dim, plan.trial, plan.learning_rate_final) == (310, trial, final_lr)

    path = tmp_path / "input_profile.toml"
    path.write_bytes(profile)
    selection = load_experiment_config(path, allow_continuous_actions=True)
    monkeypatch.setattr(train, "base_selection", lambda: selection)
    monkeypatch.setattr(environment, "base_selection", lambda: selection)
    monkeypatch.setattr(train.TrainingRun, "run", lambda self: None)
    condition = train.Condition("X-R", "X", (0,), 0, 600000)
    profile_digest = sha256(profile).hexdigest()
    run = _train(tmp_path, condition, smoke, False, profile_digest, options, recipe)
    assert (run.trial, run.seed, run.n_envs, run.n_steps) == (trial, 0, 32, n_steps)
    assert (run.ppo_kwargs["batch_size"], run.ppo_kwargs["n_epochs"]) == (batch_size, n_epochs)
    assert (run.requested, run.expected_steps, run.expected_rollouts) == (requested, actual, rollouts)
    assert (run.ppo_kwargs["learning_rate"], run.final_learning_rate, run.learning_rate_schedule) == (
        0.0003, final_lr, schedule,
    )

    resolved = environment.env_description("X", (0,), 0, **options)
    assert resolved["speed_reward_lambda_over"] == lambda_over
    config = {
        "condition": {**asdict(condition), "map_seeds": [0]},
        "smoke": smoke,
        "trial": trial,
        "recipe": recipe,
        "requested_total_timesteps": run.requested,
        "transfer": {"source": None, "source_model_sha256": None},
        "environment": resolved,
        "ppo": {
            **run.ppo_kwargs, "policy": run.training["policy"], "num_envs": run.n_envs, "device": run.training["device"],
            "rl_seed": run.seed, "ppo_seed_argument": run.seed, "vec_normalize": False,
            "learning_rate_schedule": run.learning_rate_schedule, "learning_rate_final": run.final_learning_rate,
            "net_arch": run.policy_kwargs["net_arch"], "checkpoint_interval_transitions": run.rollout_size,
            "planned_rollouts": run.expected_rollouts,
            "planned_gradient_updates_per_rollout": run.rollout_size // batch_size * n_epochs,
        },
    }
    _check_config(config, condition, smoke, profile_digest, recipe)
    resolved["speed_reward_lambda_over"] = 0.5 if lambda_over == 1.0 else 1.0
    with pytest.raises(ValueError, match="effective environment differs"):
        _check_config(config, condition, smoke, profile_digest, recipe)


def test_policy_a_uses_exact_scenes_and_distinct_runs(tmp_path):
    assert SCENES == {
        "C-1": Scene("C", 1), "C-5": Scene("C", 5), "C-10": Scene("C", 10),
        "X-R": Scene("X", 0), "X-L": Scene("X", 5),
        "01": Scene("S", 0, "01"), "02": Scene("S", 0, "02"), "07": Scene("S", 0, "07"),
    }
    for scene in ("01", "02", "07"):
        assert scene_spec(scene, "SSS") == Scene("SSS", 0, scene)
    paths = {
        run_directory(tmp_path, scene, smoke, recipe)
        for recipe in RECIPES for scene in SCENES for smoke in (True, False)
    }
    assert len(paths) == len(RECIPES) * len(SCENES) * 2
    assert DEFAULT_OUTPUT.name == "policy_a_current_lane"
    assert default_output(RECIPE) == DEFAULT_OUTPUT
    assert default_output(RECIPE_5S).name == "policy_a_current_lane_5s_p002"
    assert default_output(RECIPE_OVER1).name == "policy_a_current_lane_5s_p002_over1"
    assert default_output(RECIPE_TRIAL_A).name == "policy_a_current_lane_5s_p002_A"
    assert default_output(RECIPE_TRIAL_D).name == "policy_a_current_lane_5s_p002_D"
    assert default_output(RECIPE_TRIAL_D_OVER1).name == "policy_a_current_lane_5s_p002_D_over1"
    assert len({default_output(recipe) for recipe in RECIPES}) == len(RECIPES)
    assert run_directory(tmp_path, "X-R", smoke=False) == tmp_path / "full" / RECIPE / "X-R"


def test_zhang_recipe_only_changes_the_reference_for_training_and_evaluation():
    scene = {"participant_scene": "07", "participant_collision_penalty": 20}
    for smoke in (True, False):
        assert _profile(smoke, RECIPE_ZHANG, **scene) == _profile(smoke, RECIPE_TRIAL_D, **scene)
    assert environment_options(RECIPE_ZHANG) == {**environment_options(RECIPE_TRIAL_D), "avoidance_reference": "zhang"}
    assert RECIPES[RECIPE_ZHANG] == RECIPES[RECIPE_TRIAL_D]
