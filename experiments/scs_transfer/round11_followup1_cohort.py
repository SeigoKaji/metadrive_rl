"""Find the saved CPU Round 11 episodes eligible for the turn control probe."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
import json
from pathlib import Path
import sys

from .compare_weights import _trace
from .evaluate import EVALUATION_SEED
from .round8_settings import CHECKPOINTS, MAP_SEEDS, REQUESTED_TIMESTEPS
from .round10_matrix_evaluate import MatrixCase
from .round10_report import _entry_row
from .round11_report import CONDITIONS, PPO_TRIALS, _load_record, _require_fields
from .run_round11 import CPU_LOOKAHEAD_OUTPUT
from .train import ROUND8_CONDITIONS


DEFAULT_SOURCE_ROOT = CPU_LOOKAHEAD_OUTPUT
CONDITION = next(condition for condition in CONDITIONS if condition.name == "multi_1to5s_w005")
BRANCH_DISTANCE_M = 30.0


@dataclass(frozen=True)
class SavedEpisode:
    """One deterministic saved evaluation and its first approach and turn milestones."""

    case_id: str
    trial: str
    direction: str
    timesteps: int
    map_seed: int
    evaluation_seed: int
    episode: int
    target_lane: int
    checkpoint: Path
    profile: Path
    result_path: Path
    trace_path: Path
    model_sha256: str
    profile_sha256: str
    branch_step: int | None
    entry_step: int | None
    departed_before_branch: bool | None

    @property
    def key(self) -> str:
        return f"{self.trial}-{self.case_id}"

    @property
    def matrix_case(self) -> MatrixCase:
        final = self.timesteps == CHECKPOINTS[-1]
        return MatrixCase(
            self.direction, "X", self.map_seed, 0, "comparison_x" if final else "diagnostics",
            self.checkpoint, 0, 0, suffix="-roach" if final else f"-roach-{self.timesteps:08d}",
            expected_sha256=self.model_sha256,
            condition=replace(ROUND8_CONDITIONS[self.direction], speed_kmh=0),
            target_lane_number=self.target_lane, profile_sha256=self.profile_sha256,
            x_timesteps=self.timesteps, trial=self.trial, budget=REQUESTED_TIMESTEPS,
            lookahead_variant=CONDITION.variant, comparison_condition=CONDITION.name, training_device="cpu",
        )

    def load_result(self) -> dict:
        return json.loads(self.result_path.read_text(encoding="utf-8"))

    def load_rows(self) -> list[dict]:
        result = self.load_result()
        rows = _trace(self.profile.parent, result)
        if rows is None:
            raise FileNotFoundError(self.trace_path)
        if any(row["episode"] != self.episode for row in rows):
            raise ValueError(f"{self.trace_path}: mismatched episode number")
        return rows

    def to_dict(self) -> dict:
        return {"key": self.key, **{key: str(value) if isinstance(value, Path) else value
                                    for key, value in asdict(self).items()}}


def load_cohort(root: Path = DEFAULT_SOURCE_ROOT) -> list[SavedEpisode]:
    """Verify the fixed CPU collection and keep every run in the selection ledger."""

    root = root.resolve()
    cohort = []
    for trial in PPO_TRIALS:
        for direction in MAP_SEEDS:
            record = _load_record(root, CONDITION, trial, direction, "cpu")
            run = record.run
            if run.training_status != "success" or tuple(run.evaluations) != CHECKPOINTS:
                raise ValueError(f"{run.directory}: all {len(CHECKPOINTS)} saved evaluations are required")
            for step, evaluation in run.evaluations.items():
                result = evaluation.result
                if len(result["episodes"]) != 1 or evaluation.episode["episode"] != 1:
                    raise ValueError(f"{evaluation.filename}: expected one evaluation episode numbered 1")
                entry = _entry_row(evaluation)
                entry_step = None if entry is None else next(
                    index for index, row in enumerate(evaluation.rows) if row is entry
                )
                branch_step = next((index for index, row in enumerate(evaluation.rows)
                                    if row["turn_start_s_m"] - row["route_s_m"] <= BRANCH_DISTANCE_M), None)
                if (entry_step is None) != (evaluation.episode["turn_enter_speed_kmh"] is None):
                    raise ValueError(f"{evaluation.filename}: saved summary and trace disagree on turn entry")
                if entry_step is not None and (branch_step is None or branch_step >= entry_step):
                    raise ValueError(f"{evaluation.filename}: missing a 30 m approach state before turn entry")
                path = run.directory / ("final.zip" if step == CHECKPOINTS[-1] else f"checkpoints/{step:08d}.zip")
                trace = evaluation.filename.with_name("steps.jsonl.gz")
                _require_fields(result, {
                    "evaluation_seed": EVALUATION_SEED, "action_space_type": "Box",
                    "vec_observation_normalization": False, "vec_reward_normalization": False,
                    "checkpoint": path.relative_to(run.root).as_posix(),
                    "step_trace": trace.relative_to(run.root).as_posix(),
                }, evaluation.filename)
                with path.open("rb") as file:
                    if file_digest(file, "sha256").hexdigest() != result["model_sha256"]:
                        raise ValueError(f"{path}: model ZIP differs from the saved evaluation")
                cohort.append(SavedEpisode(
                    case_id=result["case_id"], trial=trial, direction=direction, timesteps=step,
                    map_seed=result["map_seed"], evaluation_seed=result["evaluation_seed"],
                    episode=evaluation.episode["episode"], target_lane=result["target_lane_number"], checkpoint=path,
                    profile=run.root / "input_profile.toml", result_path=evaluation.filename, trace_path=trace,
                    model_sha256=result["model_sha256"], profile_sha256=result["profile_sha256"],
                    branch_step=branch_step, entry_step=entry_step,
                    departed_before_branch=None if branch_step is None else any(
                        not row["in_target_lane"] for row in evaluation.rows[:branch_step + 1]
                    ),
                ))
    return cohort


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    args = parser.parse_args()
    json.dump([case.to_dict() for case in load_cohort(args.source_root)], sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
