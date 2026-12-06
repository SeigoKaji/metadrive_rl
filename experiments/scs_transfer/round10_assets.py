"""Publish the files shared by the two standalone Round 10 reports."""

from __future__ import annotations

import filecmp
from pathlib import Path
from shutil import copy2
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from .report import local_path
from .report_assets import PROJECT
from .round9_report import _link

if TYPE_CHECKING:
    from .round9_report import Evaluation
    from .round10_matrix_report import Run


DEFAULT_ASSETS = PROJECT / "docs/round10_artifacts"
ORIGINAL_ASSETS = "ppo_round10"
MATRIX_ASSETS = "ppo_round10_matrix"
LOOKAHEAD_ASSETS = "ppo_round10_time_lookahead"
RUN_FILES = (
    "effective_config.json",
    "training_summary.json",
    "ppo_updates.csv",
    "training_episodes.csv",
    "seed_usage.csv",
    "initialization.json",
    "training_devices.json",
    "final.zip",
)
EVALUATION_MEDIA = {
    "gif": "走行GIF",
    "trajectory_plot": "軌跡",
    "timeseries_plot": "操作・速度・報酬",
    "step_trace": "ステップログ",
}


def _copy(source: Path, destination: Path) -> None:
    if source == destination or not source.is_file():
        return
    if destination.is_file() and filecmp.cmp(source, destination, shallow=False):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as stream:
        pending = Path(stream.name)
    try:
        copy2(source, pending)
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)


class ReportAssets:
    def __init__(self, html: Path, directory: Path | None, roots: dict[Path, str]):
        self.html = html
        self.directory = directory
        self.roots = roots

    def _published_path(self, source: Path) -> Path:
        if self.directory is not None:
            for root, label in self.roots.items():
                if source.is_relative_to(root):
                    return self.directory / label / source.relative_to(root)
        return source

    def link(self, source: Path, title: str) -> str:
        return _link(self.html, self._published_path(source), title)

    def evaluation_links(self, run: Run, evaluation: Evaluation) -> list[str]:
        links = [self.link(evaluation.filename, "評価JSON")]
        for key, title in EVALUATION_MEDIA.items():
            if (source := local_path(run.root, evaluation.result.get(key))) is not None:
                links.append(self.link(source, title))
        return links

    def publish_run(self, run: Run) -> None:
        if self.directory is None:
            return
        for name in RUN_FILES:
            source = run.directory / name
            _copy(source, self._published_path(source))
        for step, evaluation in run.evaluations.items():
            ledger = run.directory / "checkpoints" / f"{step:08d}.json"
            for source in (ledger, evaluation.filename):
                _copy(source, self._published_path(source))
            for key in EVALUATION_MEDIA:
                if (source := local_path(run.root, evaluation.result.get(key))) is not None:
                    _copy(source, self._published_path(source))

    def publish_profiles(self, existing: Path, lookahead: Path | None = None, variants: tuple[str, ...] = ()) -> None:
        if self.directory is None:
            return
        base = existing / "input_profile.toml"
        _copy(base, self.directory / ORIGINAL_ASSETS / base.name)
        if lookahead is None:
            return
        for variant in variants:
            profiles = [path for trial in ("A", "D")
                        if (path := lookahead / variant / trial / "input_profile.toml").is_file()]
            if not profiles:
                continue
            if any(not filecmp.cmp(profiles[0], path, shallow=False) for path in profiles[1:]):
                raise ValueError(f"{lookahead / variant}: A/D input profiles differ")
            _copy(profiles[0], self.directory / LOOKAHEAD_ASSETS / variant / "input_profile.toml")
