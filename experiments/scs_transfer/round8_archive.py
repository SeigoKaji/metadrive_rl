"""Package the current Round 8 report for offline use on another computer."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from project_paths import PROJECT_ROOT


DEFAULT_SOURCE = PROJECT_ROOT / "outputs" / "ppo_round8"
DEFAULT_ARCHIVE = PROJECT_ROOT / "docs" / "round8_artifacts" / "round8_progress.zip"
CHECKPOINT_MODEL = re.compile(r'<a href="[^"<>]*/checkpoints/[^"<>]+\.zip">[^<]*</a> · ')
CSV_LINKS = ("evaluation_json", "step_trace", "gif", "trajectory_plot", "timeseries_plot", "model_zip")
REQUIRED_FILES = (
    "selection.json", "lane_preflight.json", "01_D_256/input_profile.toml",
    "03_selected_256_points/input_profile.toml", "seed_preview/index.html",
)
ARCHIVE_NOTE = (
    "このZIPには最終モデルの重みを収録しています。途中モデルは評価JSON、ステップ記録、"
    "比較CSVで参照できます。途中モデルの重みはZIPから省略しました。"
)


class PageLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.urls: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if value and name in ("href", "src"):
                self.urls.append(value)
            elif value and name == "id":
                self.ids.add(value)


def _copy(source: Path, stage: Path, relative: Path) -> None:
    path = source / relative
    target = stage / relative
    if target.is_file():
        return
    if not path.resolve().is_relative_to(source) or not path.is_file():
        raise ValueError(f"Missing or external report asset: {relative}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)


def _link_path(root: Path, page: Path, link: str) -> Path | None:
    url = urlsplit(link)
    if url.scheme or url.netloc or not url.path:
        return None
    return (page.parent / unquote(url.path)).resolve().relative_to(root)


def _page_links(root: Path, page: Path) -> list[Path]:
    parsed = PageLinks()
    parsed.feed(page.read_text(encoding="utf-8"))
    for url in parsed.urls:
        if url.startswith("#") and unquote(url[1:]) not in parsed.ids:
            raise ValueError(f"{page}: broken fragment {url}")
    return [relative for url in parsed.urls if (relative := _link_path(root, page, url)) is not None]


def _snapshot(source: Path, stage: Path) -> dict:
    with (source / ".report.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        for relative in REQUIRED_FILES:
            _copy(source, stage, Path(relative))
        for path in sorted((source / "report").iterdir()):
            if path.suffix in {".csv", ".html", ".png"}:
                _copy(source, stage, path.relative_to(source))
        for path in sorted((source / "seed_preview").rglob("*.png")):
            _copy(source, stage, path.relative_to(source))

        main_page = stage / "report/index.html"
        html = CHECKPOINT_MODEL.sub("", main_page.read_text(encoding="utf-8"))
        html = html.replace("</header>", f'<p class="note">{ARCHIVE_NOTE}</p></header>', 1)
        main_page.write_text(html, encoding="utf-8")
        for page in (*sorted((stage / "report").glob("*.html")), stage / "seed_preview/index.html"):
            for relative in _page_links(stage, page):
                _copy(source, stage, relative)

        totals = {}
        for name in ("checkpoints.csv", "comparison.csv"):
            path = stage / "report" / name
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                fields = reader.fieldnames
                rows = list(reader)
            totals[name] = len(rows)
            for row in rows:
                if row.get("stage") == "checkpoint":
                    row["model_zip"] = ""
                if name == "comparison.csv":
                    run = Path(row["variant"]) / row["direction"]
                    for filename in ("training_summary.json", "ppo_updates.csv", "seed_usage.csv", "training_episodes.csv"):
                        _copy(source, stage, run / filename)
                for key in CSV_LINKS:
                    relative = _link_path(stage, path, row.get(key, ""))
                    if relative is not None:
                        _copy(source, stage, relative)
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        report_time = (source / "report/index.html").stat().st_mtime

    (stage / "index.html").write_text(f'''<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>第8回 PPO 評価レポート</title><h1>第8回 PPO 評価レポート</h1>
<p>最終評価 {totals['comparison.csv']}件、途中・最終評価 {totals['checkpoints.csv']}件。</p>
<p><a href="report/index.html">結果レポートを開く</a> · <a href="seed_preview/index.html">マップ一覧を開く</a></p>
<p>{ARCHIVE_NOTE}</p></html>''', encoding="utf-8")
    for page in (stage / "index.html", *stage.glob("report/*.html"), stage / "seed_preview/index.html"):
        for relative in _page_links(stage, page):
            if not (stage / relative).is_file():
                raise ValueError(f"{page}: missing staged asset {relative}")
    return {"report_built_utc": datetime.fromtimestamp(report_time, tz=timezone.utc).isoformat(), **totals}


def archive(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="round8-snapshot-", dir="/tmp") as working:
        stage = Path(working) / "snapshot"
        manifest = _snapshot(source, stage)
        (stage / "snapshot.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        files = [path for path in sorted(stage.rglob("*")) if path.is_file()]
        pending = Path(working) / "snapshot.zip"
        with ZipFile(pending, mode="w", compression=ZIP_DEFLATED, compresslevel=3) as output:
            for path in files:
                output.write(path, path.relative_to(stage).as_posix())
        with ZipFile(pending) as output:
            failure = output.testzip()
            if failure is not None:
                raise ValueError(f"ZIP integrity check failed for {failure}")
        size = pending.stat().st_size
        # Stage on the destination filesystem for atomic replacement across mounts.
        with TemporaryDirectory(prefix=".round8-archive-", dir=destination.parent) as publish:
            temporary = Path(publish) / destination.name
            shutil.copyfile(pending, temporary)
            temporary.replace(destination)
    print(f"{destination}: {len(files)} files, {size:,} bytes, "
          f"{manifest['comparison.csv']} final and {manifest['checkpoints.csv']} total evaluations")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--destination", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    archive(args.source.resolve(), args.destination.resolve())


if __name__ == "__main__":
    main()
