"""Restore the saved round 6 results and their round 4 reference using standard Python."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile


PROJECT = Path(__file__).resolve().parents[2]
BUNDLES = PROJECT / "docs/round6_artifacts"
REPORT = Path("outputs/ppo_round6/report/index.html")


def digest(stream):
    checksum = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(chunk)
    return checksum.hexdigest()


def install_member(archive, name, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        pending = Path(staging) / "result"
        with archive.open(name) as saved, pending.open("wb") as output:
            shutil.copyfileobj(saved, output)
        try:
            # Atomically publish a CRC-checked member without replacing an existing result.
            os.link(pending, target)
        except FileExistsError:
            with pending.open("rb") as saved, target.open("rb") as existing:
                if digest(saved) != digest(existing):
                    raise FileExistsError(f"Existing result differs: {target}")
        except OSError:
            # FAT and some network shares do not implement hard links.
            with pending.open("rb") as saved, target.open("xb") as output:
                try:
                    shutil.copyfileobj(saved, output)
                except BaseException:
                    output.close()
                    target.unlink()
                    raise


def restore(destination: Path) -> Path:
    destination = destination.resolve()
    manifest = json.loads((BUNDLES / "manifest.json").read_text(encoding="utf-8"))["archives"]
    missing = {}
    for name, expected_hash in manifest.items():
        bundle = BUNDLES / name
        with bundle.open("rb") as stream:
            if digest(stream) != expected_hash:
                raise ValueError(f"Archive checksum differs: {bundle}")
        missing[bundle] = []
        with ZipFile(bundle) as archive:
            for entry in archive.infolist():
                member = PurePosixPath(entry.filename)
                if (member.parts[:1] != ("outputs",) or ".." in member.parts
                        or "\\" in entry.filename or ":" in entry.filename):
                    raise ValueError(f"Invalid output path: {entry.filename}")
                target = destination / member
                if target.resolve() != target:
                    raise ValueError(f"Output path contains a symbolic link: {target}")
                if entry.is_dir():
                    continue
                if target.is_file() and target.stat().st_size == entry.file_size:
                    with target.open("rb") as existing, archive.open(entry) as saved:
                        if digest(existing) == digest(saved):
                            continue
                if target.exists():
                    raise FileExistsError(f"Existing result differs: {target}. Use an empty --destination.")
                missing[bundle].append(entry.filename)

    for bundle, entries in missing.items():
        with ZipFile(bundle) as archive:
            for name in entries:
                install_member(archive, name, destination / name)
    return destination / REPORT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=PROJECT,
                        help="Directory in which to restore the outputs/ tree (default: project root)")
    args = parser.parse_args()
    try:
        print(restore(args.destination))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
