"""Build the eight-scene LPPO handoff from an explicit list of local sources."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = "8932ec0e4b5c677b2adce3c3af5c5ad7246c398b"
SOURCES = (
    "experiments/scs_transfer/lppo_scenes.py",
    "experiments/scs_transfer/lppo_author.py",
    "experiments/scs_transfer/run_lppo_author.py",
    "experiments/scs_transfer/lppo_metrics.py",
    "experiments/scs_transfer/static_pedestrian.py",
    "experiments/scs_transfer/geometry.py",
    "experiments/scs_transfer/round11_followup1_metrics.py",
    "experiments/scs_transfer/safety_cost.py",
    "lead_vehicle_env.py",
    "tests/test_lppo_scenes.py",
    "tests/test_lppo_author.py",
    "tests/test_evaluate_lppo.py",
)
INTEGRATIONS = ("evaluate.py", "evaluation_results.py", "evaluation_visualization.py")


def read_file(path: Path) -> bytes:
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Expected a regular file without symlinks: {path}")
    return path.read_bytes()


def create_archive(output: Path, *, company_a: bool = False) -> None:
    # Keep the README link stable and include just one request per handoff.
    prompt = "company_A.txt" if company_a else "lppo_copilot_prompt.txt"
    files = {
        "README.md": read_file(HERE / "README.md"),
        "lppo_copilot_prompt.txt": read_file(HERE / prompt),
    }
    for name in SOURCES:
        source = read_file(ROOT / name)
        if name == "experiments/scs_transfer/geometry.py":
            # Export only route measurement. Map export/plotting has other dependencies.
            source = source[:source.index(b"\ndef _lane_record(")]
        compile(source, name, "exec")
        files[f"reference/{name}.txt"] = source

    # Use a fixed base even after committing the implementation. Never ship a
    # replacement for the recipient's evaluation loop or recording subsystem.
    for name in INTEGRATIONS:
        compile(read_file(ROOT / name), name, "exec")
        patch = subprocess.check_output(
            ["git", "diff", "--no-ext-diff", "--no-textconv", "--no-color", BASE, "--", name],
            cwd=ROOT,
        )
        if not patch or (name == "evaluate.py" and b"--lppo-scene" not in patch):
            raise ValueError(f"Missing LPPO integration changes in {name}")
        files[f"reference/{name}.patch.txt"] = patch

    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode("utf-8")
    with zipfile.ZipFile(output, "x") as archive:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(f"lppo_eight/{name}")
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New ZIP path (no overwrite)")
    parser.add_argument("--company-a", action="store_true", help="Include the request for six group A training runs")
    args = parser.parse_args()
    try:
        create_archive(args.output, company_a=args.company_a)
    except (OSError, ValueError, SyntaxError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(args.output)
