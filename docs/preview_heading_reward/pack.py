"""Bundle the Copilot prompt and selected source files as a portable ZIP."""

import argparse
import hashlib
from pathlib import Path
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = (
    "experiments/scs_transfer/heading.py",
    "experiments/scs_transfer/environment.py",
    "experiments/scs_transfer/run_round13.py",
    "experiments/scs_transfer/train.py",
    "experiments/scs_transfer/evaluate.py",
    "experiments/scs_transfer/from_rest_extension.py",
    "lookahead_learning/prediction.py",
    # Existing profile, state and route APIs used by the implementation.
    "experiments/scs_transfer/round12_followup_train.py",
    "experiments/scs_transfer/round12_heading_calibration.py",
    "experiments/scs_transfer/geometry.py",
    "lookahead_learning/checkpoint.py",
    "lookahead_learning/env.py",
    "lookahead_learning/geometry.py",
    "tests/test_scs_transfer_heading_predicted.py",
    "tests/test_scs_transfer_heading_reward.py",
    "tests/test_scs_transfer_heading_telemetry.py",
    "lookahead_learning/test_prediction.py",
)


def read_file(path: Path) -> bytes:
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Expected a regular file without symlinks: {path}")
    return path.read_bytes()


def create_archive(output: Path) -> None:
    files = {name: read_file(HERE / name) for name in ("README.md", "luna_prompt.txt")}
    for name in SOURCES:
        data = read_file(ROOT / name)
        compile(data, name, "exec")
        files[f"reference/{name}.txt"] = data
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode("utf-8")

    with zipfile.ZipFile(output, "x") as archive:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(f"preview_heading_reward/{name}")
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New ZIP path (no overwrite)")
    args = parser.parse_args()
    try:
        create_archive(args.output)
    except (OSError, ValueError, SyntaxError) as error:
        parser.error(str(error))
    print(args.output)
