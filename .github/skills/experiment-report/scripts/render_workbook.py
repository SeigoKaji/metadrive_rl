"""Render the workbook's printable pages without opening the original in Calc."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def _run(directory, *command):
    if not shutil.which(command[0]):
        raise FileNotFoundError(f"Required executable not on PATH: {command[0]}")
    result = subprocess.run(
        command, cwd=directory, stdin=subprocess.DEVNULL, capture_output=True,
        text=True, errors="replace", timeout=180,
        env={**os.environ, "LC_ALL": "C"} if command[0] == "pdfinfo" else None,
    )
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed: {result.stderr or result.stdout}")
    return result.stdout


def render(source, output):
    """Publish a new directory of PNGs only after all PDF pages are accounted for."""
    from PIL import Image

    if source.suffix.lower() != ".xlsx" or not source.is_file():
        raise ValueError(f"Expected an existing .xlsx file: {source}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new preview directory: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent.resolve()) as directory:
        work = Path(directory)
        book = work / source.name  # Preserve filename fields in print headers.
        shutil.copyfile(source, book)
        log = _run(
            work, shutil.which("soffice") or "libreoffice",
            f"-env:UserInstallation={(work / 'profile').as_uri()}",
            "--headless", "--convert-to", "pdf:calc_pdf_Export", "--outdir", ".", str(book),
        )
        pdf = book.with_suffix(".pdf")
        if not pdf.is_file() or not pdf.stat().st_size:
            raise RuntimeError(f"LibreOffice did not produce a PDF. {log}")
        # Use simple relative names even on systems with legacy command-line encodings.
        if pdf != work / "print.pdf":
            pdf.rename(work / "print.pdf")
        info = _run(work, "pdfinfo", "print.pdf")
        match = re.search(r"^Pages:\s*(\d+)\s*$", info, re.MULTILINE)
        if not match or not int(match[1]):
            raise RuntimeError("No printable PDF pages found.")
        count = int(match[1])

        pages = work / "pages"
        pages.mkdir()
        _run(work, "pdftoppm", "-png", "-r", "150", "print.pdf", "pages/page")
        images = list(pages.glob("page-*.png"))
        numbers = sorted(int(image.stem[5:]) for image in images)
        if numbers != list(range(1, count + 1)):
            raise RuntimeError(f"Expected {count} pages, got {numbers}.")
        for image in images:
            with Image.open(image, formats=["PNG"]) as page:
                page.verify()
        pages.rename(output)
        return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path, help="new directory for page-*.png")
    args = parser.parse_args()
    try:
        total = render(args.workbook, args.output)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, ImportError) as exc:
        parser.exit(1, f"Preview failed: {exc}\n")
    print(f"{total} printable pages in {args.output}. Inspect each PNG for clipping.")
