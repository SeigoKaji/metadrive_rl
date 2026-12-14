"""Inspect one pass through a GIF. Playback time is not experiment time."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont


def select_frames(count, limit, frames):
    if frames is not None:
        if min(frames) < 0 or max(frames) >= count:
            raise ValueError(f"Frame numbers must be in 0..{count - 1}.")
        return sorted(set(frames))
    if limit < 2:
        raise ValueError("--limit must be at least 2 to include both ends.")
    if count <= limit:
        return list(range(count))
    return [round(i * (count - 1) / (limit - 1)) for i in range(limit)]


def save_frames(gif, indices, folder):
    cols = min(3, len(indices))
    rows = (len(indices) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 336, rows * 240), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=17)
    except TypeError:  # Pillow before 10.1
        font = ImageFont.load_default()

    positions = {frame: i for i, frame in enumerate(indices)}
    elapsed = 0
    with (folder / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "elapsed_ms", "duration_ms", "width", "height", "png"])
        # Seek in order so partial frame updates are composited and skipped delays count.
        for frame in range(indices[-1] + 1):
            gif.seek(frame)
            duration = gif.info.get("duration") or None
            if frame in positions:
                name = f"frame-{frame}.png"
                image = gif.convert("RGBA")
                image.save(folder / name)
                writer.writerow([frame, elapsed, duration, *image.size, name])

                row, col = divmod(positions[frame], cols)
                x, y = col * 336, row * 240
                stamp = f"{elapsed} ms" if elapsed is not None else "?"
                draw.text((x + 8, y + 6), f"#{frame}    {stamp}", fill="black", font=font)
                image.thumbnail((320, 200))
                sheet.paste(image, (x + (336 - image.width) // 2, y + 32), image)
            elapsed = None if elapsed is None or duration is None else elapsed + duration
    sheet.save(folder / "sheet.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gif", type=Path)
    parser.add_argument("output", type=Path, help="new directory for sheet.png, frames.csv and PNGs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, default=12, help="maximum sample count (default 12)")
    mode.add_argument("--frames", type=int, nargs="+", help="specific zero-based frame numbers")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Choose a new output directory: {args.output}")
    try:
        with Image.open(args.gif, formats=["GIF"]) as gif:
            count = gif.n_frames
            indices = select_frames(count, args.limit, args.frames)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.output.parent.resolve()) as temp:
                folder = Path(temp) / "frames"
                folder.mkdir()
                save_frames(gif, indices, folder)
                folder.rename(args.output)
    except (OSError, ValueError, EOFError) as exc:
        parser.exit(1, f"Cannot inspect {args.gif}: {exc}\n")
    print(f"{args.gif}: {len(indices)}/{count} frames in {args.output} (GIF playback ms)")


if __name__ == "__main__":
    main()
