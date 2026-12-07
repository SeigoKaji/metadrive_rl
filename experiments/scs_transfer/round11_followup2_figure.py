"""Show each paired checkpoint's approach, entrance and lane-maintained exit."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .round8_settings import CHECKPOINTS
from .run_round11_followup2 import CONTROL_ROOTS


def draw_checkpoints(root: Path) -> None:
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    with (root / "episodes.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {(r["condition"], r["side"], r["trial"], r["direction"], int(r["timesteps"])): r
                for r in csv.DictReader(stream)}
    row_keys = [(trial, direction) for trial in ("A", "D") for direction in ("X-R", "X-L")]
    stages = ("reached_10m", "turn_entered", "turn_passed", "turn_passed_in_target_lane")
    colors = ("#eef1f3", "#c4accb", "#7cb9cf", "#368ba0", "#148254")
    fonts = set(font_manager.get_font_names())
    font = next((f for f in ("IPAGothic", "Noto Sans CJK JP", "Yu Gothic") if f in fonts), None)
    if font:
        titles = ("目標速度の入力なし", "目標速度の入力あり")
        turns = ("A 右折", "A 左折", "D 右折", "D 左折")
        legend = ("10 m手前未達", "10 m手前到達", "入口到達", "物理出口通過", "指定車線維持で出口通過")
        onset, xaxis = "入口前に最初の実減速", "学習ロールアウト（1回＝32,768遷移、19回目＝最終方策）"
    else:
        titles = ("Without target speed", "With target speed")
        turns = ("A right", "A left", "D right", "D left")
        legend = ("Short of 10 m", "Reached 10 m", "Entered turn", "Exited turn", "Exited in target lane")
        onset, xaxis = "First slowdown before entry", "Training rollout (32,768 transitions each; 19 = final)"
    with plt.rc_context({"font.family": font or "DejaVu Sans", "axes.unicode_minus": False}):
        fig, axes = plt.subplots(3, 2, figsize=(12.8, 6.6), sharex=True, sharey=True)
        for i, condition in enumerate(CONTROL_ROOTS):
            for j, side in enumerate(("control", "target_speed")):
                ax = axes[i, j]
                grid = np.zeros((len(row_keys), len(CHECKPOINTS)), dtype=int)
                for y, (trial, direction) in enumerate(row_keys):
                    for x, step in enumerate(CHECKPOINTS):
                        row = rows[condition, side, trial, direction, step]
                        grid[y, x] = max((n for n, k in enumerate(stages, 1) if row[k] == "True"), default=0)
                        if row["approach_deceleration"] == "True":
                            ax.plot(x, y, ".", color="#162b36", markersize=5)
                ax.imshow(grid, cmap=ListedColormap(colors), vmin=0, vmax=4, aspect="auto", interpolation="nearest")
                ax.set_xticks(range(19), range(1, 20))
                ax.set_yticks(range(4), turns)
                ax.set_xticks(np.arange(19) - .5, minor=True)
                ax.set_yticks(np.arange(4) - .5, minor=True)
                ax.grid(which="minor", color="white", linewidth=1.3)
                ax.tick_params(which="both", length=0, labelsize=9, pad=4)
                ax.axvline(17.5, color="#344652", lw=1.4)
                ax.spines[:].set_visible(False)
                if j == 0:
                    ax.set_title(condition, loc="left", fontsize=11, pad=6)
                if i == 0:
                    ax.text(.5, 1.48, titles[j], ha="center", va="bottom", fontsize=15, transform=ax.transAxes)
        handles = [Patch(facecolor=c, label=label) for c, label in zip(colors, legend, strict=True)]
        handles.append(Line2D([], [], marker=".", ls="", color="#162b36", label=onset))
        fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9)
        fig.supxlabel(xaxis, y=.082, fontsize=11)
        fig.subplots_adjust(top=.855, bottom=.19, left=.07, right=.985, wspace=.055, hspace=.5)
        fig.savefig(root / "checkpoints.png", dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
