"""Plot paired checkpoint trajectories from the fixed-distance comparison report."""

import csv
from pathlib import Path

from .round8_settings import CHECKPOINTS


def draw_checkpoints(destination: Path) -> None:
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import numpy as np

    with (destination / "episodes.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {
            (int(r["route_points"]), r["controller"], r["trial"], r["direction"], int(r["x_timesteps"])): r
            for r in csv.DictReader(stream)
        }
    colors = ["#e9edf0", "#91c2d5", "#147257"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    fonts = set(font_manager.get_font_names())
    family = next((name for name in ("IPAGothic", "Noto Sans CJK JP", "Yu Gothic") if name in fonts), "sans-serif")
    pairs = [(trial, turn) for trial in ("A", "D") for turn in ("X-R", "X-L")]
    with plt.rc_context({"font.family": family, "axes.unicode_minus": False}):
        fig, axes = plt.subplots(2, 2, figsize=(13, 5.9), sharex=True, sharey=True)
        for y, count in enumerate((5, 15)):
            for x, pedal in enumerate(("ppo_ppo", "ppo_speed")):
                ax = axes[y, x]
                grid = np.zeros((len(pairs), len(CHECKPOINTS)), dtype=int)
                for i, (trial, turn) in enumerate(pairs):
                    for j, step in enumerate(CHECKPOINTS):
                        row = rows[count, pedal, trial, turn, step]
                        entered = row["turn_entered"].lower() == "true"
                        passed = row["turn_passed_in_target_lane"].lower() == "true"
                        grid[i, j] = int(entered) + int(passed)
                        if row["first_departure_outer"].lower() == "true":
                            ax.plot(j, i, "o", color="#74300c", markersize=3.3)
                ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
                ax.set_xticks(range(len(CHECKPOINTS)), [*range(1, len(CHECKPOINTS)), "最終"])
                ax.set_yticks(range(len(pairs)), ["A 右折", "A 左折", "D 右折", "D 左折"])
                ax.set_xticks(np.arange(len(CHECKPOINTS)) - 0.5, minor=True)
                ax.set_yticks(np.arange(len(pairs)) - 0.5, minor=True)
                ax.grid(which="minor", linewidth=1.4, color="white")
                ax.axvline(len(CHECKPOINTS) - 1.5, lw=1.7, color="#293842")
                ax.tick_params(which="both", length=0, labelsize=9, pad=4)
                ax.spines[:].set_visible(False)
                label = "通常PPO" if x == 0 else "PPO操舵・30 m手前から目標速度ペダル"
                ax.set_title(f"固定{count}点　{label}", loc="left", fontsize=12)
        legends = [Patch(facecolor=color, label=label) for color, label in zip(
            colors, ["入口未達", "入口到達・車線維持通過未達", "指定車線を維持して出口通過"], strict=True,
        )]
        legends.append(Line2D([], [], marker="o", ls="", color="#74300c", markersize=5, label="最初の車線逸脱が外側"))
        fig.legend(handles=legends, loc="lower center", ncol=4, frameon=False)
        fig.supxlabel("学習ロールアウト（各32,768ステップ、最終は622,592ステップ）", y=0.10, fontsize=11)
        fig.subplots_adjust(left=0.07, right=0.984, top=0.91, bottom=0.23, hspace=0.46, wspace=0.07)
        fig.savefig(destination / "checkpoints.png", dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
