"""Plot position-aligned measured speeds for the paired PPO steering interventions."""

from __future__ import annotations

import gzip
import io
from itertools import groupby
import json
import math


def draw_speed_profiles(out, results):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from .run_round11_followup1 import _preserve

    japanese_fonts = ["IPAGothic", "Noto Sans CJK JP", "Yu Gothic", "Meiryo"]
    available = set(font_manager.get_font_names())
    font = next((family for family in japanese_fonts if family in available), None)
    if font is None:
        labels = ("Right turn", "Left turn", "PPO pedal", "Speed control", "Actual speed",
                  "Roach target", "First departure", "Speed (km/h)", "Distance from turn entrance (m)")
    else:
        labels = ("右折", "左折", "PPO ペダル", "目標速度ペダル", "実速", "Roach 目標",
                  "最初の指定車線逸脱", "速度 (km/h)", "カーブ入口からの経路距離 (m)　　負値は入口手前")
    styles = {"font.family": font} if font else {}
    with plt.rc_context(styles):
        fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.8), sharey=True)
        colors = ("#285381", "#00846d")
        targets = {}
        max_speed = 0.0
        for result in results:
            source = result["source"]
            i = 0 if source["direction"] == "X-R" else 1
            episodes = {e["controller"]: e for e in result["episodes"]}
            with gzip.open(out / "cases" / source["key"] / "steps.jsonl.gz", "rt") as stream:
                for ctrl, lines in groupby(map(json.loads, stream), key=lambda r: r["controller"]):
                    if ctrl not in ("ppo_ppo", "ppo_speed"):
                        continue
                    j = int(ctrl == "ppo_speed")
                    ep = episodes[ctrl]
                    start = source["branch_step"]
                    entry = ep["entry"]["step"] if ep["entry"] else None
                    xs, ys = [], []
                    goal = targets.setdefault((i, j), {})
                    for row in lines:
                        if row["step"] < start:
                            continue
                        if entry is not None and row["step"] > entry and not row["turn_footprint"]:
                            break
                        x = row["route_s_m"] - row["turn_start_s_m"]
                        xs.append(x)
                        ys.append(row["speed_kmh"])
                        max_speed = max(max_speed, ys[-1])
                        goal[x] = row["target_speed_kmh"]
                        dep = ep["first_lane_departure"]
                        if dep and row["step"] == dep["step"]:
                            axes[i, j].plot(x, ys[-1], "x", color="#982f21", ms=5, zorder=4)
                    axes[i, j].plot(xs, ys, color=colors[j], alpha=.43, lw=1.05)
        for (i, j), goal in targets.items():
            ax = axes[i, j]
            x = sorted(goal)
            ax.plot(x, [goal[pos] for pos in x], "--", lw=1.8, color="#25282a")
            ax.axvline(0, color="#50565b", lw=.8)
            ax.set_title(f"{labels[i]}  /  {labels[2 + j]}", loc="left")
            right_edge = max(max(samples) for (direction, _), samples in targets.items() if direction == i)
            ax.set(xlim=(-30.5, right_edge + 1), ylim=(0, max(60, 5 * math.ceil(max_speed / 5))))
            ax.grid(axis="y", color="#dedede", linewidth=.65)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            if j == 0:
                ax.set_ylabel(labels[7])
        handles = [Line2D([], [], color=colors[0], label=labels[4] + " · " + labels[2]),
                   Line2D([], [], color=colors[1], label=labels[4] + " · " + labels[3]),
                   Line2D([], [], color="#25282a", linestyle="--", label=labels[5]),
                   Line2D([], [], color="#982f21", marker="x", linestyle="none", label=labels[6])]
        fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=10)
        fig.supxlabel(labels[8], y=.035, fontsize=11)
        fig.tight_layout(rect=(.02, .07, .99, .93))
        with io.BytesIO() as image:
            fig.savefig(image, format="png", dpi=150, bbox_inches="tight")
            _preserve(out / "speed_profiles.png", image.getvalue())
        plt.close(fig)
