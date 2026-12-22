"""Draw the head-region spatial association rule used by the system."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

for candidate in [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]:
    if Path(candidate).exists():
        font_manager.fontManager.addfont(candidate)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=candidate).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

GREEN = "#3F7F38"
RED = "#B63434"
AMBER = "#C48614"
ORANGE = "#D98A1F"
YELLOW = "#E3B505"


def panel(ax, title, status, color, has_helmet, has_no_helmet):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.set_title(title, fontsize=11, color="#17324D", pad=8, fontweight="bold")

    # Person box
    ax.add_patch(Rectangle((24, 8), 48, 86, fill=False, edgecolor=color, linewidth=2.2))
    ax.text(25, 6, "person", color=color, fontsize=8.5, va="top")

    # Head ROI = top 30% (with margins omitted in the schematic)
    ax.add_patch(
        Rectangle((24, 68), 48, 26, fill=False, edgecolor=YELLOW,
                  linewidth=1.6, linestyle="--")
    )
    ax.text(25, 96, "头部候选区", color=YELLOW, fontsize=7.5, va="bottom")

    if has_helmet:
        ax.add_patch(Rectangle((34, 73), 28, 20, fill=False, edgecolor=ORANGE, linewidth=1.8))
        ax.text(35, 76, "helmet", color=ORANGE, fontsize=7.5)
    if has_no_helmet:
        ax.add_patch(Rectangle((32, 70), 32, 24, fill=False, edgecolor=RED, linewidth=1.8))
        ax.text(33, 73, "no-helmet", color=RED, fontsize=7.5)

    ax.text(50, -2, status, ha="center", va="top", color=color, fontsize=10, fontweight="bold")


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.25), dpi=220)
    panel(axes[0], "① 匹配到安全帽", "safe", GREEN, True, False)
    panel(axes[1], "② 匹配到未戴帽头部", "violation", RED, False, True)
    panel(axes[2], "③ 两类框均未匹配", "unknown", AMBER, False, False)

    # Legend and rule note.
    fig.text(
        0.5, 0.015,
        "匹配得分 = 0.65×IoU + 0.35×包含率；超过阈值后按得分做一对一贪心匹配",
        ha="center", fontsize=8.0, color="#444444",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    output = Path("docs/images/matching_rule.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
