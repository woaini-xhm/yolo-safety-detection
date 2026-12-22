"""Generate compact dataset and ablation charts for the report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"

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

COLORS = {"person": "#4B8B3B", "helmet": "#D98A1F", "no-helmet": "#B93636"}


def dataset_chart() -> None:
    stats = json.loads((ROOT / "docs" / "dataset_stats.json").read_text(encoding="utf-8"))
    names = ["person", "helmet", "no-helmet"]
    splits = ["train", "val", "test"]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), dpi=220)
    ax = axes[0]
    width = 0.25
    for index, name in enumerate(names):
        values = [stats["instances"][split][name] for split in splits]
        positions = [i + (index - 1) * width for i in range(len(splits))]
        bars = ax.bar(positions, values, width=width, label=name, color=COLORS[name])
        for bar in bars:
            ax.annotate(
                str(int(bar.get_height())),
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center", va="bottom", fontsize=6.5, xytext=(0, 1),
                textcoords="offset points",
            )
    ax.set_xticks(range(len(splits)), ["训练集", "验证集", "测试集"])
    ax.set_ylabel("标注实例数")
    ax.set_title("(a) 各数据集划分的类别实例数", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)

    ax = axes[1]
    scale = stats["scale"]
    order = ["small", "medium", "large"]
    labels = ["小目标\n<32²", "中目标\n32²~96²", "大目标\n≥96²"]
    values = [scale[key] for key in order]
    colors = ["#C9D8EA", "#6B9AC4", "#254F73"]
    bars = ax.bar(range(len(values)), values, color=colors, width=0.62)
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value}\n({value / sum(values):.1%})",
            (bar.get_x() + bar.get_width() / 2, value),
            ha="center", va="bottom", fontsize=7.2,
        )
    ax.set_xticks(range(len(values)), labels)
    ax.set_ylabel("标注实例数")
    ax.set_title("(b) 目标尺度分布", fontsize=10)
    ax.set_ylim(0, max(values) * 1.28)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)

    fig.tight_layout()
    output = OUT / "dataset_distribution.png"
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    dataset_chart()
