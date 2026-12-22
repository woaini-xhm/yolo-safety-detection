"""Plot loss, Precision/Recall and mAP curves from an Ultralytics results.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="runs/detect/helmet_yolov8s_cbam/results.csv")
    parser.add_argument("--output", default="docs/images/training_curves.png")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    df.columns = [column.strip() for column in df.columns]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2), dpi=200)
    epochs = df["epoch"] if "epoch" in df else range(1, len(df) + 1)

    axes[0, 0].plot(epochs, df["train/box_loss"], label="Box Loss")
    axes[0, 0].plot(epochs, df["train/cls_loss"], label="Cls Loss")
    axes[0, 0].plot(epochs, df["train/dfl_loss"], label="DFL Loss")
    axes[0, 0].set_title("训练损失")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].legend(frameon=False, fontsize=8)

    axes[0, 1].plot(epochs, df["metrics/precision(B)"], label="Precision")
    axes[0, 1].plot(epochs, df["metrics/recall(B)"], label="Recall")
    axes[0, 1].set_title("Precision / Recall")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylim(0, 1.02)
    axes[0, 1].grid(alpha=0.3)
    axes[0, 1].legend(frameon=False, fontsize=8)

    axes[1, 0].plot(epochs, df["metrics/mAP50(B)"], label="mAP@0.5")
    axes[1, 0].plot(epochs, df["metrics/mAP50-95(B)"], label="mAP@0.5:0.95")
    axes[1, 0].set_title("mAP 曲线")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylim(0, 1.02)
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend(frameon=False, fontsize=8)

    axes[1, 1].plot(epochs, df["val/box_loss"], label="Val Box Loss")
    axes[1, 1].plot(epochs, df["val/cls_loss"], label="Val Cls Loss")
    axes[1, 1].plot(epochs, df["val/dfl_loss"], label="Val DFL Loss")
    axes[1, 1].set_title("验证损失")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
