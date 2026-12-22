"""Generate the conceptual figures used in the report.

These diagrams are not screenshots of the GUI; they are clean redraws based on
the implementation and the public YOLOv8/CBAM architecture. All labels are in
Chinese and use a Windows CJK font when available.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

# Prefer a real Chinese font; fall back silently on non-Windows machines.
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

NAVY = "#17324D"
BLUE = "#2F6B9A"
LIGHT_BLUE = "#DCEAF7"
TEAL = "#287D78"
LIGHT_TEAL = "#D7EFEC"
ORANGE = "#C56A2C"
LIGHT_ORANGE = "#FBE8D8"
GREEN = "#4B7A3F"
LIGHT_GREEN = "#E1F0DB"
RED = "#A83232"
LIGHT_RED = "#F7DDDD"
GRAY = "#5F6B7A"
LIGHT_GRAY = "#EEF1F5"


def setup_axes(width: float, height: float):
    fig, ax = plt.subplots(figsize=(width, height), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


def box(ax, x, y, w, h, text, fc, ec, fs=10, tc="#1F2937", bold=False):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.25,rounding_size=1.2",
        linewidth=1.2,
        facecolor=fc,
        edgecolor=ec,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=tc,
        fontweight="bold" if bold else "normal",
        linespacing=1.35,
    )
    return patch


def arrow(ax, start, end, color=GRAY, width=1.5, style="-|>", rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=16,
            linewidth=width,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=2,
            shrinkB=2,
        )
    )


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def architecture() -> None:
    fig, ax = setup_axes(7.4, 4.4)
    ax.text(50, 96, "安全帽佩戴检测系统总体架构", ha="center", va="center", fontsize=14, color=NAVY, fontweight="bold")

    bands = [
        (77, 12, "交互层", "Gradio Web 界面", LIGHT_BLUE, BLUE,
         ["图片上传", "摄像头采集", "视频处理", "违规日志"]),
        (58, 12, "业务层", "规则与结果", LIGHT_ORANGE, ORANGE,
         ["头部区域估计", "空间关联匹配", "状态可视化", "文字告警/CSV"]),
        (39, 12, "算法层", "检测模型", LIGHT_TEAL, TEAL,
         ["YOLOv8s Backbone", "CBAM@P3/P4/P5", "PAN-FPN Neck", "Decoupled Head"]),
        (20, 12, "数据层", "数据与训练", LIGHT_GRAY, GRAY,
         ["1088 张图像", "person / helmet", "no-helmet", "Mosaic 等增强"]),
    ]
    for y, h, label, subtitle, fill, edge, items in bands:
        ax.add_patch(
            FancyBboxPatch((3, y), 94, h, boxstyle="round,pad=0.3,rounding_size=1.4",
                           facecolor="white", edgecolor=edge, linewidth=1.0, linestyle="--")
        )
        ax.text(6.2, y + h - 3.3, label, fontsize=10, color=edge, fontweight="bold")
        ax.text(6.2, y + 2.4, subtitle, fontsize=7.4, color=GRAY)
        for index, item in enumerate(items):
            box(ax, 27 + index * 17.2, y + 2.4, 14.6, 6.5, item, fill, edge, fs=7.6)

    for y in [77, 58, 39]:
        arrow(ax, (50, y - 1.6), (50, y - 12.0), color="#71809A", width=1.8)
        ax.text(52, y - 7.3, "数据流", fontsize=8, color=GRAY)

    save(fig, "architecture.png")


def yolov8_structure() -> None:
    fig, ax = setup_axes(7.6, 5.2)
    ax.text(50, 96, "YOLOv8s-CBAM 网络结构示意", ha="center", va="center", fontsize=14, color=NAVY, fontweight="bold")

    # Three columns.
    columns = [
        (3, 26, "Backbone", "CSPDarknet + C2f + SPPF", TEAL, LIGHT_TEAL),
        (36, 24, "Neck", "PAN-FPN 多尺度融合", GREEN, LIGHT_GREEN),
        (65, 30, "Head", "解耦检测头 / Anchor-free", ORANGE, LIGHT_ORANGE),
    ]
    for x, w, title, subtitle, edge, fill in columns:
        ax.add_patch(
            FancyBboxPatch((x, 13), w, 69, boxstyle="round,pad=0.4,rounding_size=1.5",
                           facecolor="white", edgecolor=edge, linewidth=1.1)
        )
        ax.text(x + w / 2, 78.5, title, ha="center", fontsize=10, color=edge, fontweight="bold")
        ax.text(x + w / 2, 75, subtitle, ha="center", fontsize=6.4, color=GRAY)

    # Backbone boxes.
    backbone = [
        ("Input\n640×640×3", 66),
        ("Conv ×2\nP1/P2", 57),
        ("C2f\nP3/8", 48),
        ("CBAM\n通道+空间", 39),
        ("C2f\nP4/16", 30),
        ("CBAM\n通道+空间", 21),
        ("C2f + SPPF\nP5/32", 12),
    ]
    for i, (label, y) in enumerate(backbone):
        box(ax, 5, y, 19, 6.2, label, LIGHT_TEAL if "CBAM" not in label else LIGHT_ORANGE,
            ORANGE if "CBAM" in label else TEAL, fs=6.8, bold=("CBAM" in label))
        if i < len(backbone) - 1:
            arrow(ax, (14.5, y), (14.5, y - 2.9), color=TEAL)

    # Neck boxes.
    neck = [
        ("上采样 + Concat\nwith P4", 65),
        ("C2f → P3/8", 55),
        ("上采样 + Concat\nwith P3", 45),
        ("C2f → P4/16", 35),
        ("下采样 + Concat\nwith P5", 25),
        ("C2f → P5/32", 15),
    ]
    for label, y in neck:
        box(ax, 38, y, 20, 6.2, label, LIGHT_GREEN, GREEN, fs=6.8)
    # One clean panel-to-panel arrow is clearer than six crossing arrows.
    arrow(ax, (29, 45), (38, 45), color=TEAL, width=1.8)
    arrow(ax, (58, 45), (68, 45), color=GREEN, width=1.8)

    # Head and three scales.
    for label, y, color in [
        ("Detect 小目标\nP3 特征", 62, "#E4F2FB"),
        ("Detect 中目标\nP4 特征", 41, "#EAF5E3"),
        ("Detect 大目标\nP5 特征", 20, "#FCEBDD"),
    ]:
        box(ax, 68, y, 24, 11, label, color, ORANGE, fs=7.6)

    # Legend for CBAM.
    box(ax, 67, 3.0, 28, 7.0,
        "CBAM 位置：Backbone 的 P3、P4、P5\n融合前强化通道与空间响应",
        LIGHT_ORANGE, ORANGE, fs=6.8)
    save(fig, "yolov8-structure.png")


def cbam() -> None:
    fig, ax = setup_axes(7.2, 3.2)
    ax.text(50, 94, "CBAM 注意力模块结构", ha="center", va="center", fontsize=14, color=NAVY, fontweight="bold")

    box(ax, 2, 38, 12, 18, "输入特征\n$F \\in R^{C×H×W}$", LIGHT_GRAY, GRAY, fs=7.8)
    box(ax, 20, 38, 22, 18, "通道注意力\nAvgPool / MaxPool\n共享 MLP → Sigmoid", LIGHT_BLUE, BLUE, fs=7.4)
    box(ax, 48, 38, 14, 18, "逐通道相乘\n$F' = M_c(F) \\otimes F$", LIGHT_BLUE, BLUE, fs=7.4)
    box(ax, 68, 38, 28, 18, "空间注意力\n通道均值/最大值拼接\n7×7 Conv → Sigmoid", LIGHT_TEAL, TEAL, fs=7.2)
    box(ax, 75, 6, 14, 13, "输出特征\n$F''$", LIGHT_GRAY, GRAY, fs=7.8)

    arrow(ax, (14, 47), (20, 47), color=GRAY)
    arrow(ax, (42, 47), (48, 47), color=GRAY)
    arrow(ax, (62, 47), (68, 47), color=GRAY)
    arrow(ax, (82, 38), (82, 19), color=TEAL)

    # Equation box.
    box(ax, 15, 4.0, 53, 8.0,
        "串联结构：先通道、后空间；两路均使用 Sigmoid 生成 [0,1] 权重，不改变特征图尺寸",
        "#F7F9FC", "#C7D0DC", fs=6.5)
    save(fig, "cbam.png")


if __name__ == "__main__":
    architecture()
    yolov8_structure()
    cbam()
    print(f"Saved diagrams to {OUT}")
