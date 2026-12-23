"""Gradio web interface for the safety helmet detection system."""

from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.draw import draw_results  # noqa: E402
from utils.pipeline import (  # noqa: E402
    DEFAULT_WEIGHTS,
    analyze_frame,
    append_incident_log,
    load_model,
    process_video,
    report_text,
)
from utils.violation import summarize_results  # noqa: E402

MODEL = None
MODEL_PATH = os.environ.get("HELMET_WEIGHTS", str(DEFAULT_WEIGHTS))
DEVICE = os.environ.get("HELMET_DEVICE", "0")


def get_model():
    global MODEL
    if MODEL is None:
        MODEL = load_model(MODEL_PATH, device=DEVICE)
    return MODEL


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise gr.Error("请先上传图片或拍摄一张照片。")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def detect_image(image):
    """Handle one RGB image from Gradio and return BGR->RGB output plus text."""

    frame = _to_bgr(image)
    try:
        model = get_model()
    except Exception as exc:  # keep the UI usable even before training
        raise gr.Error(str(exc)) from exc
    results, elapsed = analyze_frame(model, frame, conf=0.35, imgsz=640)
    annotated = draw_results(frame, results, fps=1.0 / max(elapsed, 1e-6))
    append_incident_log(results, "web/image")
    text, alerts = report_text(results)
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), text + "\n\n" + "\n".join(alerts)


def detect_video(video, progress=gr.Progress()):
    if not video:
        raise gr.Error("请先上传视频。")
    try:
        model = get_model()
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    output = ROOT / "runs" / "webapp" / f"result_{uuid.uuid4().hex[:8]}.mp4"
    summary = process_video(
        model,
        video,
        output,
        conf=0.35,
        imgsz=640,
        progress=lambda value, desc: progress(value, desc=desc),
    )
    info = (
        f"处理完成：{summary['frames']} 帧，平均 {summary['fps']:.1f} FPS。\n"
        f"含违规帧：{summary['frames_with_violation']}，单帧最多违规人数："
        f"{summary['max_violation_per_frame']}。"
    )
    return str(output), info


def refresh_log():
    path = ROOT / "logs" / "incidents.csv"
    if not path.exists():
        return []
    import csv

    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return []
    # The first row is the CSV header; the Dataframe supplies its own headers.
    return rows[1:][-30:]


CSS = """
.hero {text-align:center; padding: 18px 12px 4px 12px;}
.hero h1 {font-size: 30px; margin-bottom: 4px;}
.hero p {color: #555; margin-top: 2px;}
footer {display:none !important;}
"""

with gr.Blocks(title="智能安全帽佩戴检测系统") as demo:
    gr.HTML(
        """
        <div class="hero">
          <h1>🪖 基于改进 YOLOv8 的安全帽佩戴检测系统</h1>
          <p>YOLOv8s + CBAM 注意力机制 · 头部区域空间关联匹配 · 图片 / 视频 / 摄像头</p>
        </div>
        """
    )

    with gr.Tab("图片 / 摄像头检测"):
        with gr.Row():
            input_image = gr.Image(
                type="numpy",
                label="输入图片或摄像头画面",
                sources=["upload", "webcam"],
            )
            output_image = gr.Image(type="numpy", label="检测与违规判定结果")
        detect_button = gr.Button("开始检测", variant="primary", size="lg")
        report_box = gr.Textbox(label="检测报告与告警", lines=7)
        detect_button.click(
            detect_image, inputs=input_image, outputs=[output_image, report_box]
        )

    with gr.Tab("视频检测"):
        with gr.Row():
            input_video = gr.Video(label="输入视频")
            output_video = gr.Video(label="标注后的视频")
        video_button = gr.Button("开始处理视频", variant="primary", size="lg")
        video_info = gr.Textbox(label="处理摘要", lines=3)
        video_button.click(
            detect_video, inputs=input_video, outputs=[output_video, video_info]
        )

    with gr.Tab("违规日志"):
        gr.Markdown("以下为最近 30 条存在违规的检测记录，保存在 `logs/incidents.csv`。")
        log_table = gr.Dataframe(
            headers=["时间", "来源", "人数", "安全", "违规", "待确认", "违规编号"],
            interactive=False,
            wrap=True,
        )
        refresh_button = gr.Button("刷新日志")
        refresh_button.click(refresh_log, outputs=log_table)
        demo.load(refresh_log, outputs=log_table)

    with gr.Tab("关于系统"):
        gr.Markdown(
            f"""
### 方法概览

1. **检测**：YOLOv8s 对 `person / helmet / no-helmet` 三类目标进行检测；
2. **注意力**：在 P3、P4、P5 特征层加入 CBAM，串联通道注意力与空间注意力；
3. **违规判定**：取每个人框上方的头部候选区，与安全帽/未戴帽头部框做一对一
   空间关联，匹配成功才判为安全或违规，无法匹配判为待确认；
4. **交互**：Gradio 提供图片、摄像头、视频、违规日志四个入口。

当前权重：`{Path(MODEL_PATH).name}`；运行设备：`{DEVICE}`。
        """
        )

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("PORT", "7860")),
        share=False,
        inbrowser=False,
        theme=gr.themes.Soft(),
        css=CSS,
    )
