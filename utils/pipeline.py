"""Shared inference pipeline for the CLI, Gradio app and report figures."""

from __future__ import annotations

import csv
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import cv2
import numpy as np
from ultralytics import YOLO

from models.cbam import register_cbam
from utils.violation import judge_violation, summarize_results

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "runs" / "detect" / "helmet_yolov8s_cbam" / "weights" / "best.pt"
# When a user downloads the release weights instead of running training, the
# weights are placed in the repository-level weights/ directory. Keep the app
# usable without requiring the full runs/ tree.
_FALLBACK_WEIGHTS = ROOT / "weights" / "helmet_yolov8s_cbam_best.pt"
if not DEFAULT_WEIGHTS.exists() and _FALLBACK_WEIGHTS.exists():
    DEFAULT_WEIGHTS = _FALLBACK_WEIGHTS


def load_model(weights: str | Path, device: str = "0") -> YOLO:
    """Load a checkpoint, registering CBAM first for custom checkpoints."""

    register_cbam()
    weights = Path(weights)
    if not weights.exists():
        raise FileNotFoundError(
            f"模型权重不存在：{weights}\n请先按 README 完成训练，或使用 scripts/predict.py --weights 指定权重。"
        )
    model = YOLO(str(weights))
    # Ultralytics accepts "0" for the first CUDA device and "cpu" for CPU.
    import torch

    if device != "cpu" and torch.cuda.is_available():
        folder = f"cuda:{device}" if str(device).isdigit() else "cuda:0"
        model.to(folder)
    else:
        model.to("cpu")
    return model


def infer_boxes(
    model: YOLO,
    image: np.ndarray,
    conf: float = 0.35,
    imgsz: int = 640,
    iou: float = 0.5,
) -> list[dict[str, Any]]:
    """Run YOLO and convert the result to the detector-agnostic box format."""

    result = model.predict(image, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
    boxes: list[dict[str, Any]] = []
    for box in result.boxes:
        boxes.append(
            {
                "cls": int(box.cls[0]),
                "xyxy": [float(value) for value in box.xyxy[0].tolist()],
                "conf": float(box.conf[0]),
            }
        )
    return boxes


def analyze_frame(
    model: YOLO,
    frame: np.ndarray,
    conf: float = 0.35,
    imgsz: int = 640,
    head_ratio: float = 0.30,
    match_thresh: float = 0.30,
) -> tuple[list[dict[str, Any]], float]:
    """Return person decisions and inference time for one BGR frame."""

    started = time.perf_counter()
    boxes = infer_boxes(model, frame, conf=conf, imgsz=imgsz)
    results = judge_violation(
        boxes,
        model.names,
        head_ratio=head_ratio,
        iou_thresh=match_thresh,
    )
    elapsed = time.perf_counter() - started
    return results, elapsed


def report_text(results: Sequence[dict[str, Any]]) -> tuple[str, list[str]]:
    """Build a Chinese report and one alert line per violation."""

    counts = summarize_results(results)
    lines = [
        f"共检测到人员 {counts['persons']} 人。",
        f"已正确佩戴安全帽：{counts['safe']} 人。",
        f"未佩戴安全帽（违规）：{counts['violation']} 人。",
        f"遮挡或漏检（待确认）：{counts['unknown']} 人。",
    ]
    alerts = [
        f"违规告警：人员 P{item['person_id']} 未匹配到有效安全帽，置信度 {item['person_conf']:.2f}。"
        for item in results
        if item["status"] == "violation"
    ]
    if not alerts:
        alerts.append("当前画面未发现明确违规，仅供参考，请结合现场情况复核。")
    return "\n".join(lines), alerts


def append_incident_log(
    results: Sequence[dict[str, Any]],
    source: str,
    log_path: str | Path = ROOT / "logs" / "incidents.csv",
) -> Path:
    """Append one row when at least one violation exists."""

    counts = summarize_results(results)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exists = log_path.exists()
    with log_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if not exists:
            writer.writerow(
                ["time", "source", "persons", "safe", "violation", "unknown", "violation_ids"]
            )
        if counts["violation"] > 0:
            ids = ",".join(
                f"P{item['person_id']}"
                for item in results
                if item["status"] == "violation"
            )
            writer.writerow(
                [
                    datetime.now().isoformat(timespec="seconds"),
                    source,
                    counts["persons"],
                    counts["safe"],
                    counts["violation"],
                    counts["unknown"],
                    ids,
                ]
            )
    return log_path


class H264VideoWriter:
    """Write BGR frames as browser-playable H.264/MP4 using bundled FFmpeg.

    OpenCV's ``mp4v`` writer produces MPEG-4 Part 2 video, which Chromium-based
    browsers cannot decode in a Gradio ``gr.Video`` component. This writer pipes
    raw frames to the libx264 encoder shipped with ``imageio-ffmpeg`` and
    produces H.264 (``yuv420p``) with ``+faststart`` for web playback.
    """

    def __init__(self, output: str | Path, fps: float, width: int, height: int) -> None:
        try:
            import imageio_ffmpeg
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "视频输出需要 imageio-ffmpeg，请先执行: pip install imageio-ffmpeg"
            ) from exc

        if width <= 0 or height <= 0:
            raise ValueError(f"无效的视频尺寸：{width}x{height}")

        self.output = Path(output)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self._pad_bottom = self.height % 2
        self._pad_right = self.width % 2
        self._process: Optional[subprocess.Popen] = None

        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:.6f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.output),
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )

    def write(self, frame: np.ndarray) -> None:
        if self._process is None or self._process.stdin is None:
            raise RuntimeError("视频写入器已关闭。")
        if frame.ndim != 3 or frame.shape[0] != self.height or frame.shape[1] != self.width:
            raise ValueError(
                f"帧尺寸不匹配：期望 {self.width}x{self.height}，实际 {frame.shape}"
            )
        if self._pad_bottom or self._pad_right:
            # yuv420p (4:2:0) requires even width and height.
            frame = cv2.copyMakeBorder(
                frame,
                0,
                self._pad_bottom,
                0,
                self._pad_right,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0),
            )
        self._process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def release(self) -> None:
        process = self._process
        if process is None:
            return
        self._process = None
        try:
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
            stderr = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
            returncode = process.wait()
            if returncode != 0:
                raise RuntimeError(f"FFmpeg H.264 编码失败（退出码 {returncode}）：{stderr[-1000:]}")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def process_video(
    model: YOLO,
    source: str | Path,
    output: str | Path,
    conf: float = 0.35,
    imgsz: int = 640,
    progress: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Run detection on a video and write an annotated MP4."""

    source = str(source)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise ValueError(f"无法打开视频：{source}")

    fps_in = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # H.264 keeps the annotated result playable in the Gradio/Chromium video player.
    writer = H264VideoWriter(output, fps_in, width, height)

    frames = 0
    max_violation = 0
    violation_frames = 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            results, elapsed = analyze_frame(
                model, frame, conf=conf, imgsz=imgsz
            )
            counts = summarize_results(results)
            if counts["violation"] > 0:
                violation_frames += 1
                max_violation = max(max_violation, counts["violation"])
            annotated = draw_results_safe(frame, results, 1.0 / max(elapsed, 1e-6))
            writer.write(annotated)
            frames += 1
            if progress and total > 0:
                progress(frames / total, f"处理第 {frames}/{total} 帧")
    finally:
        capture.release()
        writer.release()

    duration = time.perf_counter() - started
    return {
        "output": str(output),
        "frames": frames,
        "fps": frames / max(duration, 1e-6),
        "frames_with_violation": violation_frames,
        "max_violation_per_frame": max_violation,
        "duration_seconds": duration,
    }


def draw_results_safe(frame: np.ndarray, results, fps: float):
    """Small wrapper so pipeline does not duplicate drawing logic."""

    from utils.draw import draw_results

    return draw_results(frame, results, fps)
