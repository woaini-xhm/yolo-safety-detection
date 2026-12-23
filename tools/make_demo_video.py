"""Create a short demo clip from three held-out test images."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.draw import draw_results  # noqa: E402
from utils.pipeline import H264VideoWriter, analyze_frame, load_model  # noqa: E402

STEMS = [
    "helmet-8-_jpg.rf.121938a55a8efd4ebc1dc77d752929f6",
    "helmet-10-_jpg.rf.eee985865a1a52407316f0c9ea7a9b3e",
    "helmet-26-_jpg.rf.f253857ab9e7d55d03abd41bf2eec32f",
]


def fit(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    target_w, target_h = size
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), 245, dtype=np.uint8)
    x0, y0 = (target_w - new_w) // 2, (target_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def main() -> None:
    model = load_model("weights/helmet_yolov8s_cbam_best.pt", device="0")
    width, height = 960, 640
    fps = 6
    writer_path = ROOT / "assets" / "demo.mp4"
    writer_path.parent.mkdir(parents=True, exist_ok=True)
    # H.264 output plays directly in browsers and the Gradio video component.
    writer = H264VideoWriter(writer_path, fps, width, height)

    for stem in STEMS:
        image_path = ROOT / "dataset" / "images" / "test" / f"{stem}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        results, _ = analyze_frame(model, image, conf=0.35, imgsz=640)
        annotated = draw_results(image, results, fps=None)
        frame = fit(annotated, (width, height - 70))
        canvas = np.full((height, width, 3), 247, dtype=np.uint8)
        canvas[70:] = frame
        cv2.putText(
            canvas,
            "YOLOv8s + CBAM | Safety Helmet Detection Demo",
            (30, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (25, 40, 60),
            2,
            cv2.LINE_AA,
        )
        for _ in range(fps * 2):
            writer.write(canvas)
    writer.release()
    print(f"Saved {writer_path}")


if __name__ == "__main__":
    main()
