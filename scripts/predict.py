"""Run inference on an image, a video or a webcam index."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--source", default="assets/demo.jpg", help="Image, video or camera index")
    parser.add_argument("--output", default="runs/inference")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    model = load_model(args.weights, device=args.device)
    source = args.source
    suffix = Path(source).suffix.lower() if not source.isdigit() else ""
    video_ext = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    if suffix in video_ext or source.isdigit():
        summary = process_video(
            model,
            source,
            Path(args.output) / "demo_output.mp4",
            conf=args.conf,
            imgsz=args.imgsz,
        )
        print(summary)
        return

    image = cv2.imread(source)
    if image is None:
        raise FileNotFoundError(f"无法读取图片：{source}")
    results, elapsed = analyze_frame(
        model, image, conf=args.conf, imgsz=args.imgsz
    )
    fps = 1.0 / max(elapsed, 1e-6)
    annotated = draw_results(image, results, fps=fps)
    output = Path(args.output) / "demo_prediction.jpg"
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), annotated)

    text, alerts = report_text(results)
    append_incident_log(results, source)
    print(text)
    print("\n".join(alerts))
    print(f"Saved annotated image to {output}")


if __name__ == "__main__":
    main()
