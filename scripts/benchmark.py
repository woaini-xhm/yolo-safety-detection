"""Measure parameters, FLOPs and end-to-end FPS for report tables."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from models.cbam import register_cbam  # noqa: E402
from utils.violation import judge_violation  # noqa: E402


def measure_fps(model: YOLO, image: np.ndarray, device: str, runs: int = 50) -> float:
    model.predict(image, conf=0.35, verbose=False, device=device)
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(runs):
        model.predict(image, conf=0.35, verbose=False, device=device)
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return runs / elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    register_cbam()
    model = YOLO(args.weights)
    params = sum(parameter.numel() for parameter in model.model.parameters())

    flops = None
    try:
        from ultralytics.utils.torch_utils import get_flops

        flops = float(get_flops(model.model, args.imgsz))
    except Exception:
        flops = None

    image = cv2.imread(str(ROOT / "assets" / "demo.jpg"))
    if image is None:
        # Deterministic fallback: a gray 640x640 frame.
        image = np.full((640, 640, 3), 128, dtype=np.uint8)
    image = cv2.resize(image, (args.imgsz, args.imgsz))

    fps = measure_fps(model, image, args.device, args.runs)
    # Warm-up and measure the full decision pipeline (detector + association).
    for _ in range(3):
        result = model.predict(image, conf=0.35, verbose=False, device=args.device)[0]
    started = time.perf_counter()
    for _ in range(args.runs):
        result = model.predict(image, conf=0.35, verbose=False, device=args.device)[0]
        boxes = [
            {
                "cls": int(box.cls[0]),
                "xyxy": box.xyxy[0].tolist(),
                "conf": float(box.conf[0]),
            }
            for box in result.boxes
        ]
        judge_violation(boxes, model.names)
    full_fps = args.runs / (time.perf_counter() - started)

    payload = {
        "weights": args.weights,
        "params": int(params),
        "params_m": params / 1e6,
        "gflops": flops,
        "fps_model_only": fps,
        "fps_end_to_end": full_fps,
        "runs": args.runs,
        "device": args.device,
        "cuda_available": torch.cuda.is_available(),
    }
    output = ROOT / "runs" / "benchmark" / f"{args.name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Saved benchmark to {output}")


if __name__ == "__main__":
    main()
