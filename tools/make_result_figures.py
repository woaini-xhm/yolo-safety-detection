"""Build qualitative result figures from real inference outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.draw import draw_results  # noqa: E402
from utils.pipeline import analyze_frame, load_model  # noqa: E402

PANEL_SIZE = (640, 420)


def labelled(image: np.ndarray, title: str) -> np.ndarray:
    strip = np.full((40, image.shape[1], 3), 246, dtype=np.uint8)
    cv2.putText(
        strip, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (35, 35, 35), 2, cv2.LINE_AA
    )
    return np.vstack([strip, image])


def fit(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    target_w, target_h = size
    height, width = image.shape[:2]
    scale = min(target_w / width, target_h / height)
    new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), 246, dtype=np.uint8)
    x0, y0 = (target_w - new_w) // 2, (target_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def run_one(model, image_path: Path) -> tuple[np.ndarray, str]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    results, _ = analyze_frame(model, image, conf=0.35, imgsz=640)
    annotated = draw_results(image, results, fps=None)
    annotated = fit(annotated, PANEL_SIZE)
    safe = sum(1 for r in results if r["status"] == "safe")
    vio = sum(1 for r in results if r["status"] == "violation")
    unk = sum(1 for r in results if r["status"] == "unknown")
    return annotated, f"persons={len(results)} safe={safe} violation={vio} unknown={unk}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="runs/detect/baseline_yolov8s/weights/best.pt")
    parser.add_argument("--cbam", default="runs/detect/helmet_yolov8s_cbam/weights/best.pt")
    parser.add_argument("--images", required=True, help="Comma-separated image stems under dataset/images/test")
    parser.add_argument("--single", action="store_true", help="Also write a single CBAM result image")
    parser.add_argument("--output", default="docs/images/detection_comparison.png")
    parser.add_argument("--single-output", default="docs/images/cbam_result.jpg")
    args = parser.parse_args()

    baseline = load_model(args.baseline, device="0")
    cbam = load_model(args.cbam, device="0")
    names = [item.strip() for item in args.images.split(",") if item.strip()]

    rows = []
    for stem in names:
        image_path = ROOT / "dataset" / "images" / "test" / f"{stem}.jpg"
        base_img, base_text = run_one(baseline, image_path)
        cbam_img, cbam_text = run_one(cbam, image_path)
        print(stem, "baseline:", base_text, "| cbam:", cbam_text)
        rows.append((labelled(base_img, f"YOLOv8s baseline | {base_text}"), labelled(cbam_img, f"YOLOv8s + CBAM | {cbam_text}")))

    left = np.vstack([row[0] for row in rows])
    right = np.vstack([row[1] for row in rows])
    canvas = np.hstack([left, right])
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas)

    if args.single:
        image_path = ROOT / "dataset" / "images" / "test" / f"{names[0]}.jpg"
        result, _ = run_one(cbam, image_path)
        single_output = ROOT / args.single_output
        single_output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(single_output), result)


if __name__ == "__main__":
    main()
