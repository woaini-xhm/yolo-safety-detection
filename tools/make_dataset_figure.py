"""Create the four-panel dataset figure used in Chapter 6 of the report."""

from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path

NAMES = {0: "person", 1: "helmet", 2: "no-helmet"}
COLORS = {0: (46, 160, 67), 1: (0, 140, 255), 2: (42, 42, 220)}
STEMS = [
    "helmet-11-_jpg.rf.720aa94258c6e1f49bbbe5fd96511556",
    "helmet-1-_jpg.rf.3ababb74ee2ca6aed377f6884ceefabc",
    "helmet-539-_jpg.rf.b92ef53ac52a45eb8169dbaccb5c9305",
    "helmet-102-_jpg.rf.9124550f56fe767da939070244cf9dc1",
]


def letterbox(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    target_w, target_h = size
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), 245, dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def draw(image: np.ndarray, label_path: Path) -> np.ndarray:
    h, w = image.shape[:2]
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:5])
        x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
        x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
        cv2.rectangle(image, (x1, y1), (x2, y2), COLORS[cls], 2)
    return image


def main() -> None:
    size = (640, 420)
    tiles = []
    for stem in STEMS:
        image_path = Path("dataset/images/train") / f"{stem}.jpg"
        label_path = Path("dataset/labels/train") / f"{stem}.txt"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        image = draw(image, label_path)
        tiles.append(image)
    canvas = np.full((2 * 420 + 56, 2 * 640, 3), 255, dtype=np.uint8)
    canvas[0:420, 0:640] = tiles[0]
    canvas[0:420, 640:1280] = tiles[1]
    canvas[420:840, 0:640] = tiles[2]
    canvas[420:840, 640:1280] = tiles[3]
    canvas[840:896, :] = 255
    legend_y = 874
    for index, (cls, label) in enumerate(NAMES.items()):
        x = 40 + index * 250
        cv2.rectangle(canvas, (x, legend_y - 20), (x + 28, legend_y + 8), COLORS[cls], -1)
        cv2.putText(
            canvas, label, (x + 40, legend_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.78, (30, 30, 30), 2, cv2.LINE_AA
        )
    output = Path("docs/images/dataset_samples.jpg")
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
