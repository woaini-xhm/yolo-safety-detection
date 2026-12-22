"""Visualize random YOLO labels and export a report-ready montage."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

COLORS = {0: (46, 160, 67), 1: (0, 140, 255), 2: (42, 42, 220)}
NAMES = {0: "person", 1: "helmet", 2: "no-helmet"}


def draw_labels(image: np.ndarray, label_path: Path) -> np.ndarray:
    height, width = image.shape[:2]
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = int((xc - bw / 2) * width)
        y1 = int((yc - bh / 2) * height)
        x2 = int((xc + bw / 2) * width)
        y2 = int((yc + bh / 2) * height)
        color = COLORS[cls]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image,
            NAMES[cls],
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="docs/images/dataset_samples.jpg")
    parser.add_argument("--grid", type=int, default=4)
    args = parser.parse_args()

    image_dir = Path("dataset/images") / args.split
    label_dir = Path("dataset/labels") / args.split
    images = sorted(
        p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    random.Random(args.seed).shuffle(images)
    images = images[: args.count]
    tiles: list[np.ndarray] = []
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            image = draw_labels(image, label_path)
        image = cv2.resize(image, (420, 300))
        tiles.append(image)
    if not tiles:
        raise SystemExit("No images found. Run tools/prepare_dataset.py first.")

    columns = max(1, min(args.grid, len(tiles)))
    rows = (len(tiles) + columns - 1) // columns
    canvas = np.full((rows * 300, columns * 420, 3), 245, dtype=np.uint8)
    for index, tile in enumerate(tiles):
        row, col = divmod(index, columns)
        canvas[row * 300 : (row + 1) * 300, col * 420 : (col + 1) * 420] = tile

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas)
    print(f"Saved {len(tiles)} samples to {output}")


if __name__ == "__main__":
    main()
