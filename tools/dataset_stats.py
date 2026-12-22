"""Compute per-split class counts and object-scale distribution."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2

NAMES = {0: "person", 1: "helmet", 2: "no-helmet"}


def main() -> None:
    root = Path("dataset")
    stats = {
        "images": {},
        "instances": {},
        "images_with_class": {},
        "boxes_per_image": {},
        "scale": {"small": 0, "medium": 0, "large": 0},
    }
    total_scale = Counter()
    all_instances = Counter()
    for split in ("train", "val", "test"):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        images = sorted(
            p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        stats["images"][split] = len(images)
        counts = Counter()
        images_with = Counter()
        boxes = 0
        for image_path in images:
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            height, width = image.shape[:2]
            label_path = label_dir / f"{image_path.stem}.txt"
            found = set()
            for raw in label_path.read_text(encoding="utf-8").splitlines():
                parts = raw.strip().split()
                if len(parts) < 5:
                    continue
                cls = int(float(parts[0]))
                _, _, bw, bh = map(float, parts[1:5])
                counts[cls] += 1
                all_instances[cls] += 1
                boxes += 1
                found.add(cls)
                area = (bw * width) * (bh * height)
                if area < 32 * 32:
                    total_scale["small"] += 1
                elif area < 96 * 96:
                    total_scale["medium"] += 1
                else:
                    total_scale["large"] += 1
            for cls in found:
                images_with[cls] += 1
        stats["instances"][split] = {NAMES[k]: counts[k] for k in sorted(NAMES)}
        stats["images_with_class"][split] = {NAMES[k]: images_with[k] for k in sorted(NAMES)}
        stats["boxes_per_image"][split] = round(boxes / max(1, len(images)), 3)
    stats["scale"] = dict(total_scale)
    stats["total_instances"] = {
        NAMES[k]: all_instances[k] for k in sorted(NAMES)
    }
    output = Path("docs/dataset_stats.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
