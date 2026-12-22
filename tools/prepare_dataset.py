"""Convert the Roboflow head/helmet/person split into person/helmet/no-helmet.

Original class ids: 0=head, 1=helmet, 2=person.
Project class ids:  0=person, 1=helmet, 2=no-helmet.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

SPLIT_NAMES = ("train", "valid", "test")
OUTPUT_SPLIT = {"train": "train", "valid": "val", "test": "test"}
# old class id -> new class id
CLASS_MAP = {0: 2, 1: 1, 2: 0}
CLASS_NAMES = {0: "person", 1: "helmet", 2: "no-helmet"}


def convert_label(source: Path, destination: Path, stats: Counter) -> None:
    lines: list[str] = []
    for raw in source.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        old_id = int(float(parts[0]))
        new_id = CLASS_MAP[old_id]
        stats[new_id] += 1
        lines.append(" ".join([str(new_id), *parts[1:5]]))
    destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Original Safety_Helmet_Dataset root")
    parser.add_argument("--output", default="dataset")
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output)
    stats: Counter = Counter()

    if output.exists():
        shutil.rmtree(output)
    for original_split, target_split in OUTPUT_SPLIT.items():
        image_dir = source / original_split / "images"
        label_dir = source / original_split / "labels"
        if not image_dir.exists() or not label_dir.exists():
            raise FileNotFoundError(f"Split not found: {image_dir}")
        (output / "images" / target_split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / target_split).mkdir(parents=True, exist_ok=True)
        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                continue
            shutil.copy2(image_path, output / "images" / target_split / image_path.name)
            convert_label(
                label_path,
                output / "labels" / target_split / f"{image_path.stem}.txt",
                stats,
            )

    summary = {
        "source": str(source),
        "images": {
            split: len(list((output / "images" / split).glob("*")))
            for split in OUTPUT_SPLIT.values()
        },
        "instances": {CLASS_NAMES[key]: stats[key] for key in sorted(CLASS_NAMES)},
        "total_instances": int(sum(stats.values())),
    }
    (output / "stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
