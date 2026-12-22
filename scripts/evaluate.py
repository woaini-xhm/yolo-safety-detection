"""Evaluate a checkpoint on the validation or test split and save JSON metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402

from models.cbam import register_cbam  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    register_cbam()
    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        project=str(ROOT / "runs" / "val"),
        name=args.name,
        plots=True,
        verbose=True,
    )

    class_names = model.names
    per_class = []
    for index, name in class_names.items():
        per_class.append(
            {
                "class_id": int(index),
                "name": str(name),
                "ap50": float(metrics.box.ap50[index]),
                "ap": float(metrics.box.ap[index]),
            }
        )

    result = {
        "weights": str(Path(args.weights)),
        "split": args.split,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "per_class": per_class,
        "speed_ms": {key: float(value) for key, value in metrics.speed.items()},
        "save_dir": str(metrics.save_dir),
    }
    output = ROOT / "runs" / "metrics" / f"{args.name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Saved metrics to {output}")


if __name__ == "__main__":
    main()
