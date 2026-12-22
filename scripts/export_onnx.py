"""Export a trained checkpoint to ONNX for lightweight deployment."""

from __future__ import annotations

import argparse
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
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    register_cbam()
    model = YOLO(args.weights)
    export_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=12,
        simplify=True,
        dynamic=False,
    )
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        Path(export_path).replace(target)
        export_path = str(target)
    print(f"Exported ONNX model to {export_path}")


if __name__ == "__main__":
    main()
