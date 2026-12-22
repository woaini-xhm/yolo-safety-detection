"""Train YOLOv8 baselines or the CBAM variant.

Examples:
    python scripts/train.py --weights yolov8s.pt --name baseline_yolov8s
    python scripts/train.py --cfg configs/yolov8s-cbam.yaml --init-weights yolov8s.pt --name helmet_yolov8s_cbam
    python scripts/train.py --weights yolov8n.pt --name scale_yolov8n
    python scripts/train.py --weights yolov8s.pt --no-augment --name baseline_no_aug
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402

from models.cbam import register_cbam  # noqa: E402


def default_device() -> str:
    import torch

    return "0" if torch.cuda.is_available() else "cpu"


def transfer_backbone_weights(model: YOLO, source_weights: str) -> tuple[int, int]:
    """Copy compatible weights from a standard YOLOv8 into the CBAM model.

    CBAM layers shift all subsequent module indices. We align the two module
    lists after removing CBAM layers, then copy tensors whose names and shapes
    still match. The detection head is intentionally left random because the
    pretrained COCO head predicts 80 classes while this task predicts three.
    """

    baseline = YOLO(source_weights).model
    target = model.model
    base_layers = list(baseline.model)
    target_layers = list(target.model)
    cbam_indices = {
        index
        for index, layer in enumerate(target_layers)
        if layer.__class__.__name__ == "CBAM"
    }
    aligned_target_indices = [
        index for index in range(len(target_layers)) if index not in cbam_indices
    ]
    if len(base_layers) != len(aligned_target_indices):
        raise RuntimeError(
            f"Layer alignment failed: baseline={len(base_layers)}, "
            f"target_without_cbam={len(aligned_target_indices)}"
        )
    mapping = dict(zip(range(len(base_layers)), aligned_target_indices))

    source_state = baseline.state_dict()
    target_state = target.state_dict()
    loaded = skipped = 0
    for key, value in source_state.items():
        parts = key.split(".")
        if len(parts) < 3 or parts[0] != "model" or not parts[1].isdigit():
            continue
        source_index = int(parts[1])
        if source_index not in mapping:
            continue
        new_key = "model." + str(mapping[source_index]) + "." + ".".join(parts[2:])
        if new_key in target_state and tuple(target_state[new_key].shape) == tuple(value.shape):
            target_state[new_key].copy_(value)
            loaded += 1
        else:
            skipped += 1
    target.load_state_dict(target_state)
    print(
        f"Initialized CBAM model from {source_weights}: "
        f"loaded {loaded} tensors, skipped {skipped} incompatible tensors (detection head)."
    )
    return loaded, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a safety helmet detector")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", help="Pretrained checkpoint, e.g. yolov8s.pt")
    source.add_argument("--cfg", help="Model YAML, e.g. configs/yolov8s-cbam.yaml")
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--init-weights",
        default="",
        help="Optional standard YOLOv8 checkpoint used to initialize a --cfg model.",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable training augmentation for the ablation study.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from --weights (point it to runs/.../weights/last.pt).",
    )
    args = parser.parse_args()

    if args.resume:
        model = YOLO(args.weights)
        # Windows + newer PyTorch can close the checkpoint buffer when DataLoader
        # workers are used, so resume with workers=0 (documented workaround).
        model.train(resume=True, workers=0)
        print("Resumed training finished.")
        return

    if args.cfg:
        register_cbam()
        model = YOLO(args.cfg)
        init_weights = args.init_weights or str(ROOT / "yolov8s.pt")
        if not Path(init_weights).exists():
            raise FileNotFoundError(
                f"Initialization weights not found: {init_weights}. "
                "Download yolov8s.pt or pass --init-weights."
            )
        transfer_backbone_weights(model, init_weights)
        # A YOLO model built from YAML has no checkpoint metadata. Model.train()
        # would therefore rebuild the trainer network and discard the weights we
        # just transferred. Save the initialized model as a normal checkpoint and
        # reload it, so training starts from the transferred parameters.
        init_dir = ROOT / "runs" / "init"
        init_dir.mkdir(parents=True, exist_ok=True)
        init_checkpoint = init_dir / f"{args.name}_init.pt"
        model.save(str(init_checkpoint))
        print(f"Saved initialized CBAM checkpoint to {init_checkpoint}")
        model = YOLO(str(init_checkpoint))
    else:
        model = YOLO(args.weights)

    augment = not args.no_augment
    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        deterministic=True,
        optimizer="SGD",
        lr0=0.01,
        augment=augment,
        plots=True,
        verbose=True,
    )
    if not augment:
        # Make the ablation explicit: no mosaic/mixup/erasing/copy-paste.
        train_kwargs.update(
            mosaic=0.0,
            mixup=0.0,
            erasing=0.0,
            copy_paste=0.0,
        )

    results = model.train(**train_kwargs)
    print(f"Training finished. Results stored at: {results.save_dir}")


if __name__ == "__main__":
    # Windows requires the entry point guard for DataLoader workers.
    main()
