#!/usr/bin/env python3
"""Fine-tune a small YOLO on dataset/ and save the result as models/perfume.pt.

    python train.py                      # yolo11n, 60 epochs, picks mps / cuda / cpu by itself
    python train.py --model yolo11s.pt --epochs 100
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train the perfume detector.")
    p.add_argument("--data", default="dataset/data.yaml")
    p.add_argument("--model", default="yolo11n.pt", help="starting weights (default yolo11n.pt, pretrained on COCO)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8, help="8 fits an 8 GB Mac; raise it on a bigger GPU")
    p.add_argument("--device", help="mps, cpu or a CUDA index (default: auto)")
    p.add_argument("--out", default="models/perfume.pt")
    a = p.parse_args(argv)

    from ultralytics import YOLO

    if not Path(a.data).exists():
        sys.exit(f"{a.data} not found: run build_dataset.py first")
    device = a.device or pick_device()
    print(f"Training {a.model} on {device}")
    model = YOLO(a.model)
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=device,
        patience=20, project="runs", name="perfume", exist_ok=True,
        # phone footage: motion blur, tilts, light changes; no vertical flips (bottles stand upright)
        degrees=10, mosaic=1.0, mixup=0.1, hsv_v=0.4, fliplr=0.5, flipud=0.0,
        plots=True, verbose=False,
    )
    best = Path(model.trainer.best)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, a.out)
    metrics = model.trainer.metrics or {}
    print(f"\nSaved {Path(a.out).resolve()}")
    for k in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
        if k in metrics:
            print(f"  {k.split('/')[1]}: {metrics[k]:.3f}")
    print(f"Plots and per-epoch results: {Path(model.trainer.save_dir).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
