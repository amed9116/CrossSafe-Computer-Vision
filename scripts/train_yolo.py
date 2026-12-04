"""Fine-tune YOLOv8n on a custom annotated crosswalk dataset (4 GB VRAM safe)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n for CrossSafe.")
    parser.add_argument(
        "--data",
        required=True,
        help="Path to YOLO dataset YAML (e.g. data/annotations/data.yaml).",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs.")
    parser.add_argument("--batch", type=int, default=4, help="Batch size (4 recommended for 4GB VRAM).")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    args = parser.parse_args()

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    candidate = PROJECT_ROOT / "models" / "yolov8n.pt"
    base_weights = str(candidate) if candidate.exists() else "yolov8n.pt"
    device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO(str(base_weights))
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(PROJECT_ROOT / "outputs" / "training"),
        name="crosssafe_yolov8n",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
