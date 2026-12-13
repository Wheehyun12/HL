"""Portable wrapper for the archived YOLO fine-tuning command."""
import argparse
from pathlib import Path


def settings(device="0"):
    return dict(imgsz=640, epochs=20, patience=7, batch=30, device=device,
                seed=42, deterministic=True, optimizer="AdamW", lr0=0.001,
                lrf=0.1, hsv_h=0.0, hsv_s=0.10, hsv_v=0.10, degrees=2.0,
                translate=0.03, scale=0.10, flipud=0.0, fliplr=0.0,
                mosaic=0.15, mixup=0.0, copy_paste=0.0, close_mosaic=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default=Path("runs"), type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    options = settings(args.device)
    options.update(data=str(args.data.resolve()), project=str(args.project.resolve()),
                   name="integrated_perception_v1_finetune")
    if args.dry_run:
        print(args.weights, options)
        return
    for path in (args.weights, args.data):
        if not path.is_file():
            parser.error(f"Missing local input: {path}")
    from ultralytics import YOLO
    YOLO(str(args.weights), task="detect").train(**options)


if __name__ == "__main__":
    main()
