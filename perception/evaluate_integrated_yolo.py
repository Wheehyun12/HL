#!/usr/bin/env python3
"""Evaluate the trained integrated detector and save reproducible metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics




EXPECTED_NAMES = (
    "green",
    "left",
    "red",
    "yellow",
    "s_obstacle",
    "pedestrian",
    "end_point",
)


def _ordered_names(names) -> tuple[str, ...]:
    if isinstance(names, dict):
        return tuple(str(names[index]) for index in range(len(names)))
    return tuple(str(name) for name in names)


def _mean_speeds(results) -> dict[str, float]:
    keys = ("preprocess", "inference", "postprocess")
    return {
        key: statistics.fmean(float(result.speed.get(key, 0.0)) for result in results)
        for key in keys
    }


def evaluate(
    weights: Path,
    data: Path,
    dataset: Path,
    project: Path,
    report_path: Path,
) -> dict:
    from ultralytics import YOLO
    model = YOLO(str(weights))
    names = _ordered_names(model.names)
    if names != EXPECTED_NAMES:
        raise ValueError(f"unexpected model names: {names}")
    metrics = model.val(
        data=str(data),
        split="test",
        imgsz=640,
        batch=30,
        device=0,
        workers=8,
        plots=True,
        project=str(project),
        name="integrated_perception_v1_test",
        exist_ok=False,
        verbose=True,
    )
    box = metrics.box
    per_class = {}
    for index, name in enumerate(names):
        per_class[name] = {
            "precision": float(box.p[index]),
            "recall": float(box.r[index]),
            "map50": float(box.ap50[index]),
            "map50_95": float(box.ap[index]),
        }

    images = sorted((dataset / "images" / "test").glob("*"))
    if not images:
        raise ValueError("test image directory is empty")
    # Evenly spaced frames give a more useful visual sheet than the first files.
    stride = max(1, len(images) // 32)
    selected = images[::stride][:32]
    gpu_results = model.predict(
        source=[str(path) for path in selected],
        imgsz=640,
        conf=0.25,
        device=0,
        save=True,
        project=str(project),
        name="integrated_perception_v1_test_predictions",
        exist_ok=False,
        verbose=False,
    )
    cpu_results = model.predict(
        source=[str(path) for path in selected[:8]],
        imgsz=640,
        conf=0.25,
        device="cpu",
        save=False,
        verbose=False,
    )
    report = {
        "weights": str(weights),
        "data": str(data),
        "classes": list(names),
        "test_images": len(images),
        "overall": {
            "map50": float(box.map50),
            "map50_95": float(box.map),
            "mean_precision": float(box.mp),
            "mean_recall": float(box.mr),
        },
        "per_class": per_class,
        "validation_speed_ms_per_image": {
            key: float(value) for key, value in metrics.speed.items()
        },
        "gpu_prediction_speed_ms_per_image": _mean_speeds(gpu_results),
        "cpu_prediction_speed_ms_per_image": _mean_speeds(cpu_results),
        "prediction_examples": str(
            project / "integrated_perception_v1_test_predictions"
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "data", "dataset", "project", "report"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(**vars(args)), indent=2))
