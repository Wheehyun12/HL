#!/usr/bin/env python3
"""Curate v3 endpoint data and keep augmented source frames in one split.

The old Roboflow frames retain the v2 grouped split assignment.  All camera
rosbag additions go into training: adjacent frames of that one recording must
not be treated as independent validation or test data.  No source files are
modified, and dark sign backgrounds are not grounds for rejection.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path

import json
from shutil import copyfile


def rejection_reason(stem: str, class_ids: set[int], review: dict[str, set[str]]) -> str:
    family = stem.split(".rf.", 1)[0]
    if family in review.get("unreadable_arrow_families", set()):
        return "unreadable_arrow_family"
    if family in review.get("unreadable_arrow_positive_families", set()) and 0 in class_ids:
        return "unreadable_arrow_positive"
    if stem in review.get("wrong_color_label_images", set()):
        return "wrong_color_label"
    return ""


EXPECTED_CLASSES = {0, 1}


def prior_assignments(manifest: Path) -> dict[str, str]:
    assignments: dict[str, str] = {}
    with manifest.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            family, split = row["source_family"], row["split"]
            if split not in ("train", "valid", "test"):
                raise ValueError(f"Bad split: {split}")
            if family in assignments and assignments[family] != split:
                raise ValueError(f"Conflicting split for {family}")
            assignments[family] = split
    return assignments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--prior-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    review = {key: set(values) for key, values in json.loads(args.review.read_text(encoding="utf-8")).items()}
    if not (args.source / "train/images").is_dir():
        raise FileNotFoundError("Expected train/images under source")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    assignments = prior_assignments(args.prior_manifest)
    args.output.mkdir(parents=True)
    counts: Counter[tuple[str, str]] = Counter()
    seen: set[str] = set()
    with (args.output / "curation_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        columns = ("original_split", "split", "source_family", "image",
                   "green_arrow_labels", "red_signal_labels", "decision", "reason")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for original_split in ("train", "valid", "test"):
            images = sorted((args.source / original_split / "images").glob("*.jpg"))
            for image in images:
                if image.name in seen:
                    raise ValueError(f"Duplicate image name: {image.name}")
                seen.add(image.name)
                label = args.source / original_split / "labels" / f"{image.stem}.txt"
                if not label.is_file():
                    raise FileNotFoundError(label)
                ids = []
                for line in label.read_text(encoding="utf-8").splitlines():
                    fields = line.split()
                    if len(fields) != 5:
                        raise ValueError(f"Malformed label in {label}: {line}")
                    class_id = int(fields[0])
                    coords = [float(value) for value in fields[1:]]
                    if class_id not in EXPECTED_CLASSES or any(
                        not 0 <= value <= 1 for value in coords
                    ) or coords[2] <= 0 or coords[3] <= 0:
                        raise ValueError(f"Invalid box in {label}: {line}")
                    ids.append(class_id)
                family = image.stem.split(".rf.", 1)[0]
                split = ("train" if family.startswith("endpoint_")
                         else assignments[family])
                reason = rejection_reason(image.stem, set(ids), review)
                decision = "excluded" if reason else "kept"
                counts[(split, decision)] += 1
                writer.writerow({
                    "original_split": original_split, "split": split,
                    "source_family": family, "image": image.name,
                    "green_arrow_labels": ids.count(0),
                    "red_signal_labels": ids.count(1),
                    "decision": decision, "reason": reason,
                })
                if reason:
                    continue
                image_target = args.output / split / "images" / image.name
                label_target = args.output / split / "labels" / label.name
                image_target.parent.mkdir(parents=True, exist_ok=True)
                label_target.parent.mkdir(parents=True, exist_ok=True)
                copyfile(image, image_target)
                copyfile(label, label_target)
    (args.output / "data.yaml").write_text(
        f"path: {args.output.resolve()}\n"
        "train: train/images\nval: valid/images\ntest: test/images\n"
        "names: {0: green_arrow, 1: red_signal}\n",
        encoding="utf-8",
    )
    for split in ("train", "valid", "test"):
        print(split, "kept", counts[(split, "kept")],
              "excluded", counts[(split, "excluded")])
    print(args.output / "data.yaml")


if __name__ == "__main__":
    main()
