#!/usr/bin/env python3
"""Audit and merge the five HL KU YOLO datasets without touching the archives."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tempfile
from typing import Iterable
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageStat
import yaml


CLASS_NAMES = (
    "green",
    "left",
    "red",
    "yellow",
    "s_obstacle",
    "pedestrian",
    "end_point",
)
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
GUARD_SOURCE_UNITS = 3
VERIFIED_BACKGROUND_NEGATIVES: set[tuple[str, str]] = set()  # Supply reviewed pairs locally.


@dataclass(frozen=True)
class SourceSpec:
    key: str
    archive: Path
    expected_names: tuple[str, ...]
    mapping: dict[str, str]


@dataclass(frozen=True)
class Label:
    class_id: int
    x: float
    y: float
    width: float
    height: float

    def line(self) -> str:
        return (
            f"{self.class_id} {self.x:.10g} {self.y:.10g} "
            f"{self.width:.10g} {self.height:.10g}"
        )


@dataclass
class Sample:
    source: str
    archive: Path
    original_split: str
    image_member: str
    label_member: str
    stem: str
    extension: str
    source_unit: str
    sequence: str
    order: int
    image_bytes: bytes
    digest: str
    width: int
    height: int
    brightness: float
    contrast: float
    sharpness: float
    labels: list[Label]
    warnings: list[str] = field(default_factory=list)
    final_split: str = ""
    status: str = "candidate"

    @property
    def output_stem(self) -> str:
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.stem)
        return f"{self.source}__{safe_stem}"

    @property
    def label_signature(self) -> tuple[str, ...]:
        return tuple(sorted(label.line() for label in self.labels))


def _normalize_yaml_names(value) -> tuple[str, ...]:
    if isinstance(value, dict):
        try:
            return tuple(str(value[index]) for index in range(len(value)))
        except KeyError:
            return tuple(str(value[str(index)]) for index in range(len(value)))
    if isinstance(value, list):
        return tuple(str(item) for item in value)
    raise ValueError("data.yaml names must be a list or contiguous mapping")


def _source_metadata(source: str, stem: str) -> tuple[str, str, int]:
    """Return sequence, source-frame identity and chronological order."""
    original = re.sub(r"\.rf\.[0-9a-f]+$", "", stem, flags=re.IGNORECASE)
    original = re.sub(r"_jpg$", "", original, flags=re.IGNORECASE)
    if source in ("traffic", "greenextra"):
        match = re.search(r"(?P<video>video\d+).*?_f(?P<frame>\d+)", original)
        if match:
            sequence = f"traffic_{match.group('video')}"
            frame = int(match.group("frame"))
            return sequence, f"{sequence}_f{frame:09d}", frame
    if source in ("sobstacle", "pedestrian"):
        match = re.search(r"(?P<video>v\d+)_(?P<frame>\d+)_t", original)
        if match:
            sequence = f"{source}_{match.group('video')}"
            frame = int(match.group("frame"))
            return sequence, f"{sequence}_f{frame:09d}", frame
    if source == "pedestrian":
        match = re.search(r"mannequin.*?_f(?P<frame>\d+)", original)
        if match:
            sequence = "pedestrian_mannequin"
            frame = int(match.group("frame"))
            return sequence, f"{sequence}_f{frame:09d}", frame
    if source == "endpoint":
        match = re.search(r"-(?P<video>\d+)_(?P<frame>\d+)", original)
        if match:
            sequence = f"endpoint_{match.group('video')}"
            frame = int(match.group("frame"))
            return sequence, f"{sequence}_f{frame:09d}", frame
    raise ValueError(f"cannot derive recording sequence from {source}:{stem}")


def _parse_labels(
    text: str,
    spec: SourceSpec,
    member: str,
    image_width: int,
    image_height: int,
) -> tuple[list[Label], list[str]]:
    labels: list[Label] = []
    warnings: list[str] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        columns = line.split()
        if len(columns) != 5:
            raise ValueError(f"{member}:{line_number}: expected five YOLO columns")
        try:
            source_id = int(columns[0])
            x, y, width, height = (float(value) for value in columns[1:])
        except ValueError as error:
            raise ValueError(f"{member}:{line_number}: invalid numeric value") from error
        if not 0 <= source_id < len(spec.expected_names):
            raise ValueError(f"{member}:{line_number}: class ID outside source range")
        if not all(np.isfinite(value) for value in (x, y, width, height)):
            raise ValueError(f"{member}:{line_number}: non-finite coordinate")
        if not all(0.0 <= value <= 1.0 for value in (x, y, width, height)):
            raise ValueError(f"{member}:{line_number}: normalized value outside [0, 1]")
        if width <= 0.0 or height <= 0.0:
            raise ValueError(f"{member}:{line_number}: box has no area")
        if x - width / 2.0 < -1e-6 or x + width / 2.0 > 1.0 + 1e-6:
            raise ValueError(f"{member}:{line_number}: box crosses x boundary")
        if y - height / 2.0 < -1e-6 or y + height / 2.0 > 1.0 + 1e-6:
            raise ValueError(f"{member}:{line_number}: box crosses y boundary")
        source_name = spec.expected_names[source_id]
        canonical_name = spec.mapping[source_name]
        label = Label(CLASS_TO_ID[canonical_name], x, y, width, height)
        labels.append(label)
        pixel_area = width * image_width * height * image_height
        if pixel_area < 9.0:
            warnings.append(f"tiny_box_line_{line_number}")
        if width * height > 0.80:
            warnings.append(f"very_large_box_line_{line_number}")
    if len(labels) != len(set(label.line() for label in labels)):
        warnings.append("duplicate_box")
    return labels, sorted(set(warnings))


def _image_metrics(payload: bytes) -> tuple[int, int, float, float, float]:
    try:
        with Image.open(BytesIO(payload)) as opened:
            opened.verify()
        with Image.open(BytesIO(payload)) as opened:
            image = opened.convert("L")
            width, height = image.size
            stat = ImageStat.Stat(image)
            brightness = float(stat.mean[0])
            contrast = float(stat.stddev[0])
            pixels = np.asarray(image, dtype=np.float32)
            horizontal = np.diff(pixels, axis=1)
            vertical = np.diff(pixels, axis=0)
            sharpness = float(
                (np.var(horizontal) + np.var(vertical)) * 0.5
            )
    except Exception as error:
        raise ValueError(f"corrupt image payload: {error}") from error
    return width, height, brightness, contrast, sharpness


def _archive_yaml(dataset_zip: zipfile.ZipFile) -> tuple[dict, dict]:
    infos = [info for info in dataset_zip.infolist() if info.filename == "data.yaml"]
    if not infos:
        raise ValueError("archive has no root data.yaml")
    payloads = [dataset_zip.read(info) for info in infos]
    identical = len(set(payloads)) == 1
    if not identical:
        raise ValueError("duplicate data.yaml entries have different payloads")
    config = yaml.safe_load(payloads[0].decode("utf-8"))
    return config, {"entries": len(infos), "payloads_identical": identical}


def read_source(spec: SourceSpec) -> tuple[list[Sample], dict]:
    if not spec.archive.is_file():
        raise FileNotFoundError(spec.archive)
    samples: list[Sample] = []
    with zipfile.ZipFile(spec.archive) as dataset_zip:
        bad_crc = dataset_zip.testzip()
        if bad_crc is not None:
            raise ValueError(f"CRC failure in {spec.archive}: {bad_crc}")
        config, yaml_audit = _archive_yaml(dataset_zip)
        names = _normalize_yaml_names(config.get("names"))
        if names != spec.expected_names:
            raise ValueError(
                f"{spec.key}: expected source names {spec.expected_names}, got {names}"
            )
        if int(config.get("nc", -1)) != len(names):
            raise ValueError(f"{spec.key}: nc does not match names")
        unique_names = set(dataset_zip.namelist())
        image_members = sorted(
            name
            for name in unique_names
            if "/images/" in name and Path(name).suffix.lower() in IMAGE_EXTENSIONS
        )
        label_members = {
            name for name in unique_names if "/labels/" in name and name.endswith(".txt")
        }
        expected_labels: set[str] = set()
        for image_member in image_members:
            label_member = Path(image_member.replace("/images/", "/labels/")).with_suffix(".txt").as_posix()
            expected_labels.add(label_member)
            if label_member not in unique_names:
                raise ValueError(f"missing label for {image_member}")
            payload = dataset_zip.read(image_member)
            width, height, brightness, contrast, sharpness = _image_metrics(payload)
            labels, warnings = _parse_labels(
                dataset_zip.read(label_member).decode("utf-8"),
                spec,
                label_member,
                width,
                height,
            )
            if not labels and (spec.key, image_member) not in VERIFIED_BACKGROUND_NEGATIVES:
                warnings.append("empty_label_requires_review")
            if brightness < 15.0:
                warnings.append("severely_dark")
            elif brightness > 245.0:
                warnings.append("severely_overexposed")
            if contrast < 8.0:
                warnings.append("very_low_contrast")
            sequence, source_unit, order = _source_metadata(
                spec.key, Path(image_member).stem
            )
            samples.append(
                Sample(
                    source=spec.key,
                    archive=spec.archive,
                    original_split=image_member.split("/", 1)[0],
                    image_member=image_member,
                    label_member=label_member,
                    stem=Path(image_member).stem,
                    extension=Path(image_member).suffix.lower(),
                    source_unit=source_unit,
                    sequence=sequence,
                    order=order,
                    image_bytes=payload,
                    digest=sha256(payload).hexdigest(),
                    width=width,
                    height=height,
                    brightness=brightness,
                    contrast=contrast,
                    sharpness=sharpness,
                    labels=labels,
                    warnings=sorted(set(warnings)),
                )
            )
        orphans = sorted(label_members - expected_labels)
        if orphans:
            raise ValueError(f"{spec.key}: orphan labels: {orphans[:5]}")
    return samples, {
        "archive": str(spec.archive),
        "archive_sha256": sha256(spec.archive.read_bytes()).hexdigest(),
        "crc_ok": True,
        "source_names": list(names),
        "canonical_mapping": spec.mapping,
        "data_yaml": yaml_audit,
        "images": len(samples),
        "boxes": sum(len(sample.labels) for sample in samples),
        "empty_labels": sum(not sample.labels for sample in samples),
        "warnings": sum(bool(sample.warnings) for sample in samples),
        "orphan_labels": 0,
    }


def remove_exact_duplicates(samples: list[Sample]) -> list[dict]:
    corrections: list[dict] = []
    groups: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        groups[sample.digest].append(sample)
    for digest, group in sorted(groups.items()):
        if len(group) == 1:
            continue
        signatures = {sample.label_signature for sample in group}
        representative = min(group, key=lambda sample: (sample.source, sample.image_member))
        equivalent_rounding = all(
            _labels_equivalent(representative, sample) for sample in group
        )
        if len(signatures) != 1 and not equivalent_rounding:
            for sample in group:
                sample.status = "quarantined_label_conflict"
                sample.warnings.append("exact_image_label_conflict")
                corrections.append(
                    {
                        "action": "quarantine",
                        "source": sample.source,
                        "image_member": sample.image_member,
                        "related_sha256": digest,
                        "reason": "identical image bytes have conflicting canonical labels",
                    }
                )
            continue
        for sample in group:
            if sample is representative:
                continue
            sample.status = "excluded_exact_duplicate"
            corrections.append(
                {
                    "action": "exclude",
                    "source": sample.source,
                    "image_member": sample.image_member,
                    "related_sha256": digest,
                    "reason": (
                        f"exact duplicate of {representative.source}:"
                        f"{representative.image_member}"
                        + (
                            "; labels differ only by <=1.1 pixel coordinate rounding"
                            if len(signatures) != 1
                            else ""
                        )
                    ),
                }
            )
    return corrections


def _labels_equivalent(first: Sample, second: Sample) -> bool:
    """Treat subpixel export rounding as the same annotation, never semantic drift."""
    if first.width != second.width or first.height != second.height:
        return False
    first_labels = sorted(
        first.labels, key=lambda item: (item.class_id, item.x, item.y, item.width, item.height)
    )
    second_labels = sorted(
        second.labels, key=lambda item: (item.class_id, item.x, item.y, item.width, item.height)
    )
    if len(first_labels) != len(second_labels):
        return False
    tolerance_x = 1.1 / max(first.width, 1)
    tolerance_y = 1.1 / max(first.height, 1)
    for left, right in zip(first_labels, second_labels):
        if left.class_id != right.class_id:
            return False
        if abs(left.x - right.x) > tolerance_x:
            return False
        if abs(left.width - right.width) > tolerance_x:
            return False
        if abs(left.y - right.y) > tolerance_y:
            return False
        if abs(left.height - right.height) > tolerance_y:
            return False
    return True


def assign_temporal_splits(samples: list[Sample]) -> dict:
    active = [sample for sample in samples if sample.status == "candidate"]
    sequences: dict[str, dict[str, list[Sample]]] = defaultdict(lambda: defaultdict(list))
    for sample in active:
        sequences[sample.sequence][sample.source_unit].append(sample)
    report: dict[str, dict] = {}
    for sequence, units_by_name in sorted(sequences.items()):
        units = sorted(
            units_by_name.values(),
            key=lambda group: (group[0].order, group[0].source_unit),
        )
        count = len(units)
        if count < 20:
            raise ValueError(f"{sequence}: only {count} source frames; safe split impossible")
        train_boundary = max(1, min(count - 2, round(count * 0.80)))
        val_boundary = max(train_boundary + 1, min(count - 1, round(count * 0.90)))
        guard = min(GUARD_SOURCE_UNITS, max(1, count // 50))
        split_units = Counter()
        excluded = 0
        for index, group in enumerate(units):
            if train_boundary - guard <= index < train_boundary + guard:
                split = "excluded_guard"
            elif val_boundary - guard <= index < val_boundary + guard:
                split = "excluded_guard"
            elif index < train_boundary:
                split = "train"
            elif index < val_boundary:
                split = "val"
            else:
                split = "test"
            for sample in group:
                sample.final_split = split
                sample.status = "retained" if split in SPLITS else split
            if split in SPLITS:
                split_units[split] += 1
            else:
                excluded += 1
        report[sequence] = {
            "source_units": count,
            "retained_units": dict(split_units),
            "excluded_guard_units": excluded,
            "guard_units_each_side": guard,
            "train_boundary_index": train_boundary,
            "val_boundary_index": val_boundary,
        }
    return report


def _counts(samples: Iterable[Sample]) -> dict:
    images = Counter()
    boxes = Counter()
    negatives = Counter()
    for sample in samples:
        if sample.status != "retained":
            continue
        images[sample.final_split] += 1
        if not sample.labels:
            negatives[sample.final_split] += 1
        for label in sample.labels:
            boxes[(sample.final_split, CLASS_NAMES[label.class_id])] += 1
    return {
        split: {
            "images": images[split],
            "negative_images": negatives[split],
            "boxes": {name: boxes[(split, name)] for name in CLASS_NAMES},
        }
        for split in SPLITS
    }


def validate_result(samples: list[Sample], counts: dict) -> None:
    retained = [sample for sample in samples if sample.status == "retained"]
    if not retained:
        raise ValueError("no samples retained")
    output_names = [sample.output_stem for sample in retained]
    if len(output_names) != len(set(output_names)):
        raise ValueError("output filename collision")
    digests_by_split: dict[str, set[str]] = defaultdict(set)
    units_by_split: dict[str, set[str]] = defaultdict(set)
    for sample in retained:
        digests_by_split[sample.digest].add(sample.final_split)
        units_by_split[sample.source_unit].add(sample.final_split)
        for label in sample.labels:
            if not 0 <= label.class_id < len(CLASS_NAMES):
                raise ValueError("canonical class ID outside range")
    if any(len(split_set) != 1 for split_set in digests_by_split.values()):
        raise ValueError("exact image duplicate crosses splits")
    if any(len(split_set) != 1 for split_set in units_by_split.values()):
        raise ValueError("one source frame or its augmentations cross splits")
    for split in SPLITS:
        missing = [name for name, value in counts[split]["boxes"].items() if value == 0]
        if missing:
            raise ValueError(f"{split}: missing classes {missing}")


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _contact_sheets(samples: list[Sample], directory: Path) -> int:
    review = [sample for sample in samples if sample.warnings]
    endpoint = [sample for sample in samples if sample.source == "endpoint"]
    pedestrian = [sample for sample in samples if sample.source == "pedestrian"]
    selected: list[Sample] = []
    for group, maximum in ((review, 64), (endpoint, 48), (pedestrian, 48)):
        if not group:
            continue
        step = max(1, len(group) // maximum)
        selected.extend(group[::step][:maximum])
    unique = {f"{sample.source}:{sample.image_member}": sample for sample in selected}
    selected = list(unique.values())
    if not selected:
        return 0
    directory.mkdir(parents=True, exist_ok=True)
    tiles_per_sheet = 20
    for sheet_index in range(0, len(selected), tiles_per_sheet):
        page = selected[sheet_index : sheet_index + tiles_per_sheet]
        canvas = Image.new("RGB", (1000, 4 * 190), "white")
        draw = ImageDraw.Draw(canvas)
        for index, sample in enumerate(page):
            row, column = divmod(index, 5)
            with Image.open(BytesIO(sample.image_bytes)) as opened:
                thumb = opened.convert("RGB")
                thumb.thumbnail((190, 145))
            thumb_draw = ImageDraw.Draw(thumb)
            for label in sample.labels:
                x1 = (label.x - label.width * 0.5) * thumb.width
                y1 = (label.y - label.height * 0.5) * thumb.height
                x2 = (label.x + label.width * 0.5) * thumb.width
                y2 = (label.y + label.height * 0.5) * thumb.height
                thumb_draw.rectangle((x1, y1, x2, y2), outline="lime", width=2)
            x = column * 200 + 5
            y = row * 190 + 5
            canvas.paste(thumb, (x, y))
            draw.text((x, y + 148), f"{sample.source}:{sample.order}", fill="black")
            reason = ",".join(sample.warnings)[:28] or "policy review"
            draw.text((x, y + 163), reason, fill="black")
        canvas.save(directory / f"contact_sheet_{sheet_index // tiles_per_sheet + 1:02d}.jpg")
    return len(selected)


def build_dataset(specs: list[SourceSpec], output: Path) -> dict:
    if output.exists():
        raise FileExistsError(
            f"refusing to overwrite existing output: {output}; choose a new path"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    all_samples: list[Sample] = []
    source_audits = {}
    for spec in specs:
        samples, audit = read_source(spec)
        all_samples.extend(samples)
        source_audits[spec.key] = audit
    corrections = remove_exact_duplicates(all_samples)
    sequence_report = assign_temporal_splits(all_samples)
    counts = _counts(all_samples)
    validate_result(all_samples, counts)

    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staging = Path(temp) / output.name
        for split in SPLITS:
            (staging / "images" / split).mkdir(parents=True)
            (staging / "labels" / split).mkdir(parents=True)
        for sample in all_samples:
            if sample.status != "retained":
                continue
            image_path = staging / "images" / sample.final_split / (
                sample.output_stem + sample.extension
            )
            label_path = staging / "labels" / sample.final_split / (
                sample.output_stem + ".txt"
            )
            image_path.write_bytes(sample.image_bytes)
            label_text = "\n".join(label.line() for label in sample.labels)
            label_path.write_text(label_text + ("\n" if label_text else ""), encoding="utf-8")

        data_yaml = {
            "path": str(output.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(CLASS_NAMES),
            "names": {index: name for index, name in enumerate(CLASS_NAMES)},
        }
        (staging / "data.yaml").write_text(
            yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        mapping = {
            "canonical_names": {index: name for index, name in enumerate(CLASS_NAMES)},
            "sources": {
                spec.key: {
                    "archive": str(spec.archive),
                    "source_names": list(spec.expected_names),
                    "mapping": spec.mapping,
                }
                for spec in specs
            },
            "safety_note": (
                "end_point is the complete sign assembly; it must not be converted "
                "to END_SIGNAL_DOWN, END_SIGNAL_X, or allowed_lane without relabeling "
                "or a separately validated panel classifier."
            ),
        }
        (staging / "class_mapping.yaml").write_text(
            yaml.safe_dump(mapping, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        manifest_rows = [
            {
                "source": sample.source,
                "archive": str(sample.archive),
                "original_split": sample.original_split,
                "image_member": sample.image_member,
                "label_member": sample.label_member,
                "source_unit": sample.source_unit,
                "sequence": sample.sequence,
                "order": sample.order,
                "sha256": sample.digest,
                "width": sample.width,
                "height": sample.height,
                "brightness": f"{sample.brightness:.3f}",
                "contrast": f"{sample.contrast:.3f}",
                "sharpness": f"{sample.sharpness:.3f}",
                "boxes": len(sample.labels),
                "final_split": sample.final_split,
                "status": sample.status,
                "warnings": ";".join(sorted(set(sample.warnings))),
                "output_stem": sample.output_stem if sample.status == "retained" else "",
            }
            for sample in all_samples
        ]
        _write_csv(
            staging / "dataset_manifest.csv",
            manifest_rows,
            list(manifest_rows[0]),
        )
        correction_fields = ["action", "source", "image_member", "related_sha256", "reason"]
        _write_csv(staging / "correction_log.csv", corrections, correction_fields)
        review_rows = []
        for sample in all_samples:
            reasons = list(sample.warnings)
            if sample.source == "endpoint":
                reasons.append("end_point_box_cannot_resolve_DOWN_vs_X")
            if sample.source == "pedestrian":
                reasons.append(
                    "confirm_competition_mannequin_policy_and_unlabelled_human_handlers"
                )
            if reasons:
                review_rows.append(
                    {
                        "source": sample.source,
                        "image_member": sample.image_member,
                        "status": sample.status,
                        "reasons": ";".join(sorted(set(reasons))),
                    }
                )
        _write_csv(
            staging / "review" / "manual_review.csv",
            review_rows,
            ["source", "image_member", "status", "reasons"],
        )
        contact_count = _contact_sheets(all_samples, staging / "review")
        split_report = {
            "policy": (
                "chronological source-frame blocks per recording sequence; all Roboflow "
                "variants of a source frame stay together; boundary guards are excluded"
            ),
            "requested_ratio": {"train": 0.8, "val": 0.1, "test": 0.1},
            "sequences": sequence_report,
            "result": counts,
        }
        (staging / "split_report.json").write_text(
            json.dumps(split_report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        audit = {
            "classes": list(CLASS_NAMES),
            "source_audits": source_audits,
            "raw_images": len(all_samples),
            "raw_boxes": sum(len(sample.labels) for sample in all_samples),
            "retained_images": sum(sample.status == "retained" for sample in all_samples),
            "excluded_exact_duplicates": sum(
                sample.status == "excluded_exact_duplicate" for sample in all_samples
            ),
            "quarantined_label_conflicts": sum(
                sample.status == "quarantined_label_conflict" for sample in all_samples
            ),
            "excluded_guard_images": sum(
                sample.status == "excluded_guard" for sample in all_samples
            ),
            "split_counts": counts,
            "manual_review_rows": len(review_rows),
            "contact_sheet_source_images": contact_count,
            "risks": [
                "The archives contain almost no verified background-only images.",
                "Roboflow exports contain augmented neighboring video frames; the rebuilt split reduces but cannot prove independent capture-session generalization.",
                "pedestrian boxes primarily follow the competition mannequin while nearby human handlers can be unlabelled; this is not a generic person dataset.",
                "end_point labels cover the complete sign assembly and cannot determine DOWN/X or allowed_lane.",
                "Source images are already stretched to 640x640; raw 640x480 frames were not supplied.",
            ],
        }
        (staging / "audit_report.json").write_text(
            json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        report_lines = [
            "# 통합 YOLO 데이터 감사 보고서",
            "",
            f"- 원본 이미지: {audit['raw_images']}",
            f"- 유지 이미지: {audit['retained_images']}",
            f"- 완전 중복 제외: {audit['excluded_exact_duplicates']}",
            f"- 라벨 충돌 격리: {audit['quarantined_label_conflicts']}",
            f"- 경계 guard 제외: {audit['excluded_guard_images']}",
            "",
            "## 클래스별 분할",
            "",
        ]
        for split in SPLITS:
            report_lines.append(
                f"- {split}: images={counts[split]['images']}, "
                + ", ".join(
                    f"{name}={counts[split]['boxes'][name]}" for name in CLASS_NAMES
                )
            )
        report_lines.extend(["", "## 반드시 남은 위험", ""])
        report_lines.extend(f"- {risk}" for risk in audit["risks"])
        report_lines.extend(
            [
                "",
                "`end_point`는 전체 전광판 구조물 클래스다. 현재 라벨만으로는 ",
                "`END_SIGNAL_DOWN`, `END_SIGNAL_X`, `allowed_lane`을 생성할 수 없다.",
                "",
            ]
        )
        (staging / "audit_report.md").write_text(
            "\n".join(report_lines), encoding="utf-8"
        )
        staging.rename(output)
    return audit


def default_specs(arguments: argparse.Namespace) -> list[SourceSpec]:
    return [
        SourceSpec(
            "traffic",
            arguments.traffic_zip,
            ("green", "left", "red", "yellow"),
            {name: name for name in ("green", "left", "red", "yellow")},
        ),
        SourceSpec(
            "greenextra",
            arguments.green_zip,
            ("green_light",),
            {"green_light": "green"},
        ),
        SourceSpec(
            "sobstacle",
            arguments.s_obstacle_zip,
            ("s-oblstacle",),
            {"s-oblstacle": "s_obstacle"},
        ),
        SourceSpec(
            "pedestrian",
            arguments.pedestrian_zip,
            ("pedestrian",),
            {"pedestrian": "pedestrian"},
        ),
        SourceSpec(
            "endpoint",
            arguments.end_point_zip,
            ("first",),
            {"first": "end_point"},
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--traffic-zip",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--s-obstacle-zip",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--pedestrian-zip",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--green-zip",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--end-point-zip",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    arguments = parser.parse_args()
    audit = build_dataset(default_specs(arguments), arguments.output)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
