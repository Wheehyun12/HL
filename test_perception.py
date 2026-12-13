import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import yaml
from PIL import Image

from perception import prepare_integrated_yolo_dataset as prep
from perception.curate_endpoint import prior_assignments, rejection_reason
from perception.train import settings
from perception.evaluate_integrated_yolo import _ordered_names


class PerceptionTests(unittest.TestCase):
    def test_five_archives_to_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = prep.default_specs(type("Inputs", (), dict(
                traffic_zip=root/"traffic.zip", green_zip=root/"green.zip",
                s_obstacle_zip=root/"s.zip", pedestrian_zip=root/"p.zip",
                end_point_zip=root/"e.zip")))
            names = ["video1_f{}", "video2_f{}", "v01_{}_t0", "v02_{}_t0", "-1_{}"]
            for i, spec in enumerate(specs):
                with zipfile.ZipFile(spec.archive, "w") as z:
                    z.writestr("data.yaml", yaml.safe_dump(dict(
                        nc=len(spec.expected_names), names=list(spec.expected_names))))
                    for j in range(40):
                        stem = names[i].format(j)
                        data = io.BytesIO()
                        Image.new("RGB", (32, 32), (i * 40, j * 5, 80)).save(data, "PNG")
                        z.writestr(f"train/images/{stem}.png", data.getvalue())
                        z.writestr(f"train/labels/{stem}.txt", "".join(
                            f"{c} 0.5 0.5 0.25 0.25\n" for c in range(len(spec.expected_names))))
            out = root/"out"
            report = prep.build_dataset(specs, out)
            self.assertEqual(report["raw_images"], 200)
            self.assertGreater(report["excluded_guard_images"], 0)
            self.assertEqual(len(list(out.glob("images/*/*.png"))), report["retained_images"])
            self.assertEqual(len(list(out.glob("labels/*/*.txt"))), report["retained_images"])
            with self.assertRaises(FileExistsError):
                prep.build_dataset(specs, out)

    def test_invalid_boxes(self):
        spec = prep.SourceSpec("traffic", Path("unused"), ("red",), {"red": "red"})
        for line in ("0 nan .5 .2 .2", "1 .5 .5 .1 .1", "0 .5 .5 0 .1", "0 .95 .5 .3 .2"):
            with self.assertRaises(ValueError):
                prep._parse_labels(line, spec, "label.txt", 640, 480)

    def test_augmented_frames_share_identity(self):
        ids = [prep._source_metadata("traffic", f"video1_f12_jpg.rf.{x}")
               for x in ("abc", "def")]
        self.assertEqual(ids[0], ids[1])

    def test_reject_conflicting_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"prior.csv"
            path.write_text("source_family,split\na,train\na,test\n")
            with self.assertRaises(ValueError):
                prior_assignments(path)

    def test_selective_rejection(self):
        review = {"unreadable_arrow_positive_families": {"frame"}}
        self.assertTrue(rejection_reason("frame.rf.abc", {0}, review))
        self.assertFalse(rejection_reason("frame.rf.abc", {1}, review))

    def test_endpoint_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("images", "labels"):
                (root/"train"/folder).mkdir(parents=True)
            for name in ["a.rf.123", "b.rf.456", "endpoint_new"]:
                Image.new("RGB", (32, 32)).save(root/"train/images"/(name+".jpg"))
                (root/"train/labels"/(name+".txt")).write_text("0 .5 .5 .2 .3\n")
            (root/"prior.csv").write_text("source_family,split\na,valid\nb,test\n")
            (root/"review.json").write_text(json.dumps({"wrong_color_label_images":["b.rf.456"]}))
            subprocess.run([sys.executable, "-B", "-m", "perception.curate_endpoint",
                "--source", tmp, "--prior-manifest", str(root/"prior.csv"),
                "--review", str(root/"review.json"), "--output", str(root/"out")],
                check=True, stdout=subprocess.PIPE)
            self.assertTrue((root/"out/valid/images/a.rf.123.jpg").exists())
            self.assertTrue((root/"out/train/labels/endpoint_new.txt").exists())
            self.assertFalse((root/"out/test/images/b.rf.456.jpg").exists())

    def test_model_config(self):
        self.assertEqual(settings()["fliplr"], 0)
        self.assertEqual(_ordered_names({1:"left", 0:"green"}), ("green","left"))
