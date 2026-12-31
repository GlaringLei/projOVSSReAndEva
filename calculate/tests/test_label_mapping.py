"""Data contract checks: source IDs, signed ignore and model channel order."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from calculate.data import PROJECT, load_config, load_index, map_gt_labels, read_prediction
from calculate.metrics import MetricEvaluator


class LabelMappingTests(unittest.TestCase):
    def test_three_dataset_vocabularies(self):
        for name, source, expected in [
                ("voc2012", [0, 1, 20, 255], [0, 1, 20, -1]),
                ("scannet25k", [0, 1, 40], [-1, 0, 39]),
                ("pcontext59", [0, 1, 21, 56, 59], [-1, 0, 20, 55, 58])]:
            with self.subTest(dataset=name):
                config = load_config(PROJECT / f"calculate/configs/{name}.json")
                mapped = map_gt_labels(config, np.array([source], dtype=np.uint16))
                self.assertEqual(mapped.dtype, np.dtype("int32"))
                np.testing.assert_array_equal(mapped, [expected])
                self.assertEqual(config["ignore_index"], -1)
        pc = load_config(PROJECT / "calculate/configs/pcontext59.json")
        self.assertEqual(pc["classes"][20], "bag")
        self.assertEqual(pc["classes"][55], "wall")

    def test_ade20k_nb_labels_and_index(self):
        config = load_config(PROJECT / "calculate/configs/ade20k_nb.json")
        self.assertEqual(len(config["classes"]), 150)
        self.assertNotIn("background", config["classes"])
        self.assertEqual(config["classes"][0], "wall")
        self.assertEqual(config["classes"][44], "chest of drawers")
        self.assertEqual(config["classes"][149], "flag")
        self.assertEqual(config["source_ignore_ids"], [0])
        self.assertEqual(config["ignore_index"], -1)
        raw = np.arange(151, dtype=np.uint8).reshape(1, -1)
        mapped = map_gt_labels(config, raw)
        self.assertEqual(mapped.dtype, np.int32)
        np.testing.assert_array_equal(mapped, raw.astype(np.int32) - 1)
        for invalid in (151, 255):
            with self.assertRaisesRegex(ValueError, "unexpected source labels"):
                map_gt_labels(config, np.array([[invalid]], dtype=np.uint8))

        rows = load_index(config)
        self.assertEqual(len(rows), 2000)
        for i, row in enumerate(rows, 1):
            sid = f"ADE_val_{i:08d}"
            self.assertEqual(row["id"], sid)
            self.assertEqual(row["image"], f"images/validation/{sid}.jpg")
            self.assertEqual(row["gt"], f"annotations/validation/{sid}.png")
            self.assertEqual(row["prediction"], f"{sid}.png")

    def test_cityscapes19_train_ids_and_index(self):
        config = load_config(PROJECT / "calculate/configs/cityscapes19.json")
        self.assertEqual(config["classes"], [
            "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
            "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
            "truck", "bus", "train", "motorcycle", "bicycle",
        ])
        self.assertEqual(config["source_ignore_ids"], [255])
        ids = list(range(19))
        raw = np.array([ids + [255]], dtype=np.uint8)
        mapped = map_gt_labels(config, raw)
        self.assertEqual(mapped.dtype, np.int32)
        np.testing.assert_array_equal(mapped, [ids + [-1]])
        with self.assertRaisesRegex(ValueError, "unexpected source labels"):
            map_gt_labels(config, np.array([[19]], dtype=np.uint8))

        split = PROJECT / "1 preprocess/cityscapes19/val.txt"
        samples = split.read_text(encoding="ascii").splitlines()
        rows = load_index(config)
        self.assertEqual([row["id"] for row in rows], samples)
        self.assertEqual(samples, sorted(set(samples)))
        self.assertEqual(Counter(sid.split("/")[0] for sid in samples),
                         {"frankfurt": 267, "lindau": 59, "munster": 174})
        for row in rows:
            sid = row["id"]
            self.assertEqual(row["image"], f"leftImg8bit/val/{sid}_leftImg8bit.png")
            self.assertEqual(row["gt"], f"gtFine/val/{sid}_gtFine_labelTrainIds.png")
            self.assertEqual(row["prediction"], f"{sid}.png")

    def test_coco_prepared_labels(self):
        stuff = load_config(PROJECT / "calculate/configs/coco_stuff171.json")
        objects = load_config(PROJECT / "calculate/configs/coco_object81.json")
        self.assertEqual(stuff["classes"][0], "person")
        self.assertEqual(stuff["classes"][79:81], ["toothbrush", "banner"])
        self.assertEqual(stuff["classes"][-1], "wood")
        self.assertEqual(objects["classes"], ["background"] + stuff["classes"][:80])
        for config, count, ignored in [(stuff, 171, [255]), (objects, 81, [])]:
            with self.subTest(dataset=config["dataset"]):
                self.assertEqual(config["ignore_index"], -1)
                self.assertEqual(config["source_ignore_ids"], ignored)
                ids = list(range(count))
                gt = map_gt_labels(config, np.array([ids + ignored], dtype=np.uint8))
                self.assertEqual(gt.dtype, np.int32)
                np.testing.assert_array_equal(gt, [ids + [-1] * len(ignored)])
                with self.assertRaisesRegex(ValueError, "unexpected source labels"):
                    map_gt_labels(config, np.array([[count]], dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "unexpected source labels"):
            map_gt_labels(objects, np.array([[255]], dtype=np.uint8))

    def test_coco_fixed_indices(self):
        split = PROJECT / "1 preprocess/COCO2017/val2017.txt"
        ids = split.read_text(encoding="ascii").splitlines()
        self.assertEqual(len(ids), 5000)
        self.assertIn("000000025593", ids)  # COCO-Object 纯背景图
        for name, folder in [("coco_stuff171", "coco_stuff_processed"),
                             ("coco_object81", "coco_object_processed")]:
            with self.subTest(dataset=name):
                config = load_config(PROJECT / f"calculate/configs/{name}.json")
                rows = load_index(config)
                self.assertEqual([r["id"] for r in rows], ids)
                for row in rows:
                    sid = row["id"]
                    self.assertEqual(row["image"], f"raw/val2017/{sid}.jpg")
                    self.assertEqual(row["gt"], f"{folder}/masks/val/{sid}.png")
                    self.assertEqual(row["prediction"], f"{sid}.png")

    def test_large_vocabulary_preserves_255_and_458(self):
        config = dict(classes=[str(i) for i in range(459)], source_label_ids=list(range(1, 460)),
                      allowed_source_ids=list(range(460)), ignore_index=-1)
        raw = np.array([[0, 1, 255, 256, 459]], dtype=np.uint16)
        np.testing.assert_array_equal(map_gt_labels(config, raw), [[-1, 0, 254, 255, 458]])
        with self.assertRaisesRegex(ValueError, "unexpected source labels"):
            map_gt_labels(config, np.array([[460]], dtype=np.uint16))

    def test_config_rejects_unaccounted_or_overlapping_source_ids(self):
        base = json.loads((PROJECT / "calculate/configs/voc2012.json").read_text())
        for ignored in [[], [0, 255], [255, 255]]:
            config = dict(base, source_ignore_ids=ignored)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "partition"):
                    load_config(path)

    def test_uint16_prediction_io_preserves_model_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            pred = np.array([[0, 255, 458]], dtype=np.uint16)
            Image.fromarray(pred).save(Path(folder) / "pred.png")
            read = read_prediction(folder, {"id": "sample", "prediction": "pred.png"}, pred.shape)
            np.testing.assert_array_equal(read, pred)

    def test_all_metrics_keep_large_ids_and_reject_prediction_ignore(self):
        gt = np.zeros((32, 32), dtype=np.int32)
        gt[:, 12:22] = 255
        gt[:, 22:] = 299
        gt[:2, :] = -1
        pred = np.where(gt == -1, 0, gt)
        metric = MetricEvaluator([str(i) for i in range(300)], ignore_index=-1)
        metric.update(pred, gt)
        result = metric.result(metric.classes)
        self.assertEqual(result["summary"]["mIoU"], 1.0)
        for class_id in [255, 299]:
            self.assertGreater(result["per_class"][class_id]["intersection"], 0)
            self.assertEqual(result["per_class"][class_id]["IoU"], 1.0)
        pred[10, 10] = -1
        with self.assertRaises(ValueError):
            metric.update(pred, gt)


if __name__ == "__main__":
    unittest.main()
