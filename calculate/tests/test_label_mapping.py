"""Data contract checks: source IDs, signed ignore and model channel order."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from calculate.data import PROJECT, load_config, map_gt_labels, read_prediction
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
