"""模拟图只保留原 GT 的 ignore，真实模型仍须预测每个像素。"""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from calculate.data import read_simulation_prediction
from calculate.third_party_process.scripts.boundary_iou import BoundaryIoUEvaluator
from calculate.third_party_process.tests.simulate_boundary_predictions import (
    generate_prediction_cases, save_prediction_labels)


class SimulationIgnoreTests(unittest.TestCase):
    def test_zero_can_be_foreground_or_background(self):
        gt = np.array([[-1, 0, 0, 0, 1, -1]], dtype=np.int32)
        for bg, missing in [(None, [-1, 1, 1, 1, 1, -1]), (0, [-1, 0, 0, 0, 0, -1])]:
            cases = generate_prediction_cases(gt.copy(), 3, background_id=bg)
            np.testing.assert_array_equal(cases["reference_prediction"], gt)
            np.testing.assert_array_equal(cases["target_missing"], [missing])
            for name, pred in cases.items():
                with self.subTest(background=bg, case=name):
                    np.testing.assert_array_equal(pred == -1, gt == -1)
                    self.assertTrue(np.all((pred[gt >= 0] >= 0) & (pred[gt >= 0] < 3)))

    def test_shift_and_fill_never_hide_valid_pixels(self):
        gt = np.array([[-1, 0, 0, -1, 0]])
        cases = generate_prediction_cases(gt, 20, target_class_id=0, fill_class_id=19,
                                          small_shift=1)
        np.testing.assert_array_equal(cases["small_shift"], [[-1, 19, 0, -1, 19]])
        np.testing.assert_array_equal(cases["all_fill_class"], [[-1, 19, 19, -1, 19]])
        empty = np.full((5, 5), -1)
        for result in generate_prediction_cases(empty, 20).values():
            np.testing.assert_array_equal(result, empty)

    def test_png_roundtrip_and_ignore_mismatch(self):
        row = dict(id="test", prediction="test.png")
        for n in [20, 256]:
            with tempfile.TemporaryDirectory() as directory:
                config = dict(classes=list(range(n)), ignore_index=-1)
                gt = np.array([[-1, 0, n - 1]], dtype=np.int32)
                path = Path(directory) / row["prediction"]
                save_prediction_labels(path, gt, n, gt.shape)
                decoded = read_simulation_prediction(directory, row, gt, config)
                np.testing.assert_array_equal(decoded, gt)
                with self.assertRaisesRegex(ValueError, "ignore"):
                    read_simulation_prediction(directory, row, gt[:, ::-1], config)

    def test_boundary_requires_explicit_simulation_and_exact_mask(self):
        gt = np.zeros((20, 20), dtype=np.int32)
        gt[:3] = -1
        evaluator = BoundaryIoUEvaluator(["a", "b"], ignore_index=-1)
        with self.assertRaises(ValueError):
            evaluator.update(gt, gt)
        with self.assertRaises(ValueError):
            evaluator.update(np.roll(gt, 1, axis=0), gt, simulation=True)
        evaluator.update(gt, gt, simulation=True)
        result = evaluator.result()
        self.assertEqual(result["supported_class_ids"], [0])
        self.assertEqual(result["summary"]["mBoundaryIoU"], 1)
