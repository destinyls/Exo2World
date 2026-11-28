import importlib.util
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/validate_gt_occ_conditions.py"
SPEC = importlib.util.spec_from_file_location("gt_condition_validation", SCRIPT)
validation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validation)


class ConditionMetricsTest(unittest.TestCase):
    def setUp(self):
        self.palette = np.array([[0, 0, 0], [0, 0, 255], [0, 255, 0]], np.uint8)
        self.image = np.zeros((20, 20, 3), np.uint8)
        self.image[4:16, 4:16] = self.palette[1]

    def test_identity(self):
        result, mismatch = validation.metrics(self.image, self.image, self.palette)
        self.assertEqual(result["class_agreement"], 1)
        self.assertEqual(result["foreground_miou"], 1)
        self.assertEqual(result["rgb_mae_0_255"], 0)
        self.assertFalse(mismatch.any())

    def test_one_pixel_mismatch(self):
        changed = self.image.copy()
        changed[10, 10] = self.palette[2]
        result, mismatch = validation.metrics(self.image, changed, self.palette)
        self.assertEqual(int(mismatch.sum()), 1)
        self.assertAlmostEqual(result["class_agreement"], 399 / 400)
        self.assertEqual(result["confusion"][1][2], 1)

    def test_small_codec_color_error_does_not_change_class(self):
        changed = np.clip(self.image.astype(int) + 3, 0, 255).astype(np.uint8)
        result, _ = validation.metrics(self.image, changed, self.palette)
        self.assertGreater(result["rgb_mae_0_255"], 0)
        self.assertEqual(result["class_agreement"], 1)

    def test_different_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            validation.metrics(self.image, self.image[:-1], self.palette)


if __name__ == "__main__":
    unittest.main()
