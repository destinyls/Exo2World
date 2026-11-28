import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_gt_box_conditions import box_metrics


class BoxConditionMetricsTest(unittest.TestCase):
    def setUp(self):
        self.blank = np.full((20, 20, 3), 255, np.uint8)
        self.reference = self.blank.copy()
        self.reference[4:10, 4:10] = [90, 130, 100]

    def test_empty_views_do_not_produce_perfect_iou(self):
        self.assertIsNone(box_metrics(self.blank, self.blank)["foreground_iou"])

    def test_identity(self):
        result = box_metrics(self.reference, self.reference)
        self.assertEqual(result["foreground_iou"], 1)
        self.assertEqual(result["foreground_rgb_mae"], 0)

    def test_shift_uses_foreground_not_background_agreement(self):
        candidate = self.blank.copy()
        candidate[4:10, 5:11] = [90, 130, 100]
        result = box_metrics(self.reference, candidate)
        self.assertAlmostEqual(result["foreground_iou"], 30 / 42)

    def test_compressed_white_is_not_foreground(self):
        compressed = np.full_like(self.blank, 250)
        self.assertIsNone(box_metrics(compressed, self.blank)["foreground_iou"])

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            box_metrics(self.reference, self.reference[:-1])


if __name__ == "__main__":
    unittest.main()
