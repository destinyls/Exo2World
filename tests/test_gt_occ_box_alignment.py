import importlib.util
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts/check_gt_occ_box_alignment.py"
SPEC = importlib.util.spec_from_file_location("check_gt_occ_box_alignment", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_alignment_metrics_exact_match():
    labels = np.zeros((7, 7), dtype=np.uint8)
    labels[2:5, 2:5] = 4
    box = labels == 4
    result = MODULE.alignment_metrics(labels, box, {4})
    assert result["strict_iou"] == 1.0
    assert result["tolerance"]["8"]["f1"] == 1.0


def test_alignment_metrics_reports_tolerant_shift():
    labels = np.zeros((40, 40), dtype=np.uint8)
    labels[10:20, 10:20] = 4
    box = np.zeros_like(labels, dtype=bool)
    box[10:20, 14:24] = True
    result = MODULE.alignment_metrics(labels, box, {4})
    assert result["box_on_expected_occ"] == 0.6
    assert result["tolerance"]["4"]["box_on_expected_occ"] == 1.0
    assert result["tolerance"]["4"]["expected_occ_near_box"] == 1.0


def test_alignment_metrics_uses_only_expected_classes():
    labels = np.full((8, 8), 15, dtype=np.uint8)
    labels[2:6, 2:6] = 4
    box = np.ones_like(labels, dtype=bool)
    result = MODULE.alignment_metrics(labels, box, {4})
    assert result["expected_occ_pixels"] == 16
    assert result["box_on_expected_occ"] == 0.25


def test_decode_occ_labels_does_not_overflow_color_distance():
    palette = np.array([[255, 120, 50], [0, 255, 255], [0, 0, 0]], dtype=np.uint8)
    image = np.array([[[0, 255, 255], [255, 120, 50]]], dtype=np.uint8)
    decoded = MODULE.decode_occ_labels(image, palette)
    np.testing.assert_array_equal(decoded, [[1, 0]])
