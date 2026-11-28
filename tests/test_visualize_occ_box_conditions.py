import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
SPEC = importlib.util.spec_from_file_location("visualize_conditions", SCRIPT_DIR / "visualize_occ_box_conditions.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class VisualizeConditionsTest(unittest.TestCase):
    def test_white_box_background_preserves_occ(self):
        occ = np.full((40, 40, 3), (60, 90, 130), dtype=np.uint8)
        box = np.full_like(occ, 255)
        np.testing.assert_array_equal(MODULE.overlay(occ, box), occ)


    def test_overlay_blends_box_without_rescaling_or_registration(self):
        occ = np.full((40, 40, 3), (60, 90, 130), dtype=np.uint8)
        box = np.full_like(occ, 255)
        box[10:30, 10:30] = (120, 40, 80)
        result = MODULE.overlay(occ, box)
        expected = (occ[20, 20] * 0.72 + box[20, 20] * 0.28).astype(np.uint8)
        np.testing.assert_array_equal(result[20, 20], expected)
        np.testing.assert_array_equal(result[:5], occ[:5])
        self.assertEqual(result.shape, occ.shape)


    def test_overlay_rejects_mismatched_dimensions(self):
        with self.assertRaisesRegex(ValueError, "identical shapes"):
            MODULE.overlay(np.zeros((8, 8, 3), np.uint8), np.zeros((7, 8, 3), np.uint8))

    def test_viewer_rejects_ambiguous_frame_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / "meta.json"
            row = {"camera_names": list(MODULE.CAMERAS), "condition_profile": "training_1280",
                   "condition_rendering": "target_intrinsics_direct", "frame_tokens": ["same"] * 81}
            metadata.write_text(json.dumps([row]))
            with self.assertRaisesRegex(ValueError, "81 unique ordered"):
                MODULE.build(root, metadata, root / "output")
            self.assertFalse((root / "output").exists())


    def test_media_validation_decodes_and_rejects_short_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
            self.assertTrue(writer.isOpened())
            writer.write(np.zeros((24, 32, 3), np.uint8))
            writer.release()
            with self.assertRaisesRegex(ValueError, "81 decoded frames, got 1"):
                MODULE.validate_media(path, 32, 24)
            with self.assertRaisesRegex(ValueError, "Unexpected decoded frame size"):
                MODULE.validate_media(path, 64, 24)
