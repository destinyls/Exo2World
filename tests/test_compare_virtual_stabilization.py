import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_virtual_stabilization import (
    SEMANTIC_COLORS,
    compare_frames,
    labels,
    pose_chart,
)


class StabilizationComparisonTest(unittest.TestCase):
    def test_palette_decodes_rgb_written_as_bgr(self):
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        frame[:] = SEMANTIC_COLORS[13, ::-1]
        self.assertTrue((labels(frame) == 13).all())

    def test_common_background_mask_and_dynamic_exclusion(self):
        base = np.full((50, 50), 13, dtype=np.uint8)
        changed = base.copy()
        changed[20, 20] = 14
        result = compare_frames([base, base], [changed, base])
        self.assertEqual(result['before_changed'], 1)
        self.assertEqual(result['after_changed'], 0)
        moving = base.copy()
        moving[20, 20] = 4
        result = compare_frames([base, moving], [changed, moving])
        self.assertEqual(result['before_changed'], 0)

    def test_disappearing_static_surface_counts_as_change(self):
        base = np.full((20, 20), 13, dtype=np.uint8)
        blank = np.zeros_like(base)
        result = compare_frames([base, base], [base, blank])
        self.assertEqual(result['background_pixels'], 400)
        self.assertEqual(result['after_changed'], 400)

    def test_reference_line_is_not_verification_of_corrected_poses(self):
        poses = [{"token": str(i), "timestamp": i * 100000, "translation": [0, 0, 0],
                  "rotation": [1, 0, 0, 0]} for i in range(3)]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, corrected = root / "before.json", root / "after.json"
            original.write_text(json.dumps(poses))
            result = pose_chart(original, root / "chart.png")
            self.assertEqual(result["after_pose_verification"], "not_provided")
            self.assertNotIn("after_translation_range_xyz_m", result)
            corrected.write_text(json.dumps(poses))
            result = pose_chart(original, root / "chart.png", corrected)
            self.assertTrue(result["after_exact_pose_constant"])
            self.assertEqual(result["after_rotation_from_anchor_deg"], 0)
            poses[1]["translation"] = [.0001, 0, 0]
            corrected.write_text(json.dumps(poses))
            result = pose_chart(original, root / "chart.png", corrected)
            self.assertFalse(result["after_exact_pose_constant"])
            self.assertEqual(result["after_translation_range_xyz_m"], [.0001, 0, 0])

    def test_corrected_pose_frame_identity_must_match(self):
        pose = {"token": "before", "timestamp": 0, "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, corrected = root / "before.json", root / "after.json"
            original.write_text(json.dumps([pose]))
            corrected.write_text(json.dumps([dict(pose, token="wrong")]))
            with self.assertRaisesRegex(ValueError, "tokens and timestamps"):
                pose_chart(original, root / "chart.png", corrected)


if __name__ == '__main__':
    unittest.main()
