import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stabilize_virtual_stationary import (
    inverse_index_transform,
    reference_index,
    regrid,
)


def pose(translation=(0, 0, 0), yaw=0):
    q = Rotation.from_euler("z", yaw, degrees=True).as_quat()[[3, 0, 1, 2]]
    return {"translation": list(translation), "rotation": q.tolist()}


class StationaryStabilizationTest(unittest.TestCase):
    def test_identity_preserves_all_labels(self):
        labels = np.random.default_rng(43).integers(0, 18, (12, 12, 8), dtype=np.uint8)
        actual = regrid(labels, pose(), pose(), np.array([-4., -4., -2.]), np.ones(3))
        np.testing.assert_array_equal(actual, labels)

    def test_translation_retains_world_position_of_dynamic_object(self):
        labels = np.full((8, 8, 8), 17, dtype=np.uint8)
        labels[2, 3, 4] = 4
        actual = regrid(labels, pose((1, 0, 0)), pose(), np.zeros(3), np.ones(3))
        self.assertEqual(actual[3, 3, 4], 4)
        self.assertEqual(actual[2, 3, 4], 17)
        self.assertTrue((actual[0] == 17).all())

    def test_inverse_mapping_matches_world_coordinates_and_half_voxels(self):
        origin = np.array([-4., -7., -2.])
        resolution = np.array([.1, .2, .3])
        source, target = pose((.4, 2, .1), 13), pose((-1, .3, 2), -8)
        matrix, offset = inverse_index_transform(source, target, origin, resolution)
        index = np.array([4., 11., 6.])
        p_source = origin + (matrix @ index + offset + .5) * resolution
        p_target = origin + (index + .5) * resolution
        def world(p, frame):
            q = np.asarray(frame["rotation"])[[1, 2, 3, 0]]
            return Rotation.from_quat(q).apply(p) + frame["translation"]
        np.testing.assert_allclose(world(p_source, source), world(p_target, target), atol=1e-10)

    def test_moving_scene_rejected(self):
        with self.assertRaisesRegex(ValueError, "stationary pose bounds"):
            reference_index([pose((i, 0, 0)) for i in range(8)], .25, 5)

    def test_quaternion_sign_does_not_change_reference(self):
        poses = [pose((.005 * i, 0, 0), .1 * i) for i in range(5)]
        first, _ = reference_index(poses, .25, 5)
        poses[1]["rotation"] = (-np.asarray(poses[1]["rotation"])).tolist()
        second, _ = reference_index(poses, .25, 5)
        self.assertEqual(first, second)

    def test_invalid_labels_rejected(self):
        with self.assertRaisesRegex(ValueError, "uint8"):
            regrid(np.zeros((2, 2, 2)), pose(), pose(), np.zeros(3), np.ones(3))

    def test_real_rotation_rejected(self):
        with self.assertRaisesRegex(ValueError, "stationary pose bounds"):
            reference_index([pose(yaw=angle) for angle in (0, 15, 30)], .25, 5)

    def test_audit_can_measure_motion_without_disabling_stabilization_guard(self):
        poses = [pose((i, 0, 0)) for i in range(8)]
        _, metrics = reference_index(poses, .25, 5, enforce_bounds=False)
        self.assertGreater(metrics['max_translation_from_anchor_m'], .25)
        with self.assertRaisesRegex(ValueError, "stationary pose bounds"):
            reference_index(poses, .25, 5)

    def test_dynamic_motion_is_not_frozen(self):
        first = np.full((8, 8, 8), 17, dtype=np.uint8)
        second = first.copy()
        first[2, 3, 4], second[3, 3, 4] = 4, 4
        a = regrid(first, pose((1, 0, 0)), pose(), np.zeros(3), np.ones(3))
        b = regrid(second, pose((1, 0, 0)), pose(), np.zeros(3), np.ones(3))
        self.assertEqual(a[3, 3, 4], 4)
        self.assertEqual(b[4, 3, 4], 4)
        self.assertEqual(b[3, 3, 4], 17)


if __name__ == "__main__":
    unittest.main()
