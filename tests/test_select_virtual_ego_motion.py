import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from select_virtual_ego_motion import select, trajectory_metrics


def frame(index, x, angle=0):
    radians = math.radians(angle)/2
    return {'timestamp': index*100000, 'translation': [x, 0, 0],
            'rotation': [math.cos(radians), 0, 0, math.sin(radians)],
            'sample_token': str(index), 'ego_pose_token': 'pose-'+str(index)}


class EgoMotionTest(unittest.TestCase):
    def test_distance_duration_and_speed(self):
        result = trajectory_metrics([frame(i, i*.5) for i in range(81)])
        self.assertAlmostEqual(result['path_length_m'], 40)
        self.assertAlmostEqual(result['net_displacement_m'], 40)
        self.assertEqual(result['duration_s'], 8)
        self.assertEqual(result['mean_speed_mps'], 5)
        self.assertEqual(result['moving_interval_fraction'], 1)

    def test_yaw_wrap_is_not_a_full_turn(self):
        result = trajectory_metrics([frame(0, 0, 179), frame(1, .1, -179)])
        self.assertAlmostEqual(result['yaw_net_deg'], 2)
        self.assertAlmostEqual(result['yaw_total_deg'], 2)

    def test_stationary_ego_cannot_be_selected(self):
        row = {'ego_motion': trajectory_metrics([frame(i, 0) for i in range(81)])}
        with self.assertRaisesRegex(ValueError, 'No actual moving'):
            select([row])

    def test_invalid_timestamp_or_quaternion_rejected(self):
        with self.assertRaisesRegex(ValueError, 'increase strictly'):
            trajectory_metrics([frame(0, 0), frame(0, 1)])
        invalid = frame(1, 1)
        invalid['rotation'] = [0, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, 'Zero ego'):
            trajectory_metrics([frame(0, 0), invalid])

    def test_roles_keep_original_scene_mapping(self):
        rows = []
        for index, yaw in ((20, 1), (30, 80), (40, -85)):
            rows.append({'renderer_scene_index': index,
                         'ego_motion': trajectory_metrics([frame(i, i*.2, yaw*i/80) for i in range(81)])})
        result = select(rows)
        self.assertEqual([row['renderer_scene_index'] for row in result['scenes']], [20, 30, 40])
        self.assertEqual(len(result['scenes']), 3)


if __name__ == '__main__':
    unittest.main()
