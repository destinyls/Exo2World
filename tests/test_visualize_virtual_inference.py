import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import visualize_virtual_inference as viewer


class VirtualInferenceViewerTest(unittest.TestCase):
    def scene(self, root):
        scene = root / 'scene000'
        (scene / 'conditions').mkdir(parents=True)
        (scene / 'exitcode').write_text('0\n')
        row = {'camera_names': list(viewer.CAMERAS), 'scene_token': 'scene-token',
               'scene_name': 'scene-name', 'frame_tokens': [f'token-{i}' for i in range(81)],
               'condition_profile': 'training_1280', 'condition_rendering': 'target_intrinsics_direct',
               'text': 'A road scene.'}
        for camera in viewer.CAMERAS:
            row['control_file_path_' + camera] = camera + '_occ.mp4'
            row['box_control_file_path_' + camera] = camera + '_box.mp4'
        meta = scene / 'conditions/meta_single_frame_occ_box_prompt.json'
        meta.write_text(json.dumps([row]))
        manifest = {'metadata_row': row, 'num_inference_steps': 50, 'prompt_condition': 'on',
                    'metadata_sha256': viewer.digest(meta),
                    'inputs': [{'path': str(i) + '.mp4', 'sha256': 'known'} for i in range(8)]}
        (scene / 'inference_manifest.json').write_text(json.dumps(manifest))
        (scene / 'output_receipt.json').write_text(json.dumps(
            {'outputs': [{'path': camera + '.mp4', 'sha256': 'known'} for camera in viewer.CAMERAS]}))
        return scene, manifest

    def test_media_checksum_readback_and_full_count(self):
        with tempfile.TemporaryDirectory() as directory:
            scene, _ = self.scene(Path(directory))
            with patch.object(viewer, 'validate_media', return_value={'sha256': 'known'}) as check:
                _, records = viewer.verify_scene(scene)
                self.assertEqual(len(records), 12)
                self.assertEqual(check.call_count, 12)
            with patch.object(viewer, 'validate_media', return_value={'sha256': 'wrong'}):
                with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
                    viewer.verify_scene(scene)

    def test_failed_task_is_not_presented_as_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            scene, _ = self.scene(Path(directory))
            (scene / 'exitcode').write_text('1\n')
            with self.assertRaisesRegex(ValueError, 'Incomplete inference'):
                viewer.verify_scene(scene)

    def test_duplicate_tokens_rejected_before_media_work(self):
        with tempfile.TemporaryDirectory() as directory:
            scene, manifest = self.scene(Path(directory))
            manifest['metadata_row']['frame_tokens'] = ['same'] * 81
            (scene / 'inference_manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'unique ordered'):
                viewer.verify_scene(scene)

    def test_outputs_are_separate_and_no_placeholder_gt_link(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene, manifest = self.scene(root)
            data = viewer.page_data(root, [scene], [manifest])[0]
            stream = data['streams']['CAM_FRONT']
            self.assertIn('output/sample_000000/CAM_FRONT.mp4', stream['generated'])
            self.assertIn('media/scene000/CAM_FRONT_occ.mp4', stream['occ'])
            self.assertIn('conditions/CAM_FRONT_occ.mp4', stream['raw_occ'])
            self.assertNotIn('gt', stream)
            self.assertEqual(data['sample_tokens'][40], 'token-40')

    def test_existing_results_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(FileExistsError, 'Refusing to replace'):
                viewer.build(root, root)

    def test_motion_is_visible_and_frame_order_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene, manifest = self.scene(root)
            manifest['ego_motion'] = {'path_length_m': 20, 'moving_interval_fraction': 1,
                'net_displacement_m': 19, 'yaw_net_deg': 5,
                'trajectory': [{'sample_token': token, 'relative_xy_m': [index*.25, 0]}
                               for index, token in enumerate(manifest['metadata_row']['frame_tokens'])]}
            data = viewer.page_data(root, [scene], [manifest])[0]
            self.assertEqual(data['motion']['path_length_m'], 20)
            self.assertNotIn('trajectory', data['motion'])
            self.assertEqual(data['trajectory_image'], 'media/scene000/ego_trajectory.png')
            viewer.trajectory_image(manifest['ego_motion'], root / 'trajectory.png')
            self.assertEqual(viewer.cv2.imread(str(root / 'trajectory.png')).shape, (360, 640, 3))
            manifest['ego_motion']['trajectory'].reverse()
            (scene / 'inference_manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'Invalid moving-ego'):
                viewer.verify_scene(scene)


if __name__ == '__main__':
    unittest.main()
