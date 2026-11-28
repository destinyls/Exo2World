from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_generated_rgb_nuscenes_export as fixtures
from data_processing.gt_rgb_nuscenes import (
    GtExportConfig, export_gt_rgb_dataset, validate_gt_rgb_dataset,
)
from data_processing.native_rgb_frames import sha256
from data_processing.virtual_rgb_payload import PrimitiveUnpickler


class GtRgbExportTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.GeneratedRgbNuScenesExportTest()
        self.fixture.setUp()
        self.source, self.output = self.fixture.source, self.fixture.output
        self.image = self.source / "samples/_virtual_blank/1920x1080.png"
        self.image.parent.mkdir(parents=True)
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[:, :, 1] = np.arange(1080, dtype=np.uint16)[:, None] % 256
        cv2.imwrite(str(self.image), frame)
        for directory in ("gts", "gts_0.2"):
            fixtures.write_json(self.source / directory / "occ_meta.json", {"voxel_size": 0.1})
            for i in range(self.fixture.frames):
                path = self.source / directory / "scene-0001" / f"sample-{i}" / "labels.npz"
                path.parent.mkdir(parents=True)
                np.savez_compressed(path, semantics=np.zeros((2, 2, 2), np.uint8))
        self.config = GtExportConfig(self.source, self.output, expected_frames=2, workers=2, devkit_check=False)

    def tearDown(self):
        self.fixture.tearDown()

    def test_real_gt_pixels_intrinsics_indexes_and_source_preserved(self):
        original_hash = sha256(self.image)
        table = self.source / "v1.0-trainval/calibrated_sensor.json"
        table_hash = sha256(table)
        receipt = export_gt_rgb_dataset(self.config)
        self.assertEqual(receipt["validation"]["gt_image_count"], 8)
        self.assertTrue(receipt["gt_rgb_available"])
        self.assertEqual(receipt["rgb_source"], "gt")
        self.assertFalse((self.output / "virtual_nuscenes_meta.json").exists())
        self.assertEqual(sha256(self.image), original_hash)
        self.assertEqual(sha256(table), table_hash)
        with (self.output / "nuscenes_style_infos_train.pkl").open("rb") as stream:
            info = PrimitiveUnpickler(stream).load()
        camera = info["infos"][0]["cams"]["CAM_FRONT"]
        np.testing.assert_allclose(camera["intrinsic"], [[1000*2/3, 0, 640], [0, 1000*2/3, 352], [0, 0, 1]])
        self.assertEqual(camera, info["infos"][0]["camera_sensor"]["CAM_FRONT"])
        frame = cv2.imread(str(self.output / camera["img_path"]))
        expected = cv2.resize(cv2.imread(str(self.image)), (1280, 720), interpolation=cv2.INTER_AREA)[8:712]
        self.assertEqual(frame.shape, (704, 1280, 3))
        self.assertLess(float(np.abs(frame.astype(float)-expected.astype(float)).mean()), 2)
        for name in ("ego_pose", "sample_annotation", "sample", "instance"):
            self.assertEqual(json.loads((self.source / "v1.0-trainval" / f"{name}.json").read_text()),
                             json.loads((self.output / "v1.0-trainval" / f"{name}.json").read_text()))

    def test_source_output_guard_and_no_clobber(self):
        for output in (self.source, self.source / "child", self.source.parent):
            with self.assertRaisesRegex(ValueError, "outside"):
                export_gt_rgb_dataset(replace(self.config, output_root=output))
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            export_gt_rgb_dataset(self.config)

    def test_native_dimensions_guard_prevents_double_scaling(self):
        path = self.source / "v1.0-trainval/sample_data.json"
        rows = json.loads(path.read_text())
        rows[1]["width"] = 1280
        fixtures.write_json(path, rows)
        with self.assertRaisesRegex(ValueError, "second transform"):
            export_gt_rgb_dataset(self.config)
        self.assertFalse(self.output.exists())

    def test_failed_conversion_can_resume_without_publishing_partial_dataset(self):
        with patch("data_processing.gt_rgb_nuscenes.convert_image", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                export_gt_rgb_dataset(self.config)
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, "--resume"):
            export_gt_rgb_dataset(self.config)
        self.assertEqual(export_gt_rgb_dataset(replace(self.config, resume=True))["status"], "complete")
        self.assertFalse((self.output / "FAILED.json").exists())

    def test_resume_rejects_changed_metadata(self):
        with patch("data_processing.gt_rgb_nuscenes.convert_image", side_effect=RuntimeError("stop")):
            with self.assertRaises(RuntimeError):
                export_gt_rgb_dataset(self.config)
        path = self.source / "v1.0-trainval/ego_pose.json"
        rows = json.loads(path.read_text())
        rows[0]["translation"][0] = 99
        fixtures.write_json(path, rows)
        with self.assertRaisesRegex(ValueError, "identical export inputs"):
            export_gt_rgb_dataset(replace(self.config, resume=True))

    def test_detects_corrupt_rgb_and_gt_metadata(self):
        export_gt_rgb_dataset(self.config)
        path = self.output / "samples/CAM_FRONT/sd-CAM_FRONT-0.jpg"
        path.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate_gt_rgb_dataset(self.output, expected_frames=2, devkit_check=False)

    def test_pilot_selection_and_unknown_scene(self):
        result = export_gt_rgb_dataset(replace(self.config, scene_names=("scene-0001",)))
        self.assertEqual(result["validation"]["scene_count"], 1)
        with self.assertRaisesRegex(ValueError, "Unknown GT scenes"):
            export_gt_rgb_dataset(replace(self.config, output_root=self.output.parent / "other", scene_names=("missing",)))

    def test_unhandled_2d_annotations_are_not_silently_copied(self):
        fixtures.write_json(self.source / "v1.0-trainval/annotations.json", {
            "scene_infos": {"scene-0001": {"sample-0": {"bboxes2d": [[0, 0, 100, 100]]}}}})
        with self.assertRaisesRegex(ValueError, "Unsupported source pixel fields"):
            export_gt_rgb_dataset(self.config)


if __name__ == "__main__":
    unittest.main()
