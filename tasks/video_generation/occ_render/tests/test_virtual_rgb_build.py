from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest import mock
from PIL import Image

import numpy as np

REPOSITORY = next(parent for parent in Path(__file__).resolve().parents
                  if (parent / "scripts/build_virtual_rgb_dataset.py").is_file())
sys.path.insert(0, str(REPOSITORY / "scripts"))
from test_generated_rgb_nuscenes_export import GeneratedRgbNuScenesExportTest
from generated_rgb_nuscenes import export_generated_rgb_dataset, export_lock, validate_generated_rgb_dataset
from native_rgb_frames import CAMERAS, finish_manifest, save_camera_frames, sha256
from virtual_rgb_payload import PrimitiveUnpickler
from build_virtual_rgb_dataset import select_pilot


class VirtualRgbBuildTest(GeneratedRgbNuScenesExportTest):
    def native_manifest(self):
        mapping = {"scene_token": "scene-token", "scene_name": "scene-0001",
                   "camera_names": list(CAMERAS), "sample_tokens": [f"sample-{i}" for i in range(self.frames)],
                   "sample_data_tokens": {camera: [f"sd-{camera}-{i}" for i in range(self.frames)] for camera in CAMERAS},
                   "width": self.target_width, "height": self.target_height, "fps": 10}
        frame_map = self.root / "frame_map.json"
        frame_map.write_text(json.dumps(mapping))
        root = self.root / "native"
        for camera in CAMERAS:
            frames, _ = self._video_reader(self.root / f"{camera}.mp4")
            save_camera_frames(root, mapping, camera, frames)
        entry = finish_manifest(root, mapping, frame_map)
        self.manifest.write_text(json.dumps(entry) + "\n")
        return entry

    def add_occ(self):
        for directory in ("gts", "gts_0.2"):
            root = self.source / directory
            root.mkdir()
            (root / "occ_meta.json").write_text(json.dumps({"resolution": 0.1 if directory == "gts" else 0.2}))
            for index in range(self.frames):
                path = root / "scene-0001" / f"sample-{index}" / "labels.npz"
                path.parent.mkdir(parents=True)
                np.savez_compressed(path, semantics=np.zeros((2, 2, 2), dtype=np.uint8))

    def test_native_full_export_preserves_rgb_occ_pose_and_builds_indexes(self):
        entry = self.native_manifest()
        self.add_occ()
        old = {f"sample-{i}": {"cams": {"legacy": "blank/1920"}, "camera_sensor": {},
                               "platform_lidar_point_counts": {"1": 123}} for i in range(self.frames)}
        (self.version_root / "annotations.json").write_text(json.dumps({
            "train_split": ["scene-0001"], "val_split": [], "test_split": [], "scene_infos": {"scene-0001": old}}))
        config = replace(self._config(), copy_occ_data=True, rebuild_infos=True)
        before = {str(path): sha256(path) for path in self.source.rglob("*") if path.is_file()}
        receipt = export_generated_rgb_dataset(config)
        self.assertEqual(6, receipt["occ_checksum_count"])
        self.assertEqual({"train": 2, "val": 0, "test": 0}, receipt["infos_counts"])
        for camera in CAMERAS:
            for path in entry["frames"][camera]:
                source = Path(path)
                metadata = json.loads((self.output / self.version / "sample_data.json").read_text())
                relative = next(row["filename"] for row in metadata if row["token"] == source.stem)
                target = self.output / relative
                self.assertEqual(sha256(source), sha256(target))
        self.assertEqual(before, {str(path): sha256(path) for path in self.source.rglob("*") if path.is_file()})
        with (self.output / "nuscenes_style_infos_train.pkl").open("rb") as stream:
            infos = PrimitiveUnpickler(stream).load()["infos"]
        self.assertEqual("gts/scene-0001/sample-0/labels.npz", infos[0]["gt_path"])
        self.assertEqual(infos[0]["cams"], infos[0]["camera_sensor"])
        auxiliary = json.loads((self.output / self.version / "annotations.json").read_text())["scene_infos"]["scene-0001"]["sample-0"]
        self.assertEqual(infos[0]["cams"], auxiliary["cams"])
        self.assertEqual({"1": 123}, auxiliary["platform_lidar_point_counts"])
        validate_generated_rgb_dataset(self.output, expected_frames=2, target_width=12, target_height=8, devkit_check=False)

    def test_native_rejects_reordered_tokens(self):
        entry = self.native_manifest()
        entry["frame_tokens"].reverse()
        self.manifest.write_text(json.dumps(entry) + "\n")
        with self.assertRaisesRegex(ValueError, "sample chain"):
            export_generated_rgb_dataset(self._config())
        self.assertFalse(self.output.exists())

    def test_resume_repairs_corrupt_staging_without_reencoding(self):
        self.native_manifest()
        with mock.patch("generated_rgb_nuscenes.validate_generated_rgb_dataset", side_effect=RuntimeError("interrupt")):
            with self.assertRaisesRegex(RuntimeError, "interrupt"):
                export_generated_rgb_dataset(self._config())
        staging = self.root / ".published.staging-resumable"
        path = next((staging / "samples/CAM_FRONT").rglob("*.jpg"))
        path.write_bytes(b"bad")
        receipt = export_generated_rgb_dataset(replace(self._config(), resume=True))
        self.assertEqual(8, receipt["generated_image_count"])
        self.assertFalse((self.output / "FAILED.json").exists())

    def test_lock_prevents_duplicate_exporter(self):
        with export_lock(self.output):
            with self.assertRaisesRegex(RuntimeError, "already owns"):
                export_generated_rgb_dataset(self._config(), video_reader=self._video_reader)

    def test_resume_rejects_changed_configuration(self):
        self.native_manifest()
        with mock.patch("generated_rgb_nuscenes.validate_generated_rgb_dataset", side_effect=RuntimeError("interrupt")):
            with self.assertRaises(RuntimeError):
                export_generated_rgb_dataset(self._config())
        with self.assertRaisesRegex(ValueError, "identical inputs"):
            export_generated_rgb_dataset(replace(self._config(), resume=True, jpeg_quality=96))

    def test_float_frame_saver_preserves_rgb_not_bgr(self):
        entry = self.native_manifest()
        frame = np.zeros((self.target_height, self.target_width, 3), dtype=np.float32)
        frame[:, :, 0] = 1.0
        mapping = json.loads((self.root / "frame_map.json").read_text())
        receipt = save_camera_frames(self.root / "red", mapping, "CAM_FRONT", [frame, frame])
        with Image.open(receipt["frames"][0]) as image:
            pixel = np.asarray(image)[0, 0]
        self.assertGreater(int(pixel[0]), 250)
        self.assertLess(int(pixel[2]), 5)

    def test_pilot_covers_three_splits_two_rigs_and_motion(self):
        rows = [{"split": split, "constant_pose": stationary, "rig": f"rig{int(stationary)}",
                 "scene_name": f"{split}-{stationary}"} for split in ("train", "val", "test") for stationary in (True, False)]
        self.assertEqual(6, len(select_pilot(rows)))
        self.assertEqual({"rig0", "rig1"}, {row["rig"] for row in select_pilot(rows)})
