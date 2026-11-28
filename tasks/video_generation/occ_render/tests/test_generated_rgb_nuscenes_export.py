from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

DATA_PROCESSING = Path(__file__).resolve().parents[1] / "data_processing"
sys.path.insert(0, str(DATA_PROCESSING))

from generated_rgb_nuscenes import (  # noqa: E402
    CAMERA_NAMES,
    ExportConfig,
    MetadataSource,
    export_generated_rgb_dataset,
    load_tables,
    read_video_opencv,
)
from refine_occ005.exo2world_geometry import scale_intrinsic  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


class GeneratedRgbNuScenesExportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.source = self.root / "source"
        self.version = "v1.0-trainval"
        self.version_root = self.source / self.version
        self.output = self.root / "published"
        self.manifest = self.root / "manifest.jsonl"
        self.target_width = 12
        self.target_height = 8
        self.frames = 2
        self._build_source_dataset()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _build_source_dataset(self) -> None:
        sensors = []
        calibrations = []
        for camera in CAMERA_NAMES:
            sensor_token = f"sensor-{camera}"
            sensors.append({"token": sensor_token, "channel": camera, "modality": "camera"})
            calibrations.append(
                {
                    "token": f"calib-{camera}",
                    "sensor_token": sensor_token,
                    "translation": [0.0, 0.0, 0.0],
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                    "camera_intrinsic": [[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]],
                }
            )
        sensors.append({"token": "sensor-lidar", "channel": "LIDAR_TOP", "modality": "lidar"})
        calibrations.append(
            {
                "token": "calib-lidar",
                "sensor_token": "sensor-lidar",
                "translation": [0.0, 0.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
            }
        )

        samples = []
        sample_data = []
        annotations = []
        ego_poses = []
        for frame_index in range(self.frames):
            sample_token = f"sample-{frame_index}"
            samples.append(
                {
                    "token": sample_token,
                    "timestamp": frame_index * 100000,
                    "scene_token": "scene-token",
                    "prev": "" if frame_index == 0 else f"sample-{frame_index - 1}",
                    "next": "" if frame_index + 1 == self.frames else f"sample-{frame_index + 1}",
                }
            )
            ego_poses.append(
                {
                    "token": f"pose-{frame_index}",
                    "timestamp": frame_index * 100000,
                    "translation": [float(frame_index), 0.0, 0.0],
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                }
            )
            for channel in (*CAMERA_NAMES, "LIDAR_TOP"):
                token = f"sd-{channel}-{frame_index}"
                filename = (
                    "samples/_virtual_blank/1920x1080.png"
                    if channel in CAMERA_NAMES
                    else f"samples/LIDAR_TOP/{token}.bin"
                )
                sample_data.append(
                    {
                        "token": token,
                        "sample_token": sample_token,
                        "ego_pose_token": f"pose-{frame_index}",
                        "calibrated_sensor_token": f"calib-{channel}" if channel in CAMERA_NAMES else "calib-lidar",
                        "timestamp": frame_index * 100000,
                        "fileformat": "png" if channel in CAMERA_NAMES else "bin",
                        "is_key_frame": True,
                        "height": 1080 if channel in CAMERA_NAMES else 0,
                        "width": 1920 if channel in CAMERA_NAMES else 0,
                        "filename": filename,
                        "prev": "" if frame_index == 0 else f"sd-{channel}-{frame_index - 1}",
                        "next": "" if frame_index + 1 == self.frames else f"sd-{channel}-{frame_index + 1}",
                    }
                )
                if channel == "LIDAR_TOP":
                    lidar_path = self.source / filename
                    lidar_path.parent.mkdir(parents=True, exist_ok=True)
                    lidar_path.write_bytes(f"lidar-{frame_index}".encode())
            annotations.append(
                {
                    "token": f"ann-{frame_index}",
                    "sample_token": sample_token,
                    "instance_token": "instance-token",
                    "visibility_token": "visibility-token",
                    "attribute_tokens": ["attribute-token"],
                    "translation": [0.0, 0.0, 0.0],
                    "size": [1.0, 1.0, 1.0],
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                    "num_lidar_pts": 1,
                    "num_radar_pts": 0,
                    "prev": "" if frame_index == 0 else f"ann-{frame_index - 1}",
                    "next": "" if frame_index + 1 == self.frames else f"ann-{frame_index + 1}",
                }
            )

        tables = {
            "scene": [
                {
                    "token": "scene-token",
                    "name": "scene-0001",
                    "description": "synthetic test scene",
                    "log_token": "log-token",
                    "nbr_samples": self.frames,
                    "first_sample_token": "sample-0",
                    "last_sample_token": f"sample-{self.frames - 1}",
                }
            ],
            "sample": samples,
            "sample_data": sample_data,
            "ego_pose": ego_poses,
            "calibrated_sensor": calibrations,
            "sensor": sensors,
            "sample_annotation": annotations,
            "instance": [
                {
                    "token": "instance-token",
                    "category_token": "category-token",
                    "nbr_annotations": self.frames,
                    "first_annotation_token": "ann-0",
                    "last_annotation_token": f"ann-{self.frames - 1}",
                }
            ],
            "category": [{"token": "category-token", "name": "vehicle.car", "description": "car"}],
            "attribute": [{"token": "attribute-token", "name": "vehicle.moving", "description": "moving"}],
            "visibility": [{"token": "visibility-token", "level": "v80-100", "description": "visible"}],
            "log": [{"token": "log-token", "logfile": "test", "vehicle": "virtual", "date_captured": ""}],
            "map": [{"token": "map-token", "log_tokens": ["log-token"], "filename": "", "category": "semantic_prior"}],
            "split": {"train": ["scene-0001"], "val": [], "test": []},
        }
        for name, payload in tables.items():
            write_json(self.version_root / f"{name}.json", payload)

        videos = {}
        for camera in CAMERA_NAMES:
            path = self.root / f"{camera}.mp4"
            path.write_bytes(f"video-{camera}".encode())
            videos[camera] = str(path)
        self.manifest.write_text(
            json.dumps(
                {
                    "scene_token": "scene-token",
                    "scene_name": "scene-0001",
                    "videos": videos,
                    "checkpoint": "checkpoint-12000",
                    "prompt": "A virtual driving scene.",
                    "seed": 43,
                    "num_inference_steps": 50,
                    "guidance_scale": 6.0,
                }
            )
            + "\n",
            encoding="utf-8",
        )

    def _video_reader(self, path: Path) -> tuple[list[np.ndarray], float]:
        camera_index = list(CAMERA_NAMES).index(path.stem)
        frames = [
            np.full((self.target_height, self.target_width, 3), camera_index * 20 + frame, dtype=np.uint8)
            for frame in range(self.frames)
        ]
        return frames, 10.0

    def _config(self, output: Path | None = None) -> ExportConfig:
        return ExportConfig(
            source_root=self.source,
            manifest_path=self.manifest,
            output_root=output or self.output,
            expected_frames=self.frames,
            target_width=self.target_width,
            target_height=self.target_height,
            devkit_check=False,
        )

    def test_exports_valid_subset_without_blank_camera_paths(self) -> None:
        receipt = export_generated_rgb_dataset(self._config(), video_reader=self._video_reader)

        self.assertEqual("complete", receipt["status"])
        self.assertEqual(1, receipt["scene_count"])
        self.assertEqual(self.frames * len(CAMERA_NAMES), receipt["generated_image_count"])
        self.assertTrue((self.output / "validation_receipt.json").is_file())
        self.assertTrue((self.output / "provenance.json").is_file())
        checksums = (self.output / "generated_images.sha256").read_text(encoding="utf-8").splitlines()
        self.assertEqual(self.frames * len(CAMERA_NAMES), len(checksums))
        self.assertEqual(self.frames * len(CAMERA_NAMES), receipt["verified_generated_image_checksums"])

        tables = load_tables(MetadataSource(self.output, self.version))
        camera_records = [record for record in tables["sample_data"] if record["fileformat"] == "jpg"]
        self.assertEqual(self.frames * len(CAMERA_NAMES), len(camera_records))
        self.assertFalse(any("_virtual_blank" in record["filename"] for record in camera_records))
        for record in camera_records:
            self.assertTrue((self.output / record["filename"]).is_file())
            self.assertEqual(self.target_width, record["width"])
            self.assertEqual(self.target_height, record["height"])

        expected_intrinsic = scale_intrinsic(
            [[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]],
            target_width=self.target_width,
            target_height=self.target_height,
        )
        actual_intrinsic = np.asarray(tables["calibrated_sensor"][0]["camera_intrinsic"])
        np.testing.assert_allclose(expected_intrinsic, actual_intrinsic)
        self.assertEqual(self.frames, tables["instance"][0]["nbr_annotations"])
        self.assertEqual(["scene-0001"], tables["split"]["train"])

    def test_rejects_video_with_wrong_frame_count_without_publishing(self) -> None:
        def short_reader(path: Path) -> tuple[list[np.ndarray], float]:
            frames, fps = self._video_reader(path)
            return frames[:-1], fps

        with self.assertRaisesRegex(ValueError, "decoded 1 frames"):
            export_generated_rgb_dataset(self._config(), video_reader=short_reader)
        self.assertFalse(self.output.exists())
        staging = list(self.root.glob(".published.staging-*"))
        self.assertEqual(1, len(staging))
        self.assertTrue((staging[0] / "FAILED.json").is_file())

    def test_refuses_to_overwrite_existing_output(self) -> None:
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            export_generated_rgb_dataset(self._config(), video_reader=self._video_reader)

    def test_reads_metadata_and_lidar_from_archives(self) -> None:
        metadata_archive = self.root / "v1.0-trainval.zip"
        with zipfile.ZipFile(metadata_archive, "w") as archive:
            for path in self.version_root.glob("*.json"):
                archive.write(path, path.relative_to(self.source))
        lidar_archive = self.root / "LIDAR_TOP.zip"
        lidar_root = self.source / "samples" / "LIDAR_TOP"
        with zipfile.ZipFile(lidar_archive, "w") as archive:
            for path in lidar_root.glob("*.bin"):
                archive.write(path, path.relative_to(self.source / "samples"))
        shutil.rmtree(self.version_root)
        shutil.rmtree(lidar_root)

        config = ExportConfig(
            **{
                **self._config().__dict__,
                "metadata_archive": metadata_archive,
                "non_camera_archive": lidar_archive,
            }
        )
        receipt = export_generated_rgb_dataset(config, video_reader=self._video_reader)

        self.assertEqual(self.frames, receipt["non_camera_sample_data_count"])
        for frame_index in range(self.frames):
            self.assertTrue((self.output / f"samples/LIDAR_TOP/sd-LIDAR_TOP-{frame_index}.bin").is_file())

    def test_opencv_reader_decodes_real_video(self) -> None:
        try:
            import cv2
        except ImportError:
            self.skipTest("opencv-python is not installed")
        video_path = self.root / "decoder-smoke.avi"
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            10.0,
            (self.target_width, self.target_height),
        )
        if not writer.isOpened():
            self.skipTest("OpenCV MJPG writer is unavailable")
        writer.write(np.full((self.target_height, self.target_width, 3), (0, 0, 255), dtype=np.uint8))
        writer.write(np.full((self.target_height, self.target_width, 3), (0, 255, 0), dtype=np.uint8))
        writer.release()

        frames, fps = read_video_opencv(video_path)

        self.assertEqual(2, len(frames))
        self.assertAlmostEqual(10.0, fps, places=1)
        self.assertGreater(float(frames[0][..., 0].mean()), float(frames[0][..., 2].mean()))

    def test_nuscenes_devkit_loads_published_subset(self) -> None:
        if importlib.util.find_spec("nuscenes") is None:
            self.skipTest("nuscenes-devkit is not installed")
        config = ExportConfig(**{**self._config().__dict__, "devkit_check": True})

        receipt = export_generated_rgb_dataset(config, video_reader=self._video_reader)

        self.assertIs(True, receipt["devkit_check"])


if __name__ == "__main__":
    unittest.main()
