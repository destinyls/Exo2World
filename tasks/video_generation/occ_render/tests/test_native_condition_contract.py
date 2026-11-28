from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

DATA_PROCESSING = Path(__file__).resolve().parents[1] / "data_processing"
REPOSITORY = next(parent for parent in DATA_PROCESSING.parents
                  if (parent / "scripts/make_surround_view.py").is_file())
sys.path.insert(0, str(DATA_PROCESSING))

import condition_metadata as metadata  # noqa: E402
import nuscenes_api_index as index  # noqa: E402
import prepare_condition_dataset as prepare  # noqa: E402
import render_single_frame_box_gaussian as box  # noqa: E402
import render_single_frame_occ_gaussian as occ  # noqa: E402


class NativeConditionContractTest(unittest.TestCase):
    def arguments(self, module, *arguments):
        with patch.object(sys, "argv", ["test", *arguments]):
            return module.parse_args()

    def test_preparer_defaults_to_native_four_camera_gaussian(self):
        args = self.arguments(prepare)
        self.assertEqual((args.width, args.height), (1920, 1080))
        self.assertEqual(index.parse_camera_names(args.camera_names), index.DEFAULT_CAMERAS)
        self.assertEqual(args.semantic_render_backend, "gaussian")
        commands = []
        with patch.object(prepare, "run_command", side_effect=lambda command, **kwargs: commands.append(command)):
            prepare.prepare_single_frame(args, Path("conditions"), Path("conditions/meta.json"))
        self.assertEqual(commands[0][commands[0].index("--image_width") + 1], "1920")
        self.assertEqual(commands[0][commands[0].index("--image_height") + 1], "1080")
        self.assertIn("render_single_frame_box_gaussian.py", Path(commands[1][1]).name)

    def test_low_resolution_and_legacy_modes_fail_before_render(self):
        for arguments in (
            ["--width", "1280", "--height", "704"],
            ["--mode", "refine_occ005"],
            ["--camera_names", "CAM_FRONT,CAM_FRONT_RIGHT,CAM_BACK_RIGHT,CAM_BACK,CAM_BACK_LEFT,CAM_FRONT_LEFT"],
        ):
            with self.subTest(arguments=arguments):
                result = subprocess.run(
                    [sys.executable, str(DATA_PROCESSING / "prepare_condition_dataset.py"), *arguments, "--dry_run"],
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 2, result.stderr)

    def test_diagnostic_override_is_explicit_and_forwarded_to_box(self):
        args = self.arguments(prepare, "--width", "640", "--height", "360", "--allow_approximate_semantic_render")
        commands = []
        with patch.object(prepare, "run_command", side_effect=lambda command, **kwargs: commands.append(command)):
            prepare.prepare_single_frame(args, Path("conditions"), Path("conditions/meta.json"))
        self.assertTrue(all("--allow_approximate_semantic_render" in command for command in commands))

    def test_direct_semantic_entrypoint_rejects_model_resolution(self):
        args = self.arguments(occ)
        occ.validate_semantic_render_contract(args)
        args.image_width, args.image_height = 1280, 704
        with self.assertRaisesRegex(ValueError, "native 1920x1080"):
            occ.validate_semantic_render_contract(args)

    def test_training_profile_renders_at_model_size_without_diagnostic_override(self):
        args = self.arguments(prepare, "--condition_profile", "training_1280", "--width", "1280", "--height", "704")
        commands = []
        with patch.object(prepare, "run_command", side_effect=lambda command, **kwargs: commands.append(command)):
            prepare.prepare_single_frame(args, Path("conditions"), Path("conditions/meta.json"))
        for command in commands:
            self.assertEqual(command[command.index("--condition_profile") + 1], "training_1280")
            self.assertNotIn("--allow_approximate_semantic_render", command)
        render_args = self.arguments(occ, "--condition_profile", "training_1280", "--image_width", "1280", "--image_height", "704")
        occ.validate_semantic_render_contract(render_args)
        render_args.max_points = 100
        with self.assertRaisesRegex(ValueError, "max_points"):
            occ.validate_semantic_render_contract(render_args)

    def test_training_profile_main_keeps_source_camera_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.arguments(occ, "--condition_profile", "training_1280",
                                  "--image_width", "1280", "--image_height", "704",
                                  "--save_folder", directory, "--dry_run")
            info = {"sample": {"cams": {name: {"image_width": 1920, "image_height": 1080}
                                      for name in index.DEFAULT_CAMERAS}}}
            cfg = {"metadata": {"camera_names": index.DEFAULT_CAMERAS}, "scene_tokens": [["sample"]]}
            with patch.object(occ, "parse_args", return_value=args), \
                 patch.object(occ, "load_index_cfg", return_value=cfg), \
                 patch.object(occ, "build_info_lookup", return_value=info), \
                 patch.object(occ, "build_rgb_path_list", return_value=[]), \
                 patch.object(occ, "render_semantic_videos"):
                occ.main()
                info["sample"]["cams"][index.DEFAULT_CAMERAS[0]]["image_width"] = 1280
                with self.assertRaisesRegex(ValueError, "Native camera size"):
                    occ.main()

    def test_training_profile_metadata_records_direct_render_and_crop_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(metadata, "build_scene_prompt", return_value="Driving scene"):
                metadata.save_meta_json(directory, [["token"]], "/data", "occ", "test", 1,
                                        image_width=1280, image_height=704, condition_profile="training_1280")
            row = json.loads((Path(directory) / "meta.json").read_text())[0]
            self.assertEqual(row["condition_rendering"], "target_intrinsics_direct")
            self.assertEqual(row["image_preprocess"]["crop_top"], 8)
            self.assertEqual(row["image_preprocess"]["resize_height"], 720)

    def test_semantic_profile_rejects_training_style_and_geometry_drift(self):
        variants = {
            "mask_key": "mask_camera", "occ_frame": "lidar", "num_classes": 18,
            "ignore_classes": "0,255", "static_classes": "11", "coarse_res": [0.2, 0.2, 0.2],
            "coarse_origin": [-40, -40, -1], "fps": 12.0, "semantic_repeat": 2,
            "allow_missing_cameras": True,
            "gaussian_scale": 0.1, "gaussian_opacity": 1.0, "alpha_threshold": 0.1,
            "max_points": 350000, "semantic_condition_color_order": "legacy_opencv",
            "semantic_render_backend": "point_splat",
            "camera_names": "CAM_FRONT,CAM_LEFT,CAM_BACK,CAM_RIGHT",
        }
        for name, value in variants.items():
            with self.subTest(name=name):
                args = self.arguments(occ)
                setattr(args, name, value)
                with self.assertRaisesRegex(ValueError, name):
                    occ.validate_semantic_render_contract(args)

    def test_preparer_rejects_style_drift_before_rendering(self):
        for arguments in (["--fps", "10.9"], ["--mask_key", "mask_camera"], ["--ignore_classes", "0,255"]):
            with self.subTest(arguments=arguments), patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.arguments(prepare, *arguments)

    def test_box_profile_rejects_style_drift_and_allows_explicit_diagnostics(self):
        defaults = self.arguments(box)
        box.render_config(defaults, 1920, 1080)
        variants = {
            "box_gaussian_render_mode": "splat", "box_gaussian_color_mode": "semantic",
            "box_gaussian_alpha_scale": 0.5, "box_gaussian_yaw_offset_deg": 90.0,
            "box_gaussian_draw_boxes": True, "semantic_repeat": 2,
        }
        for name, value in variants.items():
            with self.subTest(name=name):
                args = self.arguments(box)
                setattr(args, name, value)
                with self.assertRaisesRegex(ValueError, name):
                    box.render_config(args, 1920, 1080)
                args.allow_approximate_semantic_render = True
                box.render_config(args, 1920, 1080)

    def test_camera_metadata_requires_dimensions_and_preserves_calibration(self):
        calibration = {
            "translation": [0, 0, 0], "rotation": [1, 0, 0, 0],
            "camera_intrinsic": [[1068, 0, 975], [0, 1068, 539], [0, 0, 1]],
        }
        camera = {"width": 1920, "height": 1080, "calibrated_sensor_token": "calib", "ego_pose_token": "pose"}
        sample = {"data": {"CAM_FRONT": "sd"}}
        nusc = SimpleNamespace(
            get=lambda table, token: camera if table == "sample_data" else calibration,
            get_sample_data_path=lambda token: "frame.jpg",
        )
        info = index._camera_info(nusc, sample, "CAM_FRONT")
        self.assertEqual((info["image_width"], info["image_height"]), (1920, 1080))
        self.assertEqual(info["camera_intrinsics"], calibration["camera_intrinsic"])
        for bad in (None, 0, -1, "1920"):
            camera["width"] = bad
            with self.subTest(width=bad), self.assertRaisesRegex(ValueError, "No legacy resolution fallback"):
                index._camera_info(nusc, sample, "CAM_FRONT")

    def test_metadata_keeps_four_views_scene_identity_and_native_size(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(metadata, "build_scene_prompt", return_value="Driving scene"):
                metadata.save_meta_json(
                    directory, [["token"]], "/data", "occ", "test", 1,
                    info_by_token={"token": {"scene_name": "scene-000", "scene_token": "scene-token"}},
                    image_width=1920, image_height=1080,
                )
            row = json.loads((Path(directory) / "meta.json").read_text())[0]
            self.assertEqual(row["camera_names"], list(index.DEFAULT_CAMERAS))
            self.assertEqual((row["width"], row["height"]), (1920, 1080))
            self.assertEqual(row["scene_token"], "scene-token")
            self.assertEqual(row["text"], "Driving scene")
            self.assertEqual(row["control_file_path_CAM_RIGHT"], "SEMANTIC_000000_CAM_RIGHT.mp4")
        self.assertEqual(box.row_camera_names({}), index.DEFAULT_CAMERAS)

    def test_skip_existing_rejects_old_rgb_occ_and_box_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for prefix in ("RGB", "SEMANTIC", "BOX"):
                path = root / f"{prefix}_000000_CAM_FRONT.mp4"
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 704))
                self.assertTrue(writer.isOpened())
                writer.write(np.zeros((704, 1280, 3), dtype=np.uint8))
                writer.release()
            with self.assertRaisesRegex(ValueError, "Existing condition video"):
                occ.save_one_rgb_video_resized([], root / "RGB_000000_CAM_FRONT.mp4", 1920, 1080, 10, True)
            with self.assertRaisesRegex(ValueError, "Existing condition video"):
                box.make_writer(root / "BOX_000000_CAM_FRONT.mp4", 1920, 1080, 10, False)
            args = self.arguments(occ, "--skip_existing")
            with self.assertRaisesRegex(ValueError, "Existing condition video"):
                occ.render_scene_semantic_videos(None, {}, [], 0, root, root, args, ["CAM_FRONT"])

    def test_rgb_frame_size_cannot_be_silently_reinterpreted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = root / "frame.jpg"
            cv2.imwrite(str(frame), np.zeros((360, 640, 3), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "expected native"):
                occ.save_one_rgb_video_resized([str(frame)], root / "rgb.mp4", 1920, 1080, 10, False)

    def test_surround_visualization_uses_four_camera_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            colors = [(20, 30, 220), (20, 210, 30), (210, 20, 30), (150, 150, 150)]
            for camera, color in zip(index.DEFAULT_CAMERAS, colors):
                writer = cv2.VideoWriter(
                    str(root / f"000000_{camera}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 36)
                )
                self.assertTrue(writer.isOpened())
                writer.write(np.full((36, 64, 3), color, dtype=np.uint8))
                writer.release()
            result = subprocess.run(
                [sys.executable, str(REPOSITORY / "scripts/make_surround_view.py"),
                 "--input-dir", str(root), "--output", str(root / "surround.mp4")],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            capture = cv2.VideoCapture(str(root / "surround.mp4"))
            try:
                ok, frame = capture.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (72, 128, 3))
                for (y, x), color in zip([(18, 32), (18, 96), (54, 32), (54, 96)], colors):
                    np.testing.assert_allclose(frame[y, x], color, atol=12)
            finally:
                capture.release()


if __name__ == "__main__":
    unittest.main()
