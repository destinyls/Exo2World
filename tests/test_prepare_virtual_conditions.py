from __future__ import annotations

import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_virtual_conditions as pipeline


def source_tables() -> dict:
    tables = {name: [] for name in ("scene", "sample", "sample_data", "ego_pose", "sample_annotation")}
    tables["split"] = {"train": ["scene-a"], "val": ["scene-b"], "test": ["scene-c"]}
    for name in ("scene-a", "scene-b", "scene-c"):
        tokens = [f"{name}-{index:03d}" for index in range(81)]
        tables["scene"].append({"token": name, "name": name, "first_sample_token": tokens[0],
                                "last_sample_token": tokens[-1], "nbr_samples": 81})
        for index, token in enumerate(tokens):
            timestamp = index * 100000
            pose_token = token + "-pose"
            channels = (*pipeline.DEFAULT_CAMERAS, "LIDAR_TOP")
            tables["sample"].append({"token": token, "timestamp": timestamp, "scene_token": name,
                                    "prev": tokens[index - 1] if index else "",
                                    "next": tokens[index + 1] if index < 80 else "",
                                    "data": {camera: token + camera for camera in channels}})
            tables["ego_pose"].append({"token": pose_token, "timestamp": timestamp,
                                      "translation": [index / 10, 0, 0], "rotation": [1, 0, 0, 0]})
            for camera in channels:
                tables["sample_data"].append({"token": token + camera, "timestamp": timestamp,
                                             "sample_token": token, "ego_pose_token": pose_token,
                                             "width": 1920, "height": 1080,
                                             "filename": "samples/_virtual_blank/1920x1080.png"})
    return tables


def create_source(root: Path, tables: dict | None = None, *, archived: bool = True) -> None:
    tables = source_tables() if tables is None else tables
    root.mkdir()
    blank = root / "samples/_virtual_blank/1920x1080.png"
    blank.parent.mkdir(parents=True)
    blank.write_bytes(b"image fixture")
    if archived:
        with zipfile.ZipFile(root / "v1.0-trainval.zip", "w") as archive:
            for name, records in tables.items():
                archive.writestr(f"v1.0-trainval/{name}.json", json.dumps(records))
        with zipfile.ZipFile(root / "gts.zip", "w") as archive:
            for sample in tables["sample"]:
                archive.writestr(f"gts/{sample['scene_token']}/{sample['token']}/labels.npz", b"OCC fixture")
    else:
        metadata = root / "v1.0-trainval"
        metadata.mkdir()
        for name, records in tables.items():
            (metadata / f"{name}.json").write_text(json.dumps(records))
        for sample in tables["sample"]:
            path = root / f"gts/{sample['scene_token']}/{sample['token']}/labels.npz"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"OCC fixture")


def arguments(root: Path, output: Path, *options: str):
    return pipeline.parse_args(["--dataset-path", str(root), "--output-dir", str(output), *options])


def fake_render(command: list[str], **kwargs: object):
    def option(flag: str) -> str:
        return command[command.index(flag) + 1]
    directory = Path(option("--final_output_name"))
    dataset = Path(option("--dataset_path"))
    args = arguments(dataset, directory.parent / "unused", "--scene-start", option("--scene_start"),
                     "--eval-mode", option("--eval_mode"))
    with pipeline.VirtualSource(dataset) as source:
        scene = pipeline.select_scenes(source, args)[0]
    profile = option("--condition_profile")
    row = {"scene_name": scene["scene_name"], "scene_token": scene["scene_token"],
           "frame_tokens": scene["sample_tokens"], "camera_names": list(pipeline.DEFAULT_CAMERAS),
           "condition_profile": profile, "width": int(option("--width")), "height": int(option("--height")),
           "condition_rendering": "target_intrinsics_direct" if profile == "training_1280" else "native",
           "text": option("--prompt_prefix")}
    if profile == "training_1280":
        row["image_preprocess"] = {"source_width": 1920, "source_height": 1080, "resize_width": 1280,
                                   "resize_height": 720, "target_width": 1280, "target_height": 704,
                                   "crop_left": 0, "crop_top": 8}
    directory.mkdir()
    for camera in pipeline.DEFAULT_CAMERAS:
        for key, prefix in (("control_file_path_", "SEMANTIC"), ("box_control_file_path_", "BOX"), ("file_path_", "RGB")):
            row[key + camera] = f"{prefix}_{camera}.mp4"
            (directory / row[key + camera]).write_bytes(b"video fixture")
    pipeline.write_json(directory / pipeline.META_NAME, [row])
    return subprocess.CompletedProcess(command, 0)


def fake_probe(path: Path, size: tuple[int, int]) -> dict:
    return {"path": path.name, "frames": 81, "width": size[0], "height": size[1], "fps": 10,
            "bytes": path.stat().st_size, "sha256": pipeline.digest(path)}


class VirtualConditionPipelineTest(unittest.TestCase):
    def test_read_only_access_uses_source_without_copying_or_mutating_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, output = Path(temporary) / "data", Path(temporary) / "output"
            create_source(root, archived=False)
            before = {str(path): pipeline.digest(path) for path in root.rglob("*") if path.is_file()}
            args = arguments(root, output, "--source-access", "read-only")
            with patch.object(pipeline.subprocess, "run", side_effect=fake_render) as render, \
                    patch.object(pipeline, "inspect_video", side_effect=fake_probe):
                pipeline.prepare(args)
            command = render.call_args.args[0]
            self.assertEqual(str(root.resolve()), command[command.index("--dataset_path") + 1])
            self.assertFalse((output / "source_subset").exists())
            self.assertEqual(before, {str(path): pipeline.digest(path) for path in root.rglob("*") if path.is_file()})

    def test_read_only_rejects_archive_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, output = Path(temporary) / "data", Path(temporary) / "output"
            create_source(root)
            with self.assertRaisesRegex(ValueError, "unpacked"):
                pipeline.prepare(arguments(root, output, "--source-access", "read-only"))
            self.assertFalse(output.exists())

    def test_archived_scene_selection_keeps_original_api_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            create_source(root)
            with pipeline.VirtualSource(root) as source:
                rows = pipeline.select_scenes(source, arguments(root, root.parent / "out", "--scene-names", "scene-b", "scene-a"))
            self.assertEqual([row["renderer_scene_index"] for row in rows], [1, 0])
            self.assertEqual([row["source_split"] for row in rows], ["val", "train"])
            self.assertEqual(rows[0]["ego_motion"]["duration_s"], 8)

    def test_test_split_is_explicit_and_not_in_train(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            create_source(root)
            with pipeline.VirtualSource(root) as source:
                with self.assertRaisesRegex(ValueError, "outside"):
                    pipeline.select_scenes(source, arguments(root, root.parent / "out", "--scene-names", "scene-c"))
                rows = pipeline.select_scenes(source, arguments(root, root.parent / "out", "--eval-mode", "test"))
            self.assertEqual(rows[0]["scene_name"], "scene-c")
            self.assertEqual(rows[0]["renderer_scene_index"], 0)

    def test_unpacked_and_archived_sources_produce_same_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            selections = []
            for archived in (True, False):
                root = Path(temporary) / str(archived)
                create_source(root, archived=archived)
                with pipeline.VirtualSource(root) as source:
                    selections.append(pipeline.select_scenes(source, arguments(root, root.parent / "out")))
            self.assertEqual(selections[0], selections[1])

    def test_extracts_only_selected_occ_and_preserves_metadata_and_pose(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            create_source(root)
            with pipeline.VirtualSource(root) as source:
                rows = pipeline.select_scenes(source, arguments(root, root.parent / "out", "--scene-names", "scene-b"))
                target = root.parent / "subset"
                records = source.materialize(target, rows)
                poses = source.read("ego_pose")
            self.assertEqual(len(list((target / "gts").rglob("labels.npz"))), 81)
            self.assertFalse((target / "gts/scene-a").exists())
            self.assertEqual(json.loads((target / "v1.0-trainval/ego_pose.json").read_text()), poses)
            self.assertEqual(len(records), 88)

    def test_invalid_source_contracts_are_rejected(self):
        changes = {
            "camera_pose": lambda t: t["sample_data"][0].update(ego_pose_token="different"),
            "camera_size": lambda t: t["sample_data"][0].update(width=1600),
            "camera_timestamp": lambda t: t["sample_data"][0].update(timestamp=2),
            "pose_timestamp": lambda t: t["ego_pose"][0].update(timestamp=2),
            "source_rate": lambda t: t["sample"][1].update(timestamp=100001),
            "quaternion": lambda t: t["ego_pose"][0].update(rotation=[0, 0, 0, 0]),
            "nonfinite": lambda t: t["ego_pose"][0].update(translation=[float("nan"), 0, 0]),
            "chain": lambda t: t["sample"][1].update(prev="wrong"),
            "cycle": lambda t: t["sample"][-163].update(next="scene-a-000"),
            "split_overlap": lambda t: t["split"]["val"].append("scene-a"),
            "camera_path": lambda t: t["sample_data"][0].update(filename="../escape.png"),
        }
        for label, change in changes.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                tables = copy.deepcopy(source_tables())
                change(tables)
                root = Path(temporary) / "data"
                create_source(root, tables)
                with pipeline.VirtualSource(root) as source, self.assertRaises((ValueError, KeyError)):
                    pipeline.select_scenes(source, arguments(root, root.parent / "out"))

    def test_unsafe_archive_member_is_rejected_without_extraction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            create_source(root)
            with zipfile.ZipFile(root / "v1.0-trainval.zip", "a") as archive:
                archive.writestr("../escape.json", "{}")
            with self.assertRaisesRegex(ValueError, "Unsafe"), pipeline.VirtualSource(root):
                pass
            self.assertFalse((root.parent / "escape.json").exists())

    def test_source_symlink_cannot_escape_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            create_source(root)
            image = root / "samples/_virtual_blank/1920x1080.png"
            image.unlink()
            target = root.parent / "secret"
            target.write_bytes(b"private")
            image.symlink_to(target)
            with pipeline.VirtualSource(root) as source, self.assertRaises(ValueError):
                pipeline.select_scenes(source, arguments(root, root.parent / "out"))

    def test_metadata_changes_after_selection_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            create_source(root, archived=False)
            with pipeline.VirtualSource(root) as source:
                rows = pipeline.select_scenes(source, arguments(root, root.parent / "out"))
                path = root / "v1.0-trainval/ego_pose.json"
                payload = json.loads(path.read_text())
                payload[0]["translation"] = [20, 0, 0]
                path.write_text(json.dumps(payload))
                with self.assertRaisesRegex(ValueError, "metadata changed"):
                    source.materialize(root.parent / "subset", rows)

    def test_dry_run_is_read_only_and_pins_renderer_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, output = Path(temporary) / "data", Path(temporary) / "output"
            create_source(root)
            with patch.object(pipeline.subprocess, "run") as render:
                plan = pipeline.prepare(arguments(root, output, "--dry-run"))
                render.assert_not_called()
            self.assertFalse(output.exists())
            self.assertEqual(plan["status"], "planned")
            command = plan["scenes"][0]["command"]
            for flag, value in (("--condition_profile", "training_1280"), ("--max_points", "0"),
                                ("--semantic_render_backend", "gaussian"), ("--width", "1280"), ("--height", "704")):
                self.assertEqual(command[command.index(flag) + 1], value)
            self.assertNotIn("--allow_approximate_semantic_render", command)
            self.assertNotIn("/mnt/", " ".join(command))

    def test_complete_run_receipts_and_read_only_verification(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, output = Path(temporary) / "data", Path(temporary) / "output"
            create_source(root)
            args = arguments(root, output, "--num-scenes", "2")
            with patch.object(pipeline.subprocess, "run", side_effect=fake_render) as render, \
                    patch.object(pipeline, "inspect_video", side_effect=fake_probe):
                result = pipeline.prepare(args)
                self.assertEqual(result["scene_count"], 2)
                self.assertEqual(render.call_count, 2)
                before = (output / "condition_manifest.json").read_bytes()
                self.assertEqual(pipeline.verify_run(output), result)
                self.assertEqual((output / "condition_manifest.json").read_bytes(), before)
                metadata = json.loads((output / "scene000/conditions" / pipeline.META_NAME).read_text())[0]
                self.assertFalse(metadata["gt_rgb_available"])
                self.assertEqual(metadata["rgb_role"], "api_compatibility_not_gt")
                (output / "scene000/conditions/SEMANTIC_CAM_FRONT.mp4").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "receipt/hash"):
                    pipeline.verify_run(output)

    def test_native_profile_preserves_native_render_size(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, output = Path(temporary) / "data", Path(temporary) / "output"
            create_source(root)
            with patch.object(pipeline.subprocess, "run", side_effect=fake_render), \
                    patch.object(pipeline, "inspect_video", side_effect=fake_probe):
                result = pipeline.prepare(arguments(root, output, "--condition-profile", "native"))
            self.assertEqual(result["condition_profile"], "native")

    def test_wrong_training_crop_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, output = Path(temporary) / "data", Path(temporary) / "output"
            create_source(root)
            def wrong_crop(command, **kwargs):
                fake_render(command, **kwargs)
                directory = Path(command[command.index("--final_output_name") + 1])
                metadata = directory / pipeline.META_NAME
                rows = json.loads(metadata.read_text())
                rows[0]["image_preprocess"]["crop_top"] = 0
                pipeline.write_json(metadata, rows)
            with patch.object(pipeline.subprocess, "run", side_effect=wrong_crop), \
                    patch.object(pipeline, "inspect_video", side_effect=fake_probe), \
                    self.assertRaisesRegex(ValueError, "crop geometry"):
                pipeline.prepare(arguments(root, output))
            self.assertEqual(json.loads((output / "condition_manifest.json").read_text())["status"], "failed")

    def test_failed_renderer_is_not_completion_and_logs_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, output = Path(temporary) / "data", Path(temporary) / "output"
            create_source(root)
            with patch.object(pipeline.subprocess, "run", side_effect=subprocess.CalledProcessError(1, ["render"])):
                with self.assertRaises(subprocess.CalledProcessError):
                    pipeline.prepare(arguments(root, output))
            self.assertEqual(json.loads((output / "condition_manifest.json").read_text())["status"], "failed")
            self.assertTrue((output / "scene000/render.log").is_file())
            with self.assertRaisesRegex(ValueError, "complete"):
                pipeline.verify_run(output)
            with self.assertRaises(FileExistsError):
                pipeline.prepare(arguments(root, output))

    def test_missing_occ_is_rejected_before_output_is_created(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, output = Path(temporary) / "data", Path(temporary) / "output"
            create_source(root, archived=False)
            next((root / "gts/scene-a").rglob("labels.npz")).unlink()
            with self.assertRaises(FileNotFoundError):
                pipeline.prepare(arguments(root, output))
            self.assertFalse(output.exists())

    def test_existing_and_broken_symlink_runs_are_never_replaced(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, output = Path(temporary) / "data", Path(temporary) / "output"
            create_source(root)
            output.symlink_to(root.parent / "missing")
            with self.assertRaises(FileExistsError):
                pipeline.prepare(arguments(root, output))
            self.assertTrue(output.is_symlink())

    def test_cli_rejects_ambiguous_selection_and_empty_prompt(self):
        for options in (("--scene-names", "scene-a", "--num-scenes", "2"), ("--prompt", " "),
                        ("--num-scenes", "0"), ("--scene-start", "-1")):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                arguments(Path("/data"), Path("/output"), *options)


if __name__ == "__main__":
    unittest.main()
