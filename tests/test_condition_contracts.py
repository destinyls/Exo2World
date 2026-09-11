from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, relative_path: str):
    path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


AUDIT = load_module(
    "audit_condition_dataset",
    "occ_render/data_processing/audit_condition_dataset.py",
)
NUSC_INDEX = load_module(
    "nuscenes_api_index",
    "occ_render/data_processing/nuscenes_api_index.py",
)
PROMPTS = load_module(
    "driving_prompt_utils",
    "occ_render/data_processing/driving_prompt_utils.py",
)


class CameraContractTest(unittest.TestCase):
    def test_inference_camera_order_comes_from_metadata(self) -> None:
        metadata = [
            {"camera_names": ["CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT"]}
        ]

        cameras = NUSC_INDEX.resolve_camera_names(metadata, 0, num_camera_views=4)

        self.assertEqual(
            ("CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT"),
            cameras,
        )

    def test_inference_rejects_camera_contract_mismatch(self) -> None:
        metadata = [{"camera_names": ["CAM_FRONT", "CAM_BACK"]}]

        with self.assertRaisesRegex(ValueError, "do not match metadata"):
            NUSC_INDEX.resolve_camera_names(
                metadata,
                0,
                camera_names="CAM_BACK,CAM_FRONT",
                num_camera_views=2,
            )

    def test_prompt_uses_declared_camera_count(self) -> None:
        prompt = PROMPTS.build_driving_prompt(
            summary=None,
            mode="generic",
            camera_count=4,
        )

        self.assertIn("four-camera surround-view", prompt)
        self.assertNotIn("six-camera", prompt)

    def test_four_view_metadata_paths_are_resolved(self) -> None:
        cameras = ("CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT")
        row = {"camera_names": list(cameras)}
        for camera in cameras:
            row[f"file_path_{camera}"] = f"RGB_000000_{camera}.mp4"
            row[f"control_file_path_{camera}"] = f"SEMANTIC_000000_{camera}.mp4"
            row[f"box_control_file_path_{camera}"] = f"BOX_000000_{camera}.mp4"

        order, paths = AUDIT.referenced_paths(Path("/dataset"), [row])

        self.assertEqual(cameras, order)
        self.assertEqual(12, len(paths))

    def test_inconsistent_camera_order_is_rejected(self) -> None:
        first = {"camera_names": ["CAM_FRONT", "CAM_RIGHT"]}
        second = {"camera_names": ["CAM_RIGHT", "CAM_FRONT"]}
        for row in (first, second):
            for camera in row["camera_names"]:
                row[f"file_path_{camera}"] = "rgb.mp4"
                row[f"control_file_path_{camera}"] = "occ.mp4"
                row[f"box_control_file_path_{camera}"] = "box.mp4"

        with self.assertRaisesRegex(ValueError, "Inconsistent camera order"):
            AUDIT.referenced_paths(Path("/dataset"), [first, second])


class SplitContractTest(unittest.TestCase):
    def write_split(self, root: Path, payload: dict[str, list[str]]) -> Path:
        path = root / "split.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_train_metadata_rejects_test_scene(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            split_path = self.write_split(
                Path(tmp_dir),
                {
                    "train": ["scene-train"],
                    "val": ["scene-val"],
                    "test": ["scene-test"],
                },
            )
            report = AUDIT.audit_split_membership(
                [{"scene_name": "scene-train"}, {"scene_name": "scene-test"}],
                split_path,
                ("train", "val"),
            )

        self.assertFalse(report["valid"])
        self.assertEqual(["test"], report["forbidden_scenes"]["scene-test"]["splits"])

    def test_split_definitions_must_be_disjoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            split_path = self.write_split(
                Path(tmp_dir),
                {"train": ["scene-shared"], "val": ["scene-shared"], "test": []},
            )
            report = AUDIT.audit_split_membership(
                [{"scene_name": "scene-shared"}],
                split_path,
                ("train", "val"),
            )

        self.assertFalse(report["valid"])
        self.assertEqual(["scene-shared"], report["overlaps"]["train|val"])

    def test_split_audit_requires_scene_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            split_path = self.write_split(Path(tmp_dir), {"train": ["scene-train"]})
            report = AUDIT.audit_split_membership([{}], split_path, ("train",))

        self.assertFalse(report["valid"])
        self.assertEqual([0], report["missing_scene_id_rows"])


class NuScenesIndexContractTest(unittest.TestCase):
    def test_camera_name_parser_rejects_empty_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            NUSC_INDEX.parse_camera_names("")

    def test_split_train_combines_train_and_validation_without_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            split_dir = root / "v1.0-trainval"
            split_dir.mkdir(parents=True)
            (split_dir / "split.json").write_text(
                json.dumps(
                    {
                        "train": ["scene-train"],
                        "val": ["scene-val"],
                        "test": ["scene-test"],
                    }
                ),
                encoding="utf-8",
            )

            train_names = NUSC_INDEX._split_scene_names(root, "train")
            test_names = NUSC_INDEX._split_scene_names(root, "test")

        self.assertEqual({"scene-train", "scene-val"}, train_names)
        self.assertEqual({"scene-test"}, test_names)

    def test_rgb_paths_respect_camera_contract_and_scene_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            cameras = ("CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT")
            infos = []
            scene_tokens = []
            for scene_index in range(2):
                token = f"token-{scene_index}"
                scene_tokens.append([token])
                camera_info = {}
                for camera in cameras:
                    path = root / f"{token}-{camera}.jpg"
                    path.touch()
                    camera_info[camera] = {"data_path": str(path)}
                infos.append({"token": token, "cams": camera_info})
            cfg = {
                "infos": infos,
                "scene_tokens": scene_tokens,
                "metadata": {"camera_names": list(cameras)},
            }

            paths = NUSC_INDEX.build_rgb_path_list(cfg, root, scene_start=1, num_scenes=1)

        self.assertEqual(1, len(paths))
        self.assertEqual(list(cameras), list(paths[0]))
        self.assertTrue(all("token-1" in values[0] for values in paths[0].values()))


if __name__ == "__main__":
    unittest.main()
