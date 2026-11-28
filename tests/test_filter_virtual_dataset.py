import json
import pickle
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from filter_virtual_dataset import build, digest
from test_prepare_virtual_conditions import create_source, source_tables


def fixture(root: Path, archived: bool) -> Path:
    tables = source_tables()
    tables.update(category=[{"token": "category", "name": "vehicle.car"}], attribute=[], visibility=[],
                  log=[{"token": "log"}], map=[], instance=[], sensor=[], calibrated_sensor=[])
    for camera in ("CAM_FRONT", "CAM_BACK", "CAM_LEFT", "CAM_RIGHT", "LIDAR_TOP"):
        tables["sensor"].append({"token": camera, "channel": camera})
        tables["calibrated_sensor"].append({"token": camera, "sensor_token": camera})
    for scene in tables["scene"]:
        scene["log_token"] = "log"
    for row in tables["sample_data"]:
        row["calibrated_sensor_token"] = row["token"].split("-", 2)[-1][3:]
        row.update(prev="", next="")
        if row["calibrated_sensor_token"] == "LIDAR_TOP":
            row["filename"] = f"samples/LIDAR_TOP/{row['sample_token']}.bin"
    tables["annotations"] = {**{f"{s}_split": names for s, names in tables["split"].items()},
                             "scene_infos": {scene["name"]: {r["token"]: {} for r in tables["sample"] if r["scene_token"] == scene["token"]}
                                             for scene in tables["scene"]}}
    # One object spans removed and retained samples; its links/count must be repaired.
    tables["instance"] = [{"token": "object", "category_token": "category", "nbr_annotations": 2,
                           "first_annotation_token": "ann-b", "last_annotation_token": "ann-c"}]
    tables["sample_annotation"] = [
        {"token": "ann-b", "sample_token": "scene-b-000", "instance_token": "object", "attribute_tokens": [], "prev": "", "next": "ann-c"},
        {"token": "ann-c", "sample_token": "scene-c-000", "instance_token": "object", "attribute_tokens": [], "prev": "ann-b", "next": ""},
    ]
    create_source(root, tables, archived=archived)
    for row in tables["sample_data"]:
        if row["calibrated_sensor_token"] == "LIDAR_TOP":
            path = root / row["filename"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"lidar fixture")
    for split, scene in (("train", "scene-a"), ("val", "scene-b"), ("test", "scene-c")):
        infos = {"infos": [{"token": r["token"], "scene_token": scene} for r in tables["sample"] if r["scene_token"] == scene],
                 "metadata": {"version": "v1.0-trainval"}}
        with (root / f"nuscenes_style_infos_{split}.pkl").open("wb") as stream:
            pickle.dump(infos, stream)
    hashes = {}
    for name in ("scene", "sample", "sample_data", "ego_pose", "split"):
        if archived:
            import hashlib
            with zipfile.ZipFile(root / "v1.0-trainval.zip") as archive:
                hashes[name + ".json"] = hashlib.sha256(archive.read(f"v1.0-trainval/{name}.json")).hexdigest()
        else:
            hashes[name + ".json"] = digest(root / f"v1.0-trainval/{name}.json")
    audit = {"schema_version": 2, "counts": {"invalid": 0, "correction_candidate": 1}, "metadata_sha256": hashes,
             "rows": [{"scene_name": name, "scene_token": name, "split": split,
                       "classification": category, "exact_pose_constant": category == "constant_pose"}
                      for name, split, category in (("scene-a", "train", "constant_pose"),
                                                   ("scene-b", "val", "correction_candidate"),
                                                   ("scene-c", "test", "outside_bounds"))]}
    report = root.parent / "audit.json"
    report.write_text(json.dumps(audit))
    return report


class FilterVirtualDatasetTest(unittest.TestCase):
    def test_full_subset_closure_assets_and_independence(self):
        for archived in (True, False):
            with self.subTest(archived=archived), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "source"
                audit = fixture(root, archived)
                before = {str(p.relative_to(root)): digest(p) for p in root.rglob("*") if p.is_file()}
                output = root.parent / "clean"
                report = build(root, output, audit, expected_excluded=1, devkit_check=False)
                self.assertEqual(report["retained_count"], 2)
                self.assertEqual(report["sample_count"], 162)
                self.assertEqual(report["validation"]["split_counts"], {"train": 1, "val": 0, "test": 1})
                self.assertFalse((output / "gts/scene-b").exists())
                self.assertEqual(len(list((output / "gts").rglob("labels.npz"))), 162)
                self.assertFalse(any(p.is_symlink() for p in output.rglob("*")))
                self.assertEqual(json.loads((output / "v1.0-trainval/instance.json").read_text())[0]["nbr_annotations"], 1)
                ann = json.loads((output / "v1.0-trainval/sample_annotation.json").read_text())[0]
                self.assertEqual((ann["token"], ann["prev"], ann["next"]), ("ann-c", "", ""))
                with (output / "nuscenes_style_infos_val.pkl").open("rb") as stream:
                    self.assertEqual(pickle.load(stream)["infos"], [])
                self.assertEqual(before, {str(p.relative_to(root)): digest(p) for p in root.rglob("*") if p.is_file()})
                with self.assertRaises(FileExistsError):
                    build(root, output, audit, expected_excluded=1, devkit_check=False)

    def test_changed_metadata_and_wrong_count_fail_before_writing(self):
        for changed in (True, False):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "source"
                audit = fixture(root, False)
                if changed:
                    with (root / "v1.0-trainval/ego_pose.json").open("a") as stream:
                        stream.write(" ")
                output = root.parent / "clean"
                with self.assertRaises(ValueError):
                    build(root, output, audit, expected_excluded=1 if changed else 2, devkit_check=False)
                self.assertFalse(output.exists())
                self.assertFalse(output.with_name("clean.partial").exists())

    def test_no_source_child_destination(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            audit = fixture(root, False)
            with self.assertRaises(ValueError):
                build(root, root / "clean", audit, expected_excluded=1, devkit_check=False)

    def test_both_occ_resolutions_are_filtered_and_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            audit = fixture(root, True)
            with zipfile.ZipFile(root / "gts.zip") as native, zipfile.ZipFile(root / "gts_0.2.zip", "w") as coarse:
                for name in native.namelist():
                    coarse.writestr(name.replace("gts/", "gts_0.2/", 1), native.read(name))
                coarse.writestr("gts_0.2/occ_meta.json", '{"voxel_size": [0.2, 0.2, 0.2]}')
            output = root.parent / "clean"
            report = build(root, output, audit, expected_excluded=1, devkit_check=False)
            self.assertEqual(report["occ_variants"], ["gts", "gts_0.2"])
            self.assertEqual(len(list((output / "gts_0.2").rglob("labels.npz"))), 162)
            self.assertFalse((output / "gts_0.2/scene-b").exists())
            self.assertEqual(json.loads((output / "gts_0.2/occ_meta.json").read_text())["voxel_size"], [.2, .2, .2])

    def test_missing_retained_occ_fails_before_copy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            audit = fixture(root, False)
            next((root / "gts/scene-a").rglob("labels.npz")).unlink()
            output = root.parent / "clean"
            with self.assertRaises(FileNotFoundError):
                build(root, output, audit, expected_excluded=1, devkit_check=False)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_name("clean.partial").exists())

    def test_archived_lidar_and_sample_token_training_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            audit = fixture(root, True)
            lidar_files = list((root / "samples/LIDAR_TOP").iterdir())
            with zipfile.ZipFile(root / "samples/LIDAR_TOP.zip", "w") as archive:
                archive.writestr("LIDAR_TOP/", "")
                for path in lidar_files:
                    archive.write(path, path.relative_to(root / "samples"))
                    path.unlink()
            for path in root.glob("nuscenes_style_infos_*.pkl"):
                with path.open("rb") as stream:
                    value = pickle.load(stream)
                for row in value["infos"]:
                    row["sample_token"] = row.pop("token")
                with path.open("wb") as stream:
                    pickle.dump(value, stream)
            output = root.parent / "clean"
            report = build(root, output, audit, expected_excluded=1, devkit_check=False)
            self.assertEqual(report["training_info_counts"], {"train": 81, "val": 0, "test": 81})
            copied = list((output / "samples/LIDAR_TOP").iterdir())
            self.assertEqual(len(copied), 162)
            self.assertTrue(all(path.stat().st_size > 0 for path in copied))


if __name__ == "__main__":
    unittest.main()
