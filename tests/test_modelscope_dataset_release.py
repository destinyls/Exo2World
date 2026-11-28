import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from modelscope_dataset_release import (
    CAMERAS,
    Source,
    digest,
    finalize,
    metadata_matches,
    pack,
    prepare,
    require_private,
    restore,
    safe_relative,
    upload_shard,
)


def fixture(root: Path, zipped: bool = False) -> dict:
    source = root / "data" / "fixture"
    tables = source / "v1.0-trainval"
    tables.mkdir(parents=True)
    rows = {
        "scene": [{"token": "scene", "name": "scene-001"}],
        "sample": [{"token": "sample", "scene_token": "scene"}],
        "split": {"train": ["scene-001"], "val": [], "test": []},
        "sensor": [], "calibrated_sensor": [], "sample_data": [], "map": [],
    }
    for camera in (*CAMERAS, "LIDAR_TOP"):
        rows["sensor"].append({"token": camera, "channel": camera})
        rows["calibrated_sensor"].append({"token": camera, "sensor_token": camera})
        filename = f"samples/{camera}/sample.bin"
        rows["sample_data"].append({"sample_token": "sample", "calibrated_sensor_token": camera,
                                    "is_key_frame": True, "filename": filename, "width": 1280, "height": 704})
        p = source / filename
        p.parent.mkdir(parents=True)
        p.write_bytes(camera.encode() * 30)
    for name, values in rows.items():
        (tables / f"{name}.json").write_text(json.dumps(values))
    for component in ("gts", "gts_0.2"):
        p = source / component / "scene-001/sample/labels.npz"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"occ-fixture" * 100)
    if zipped:
        for component in ("v1.0-trainval", "gts", "gts_0.2"):
            with zipfile.ZipFile(source / f"{component}.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for p in sorted((source / component).rglob("*")):
                    if p.is_file():
                        archive.write(p, p.relative_to(source))
            shutil.rmtree(source / component)
    return {"repo_id": "xiaoyan/Exo2World", "revision": "master", "remote_prefix": "Dataset",
            "repo_type": "dataset", "required_visibility": "private",
            "license_status": "not_confirmed", "shard_bytes": 20480,
            "datasets": [{"name": "fixture", "scenes": 1, "samples": 1, "rgb": "real",
                          "size": [1280, 704], "parent": None}]}


class FakeHub:
    def __init__(self, visibility="private"):
        self.visibility = visibility
        self.files = {}
        self.payloads = {}
        self.writes = 0

    def get_repo(self, *args, **kwargs):
        return SimpleNamespace(visibility=self.visibility)

    def list_repo_files(self, **kwargs):
        return list(self.files.values())

    def upload_file(self, path_or_fileobj, path_in_repo, **kwargs):
        raw = Path(path_or_fileobj).read_bytes()
        self.files[path_in_repo] = SimpleNamespace(path=path_in_repo, size=len(raw),
                                                  sha256=hashlib.sha256(raw).hexdigest())
        self.payloads[path_in_repo] = raw
        self.writes += 1

    def download_file(self, file_path, cache_dir, **kwargs):
        path = Path(cache_dir) / "download"
        path.write_bytes(self.payloads[file_path])
        return str(path)


class DatasetReleaseTests(unittest.TestCase):
    def test_metadata_readback_delay_retries_without_reupload(self):
        class NotExistError(Exception):
            pass

        class DelayedHub(FakeHub):
            def __init__(self):
                super().__init__(1)
                self.reads = {}

            def download_file(self, file_path, **kwargs):
                self.reads[file_path] = self.reads.get(file_path, 0) + 1
                if self.reads[file_path] == 1:
                    raise NotExistError("not visible yet")
                return super().download_file(file_path=file_path, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            root, api = Path(tmp), DelayedHub()
            prepare(fixture(root), root / "data", root / "release")
            target = root / "release/fixture"
            packed = pack(target, 1, root / "cache")
            upload_shard(target, root / "cache" / packed["file"], True, api)
            with patch("modelscope_dataset_release.time.sleep") as sleep:
                self.assertEqual(finalize(target, True, api)["status"], "complete")
            self.assertEqual(sleep.call_count, 3)
            self.assertEqual(api.writes, 4)
            self.assertEqual(list(api.files)[-1], "Dataset/fixture/completion.json")

    def test_metadata_readback_exhaustion_blocks_completion_then_resumes(self):
        class NotExistError(Exception):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            root, api = Path(tmp), FakeHub(1)
            prepare(fixture(root), root / "data", root / "release")
            target = root / "release/fixture"
            packed = pack(target, 1, root / "cache")
            upload_shard(target, root / "cache" / packed["file"], True, api)
            original = api.download_file

            def unavailable(file_path, **kwargs):
                if file_path.endswith("/release.json"):
                    raise NotExistError("unavailable")
                return original(file_path=file_path, **kwargs)

            with patch.object(api, "download_file", side_effect=unavailable) as download:
                with patch("modelscope_dataset_release.time.sleep") as sleep:
                    with self.assertRaises(NotExistError):
                        finalize(target, True, api)
            self.assertEqual(download.call_count, 6)
            self.assertEqual(sleep.call_count, 4)
            self.assertEqual(api.writes, 3)
            self.assertNotIn("Dataset/fixture/completion.json", api.files)
            self.assertFalse((target / "upload_complete.json").exists())
            self.assertEqual(finalize(target, True, api)["status"], "complete")
            self.assertEqual(api.writes, 4)

    def test_metadata_readback_does_not_hide_permission_or_hash_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, api = Path(tmp), FakeHub(1)
            local = root / "metadata.json"
            local.write_bytes(b"expected")
            with patch.object(api, "download_file", side_effect=PermissionError) as download:
                with patch("modelscope_dataset_release.time.sleep") as sleep:
                    with self.assertRaises(PermissionError):
                        metadata_matches(api, {}, "metadata.json", local)
            self.assertEqual(download.call_count, 1)
            sleep.assert_not_called()
            api.payloads["metadata.json"] = b"tampered"
            self.assertFalse(metadata_matches(api, {}, "metadata.json", local))

    def test_nested_lidar_zip_restores_canonical_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            source = root / "data/fixture"
            lidar = source / "samples/LIDAR_TOP/sample.bin"
            expected = lidar.read_bytes()
            with zipfile.ZipFile(source / "samples/LIDAR_TOP.zip", "w") as archive:
                archive.write(lidar, "LIDAR_TOP/sample.bin")
            lidar.unlink()
            prepare(config, root / "data", root / "release")
            target = root / "release/fixture"
            records = [json.loads(line) for line in (target / "files.jsonl").read_text().splitlines()]
            record = next(r for r in records if r["path"] == "samples/LIDAR_TOP/sample.bin")
            self.assertEqual(record["member"], "LIDAR_TOP/sample.bin")
            receipt = pack(target, record["shard"], root / "cache")
            with tarfile.open(root / "cache" / receipt["file"]) as archive:
                self.assertEqual(archive.extractfile(record["path"]).read(), expected)

    def test_private_visibility_enum_and_unknown_fail_closed(self):
        for visibility in (1, "private"):
            require_private(FakeHub(visibility), {"repo_id": "owner/repo", "required_visibility": "private"})
        for visibility in (5, "public", None, True, "1"):
            with self.subTest(visibility=visibility), self.assertRaises(ValueError):
                require_private(FakeHub(visibility), {"repo_id": "owner/repo", "required_visibility": "private"})

    def test_multishard_upload_finalize_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root, zipped=True)
            config["shard_bytes"] = 10240
            summary = prepare(config, root / "data", root / "release")
            self.assertGreater(summary["datasets"][0]["shards"], 1)
            target, api = root / "release/fixture", FakeHub(1)
            with self.assertRaises(FileNotFoundError):
                finalize(target, True, api)
            for shard in range(1, summary["datasets"][0]["shards"] + 1):
                receipt = pack(target, shard, root / "cache")
                upload_shard(target, root / "cache" / receipt["file"], True, api)
            writes = api.writes
            self.assertEqual(finalize(target, False, api)["status"], "dry_run_no_upload")
            self.assertEqual(api.writes, writes)
            self.assertEqual(finalize(target, True, api)["status"], "complete")
            self.assertEqual(api.writes, writes + 3)
            for path, record in api.files.items():
                if not path.endswith(".tar"):
                    record.sha256 = None
            finalize(target, True, api)
            self.assertEqual(api.writes, writes + 3)
            package = root / "download"
            for path, raw in api.payloads.items():
                local = package / path.removeprefix("Dataset/fixture/")
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(raw)
            restored = restore(package, root / "restored")
            self.assertEqual(restored["status"], "restored")
            with Source(root / "data/fixture") as source:
                for line in (target / "files.jsonl").read_text().splitlines():
                    record = json.loads(line)
                    with source.open_record(record) as stream:
                        self.assertEqual((root / "restored" / record["path"]).read_bytes(), stream.read())
            archive = next((package / "archives").glob("*.tar"))
            archive.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Corrupted archive"):
                restore(package, root / "corrupt-restore")
            api.payloads["Dataset/fixture/README.md"] = b"conflicting content"
            with self.assertRaisesRegex(ValueError, "refusing overwrite"):
                finalize(target, True, api)

    def test_restore_rejects_tar_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "package"
            (package / "archives").mkdir(parents=True)
            archive = package / "archives/part-000001.tar"
            with tarfile.open(archive, "w") as stream:
                stream.addfile(tarfile.TarInfo("../escape"))
            (package / "completion.json").write_text(json.dumps({
                "status": "complete", "dataset": "fixture", "archives": [{
                    "file": archive.name, "bytes": archive.stat().st_size,
                    "sha256": digest(archive), "files": 1}]}))
            with self.assertRaises(ValueError):
                restore(package, root / "restored")
            self.assertFalse((root / "escape").exists())

    def test_unused_camera_archives_are_not_duplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            (root / "data/fixture/samples/CAM_BACK.zip").write_bytes(b"x" * 30000)
            prepare(config, root / "data", root / "release")
            self.assertNotIn("CAM_BACK.zip", (root / "release/fixture/files.jsonl").read_text())

    def test_directory_and_zip_roundtrip_preserve_all_payloads(self):
        for zipped in (False, True):
            with self.subTest(zipped=zipped), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config = fixture(root, zipped)
                summary = prepare(config, root / "data", root / "release")
                target = root / "release/fixture"
                records = [json.loads(x) for x in (target / "files.jsonl").read_text().splitlines()]
                restored = {}
                for shard in range(1, summary["datasets"][0]["shards"] + 1):
                    receipt = pack(target, shard, root / "cache")
                    self.assertLessEqual(receipt["bytes"], config["shard_bytes"])
                    self.assertEqual(receipt, pack(target, shard, root / "cache"))
                    with tarfile.open(root / "cache" / receipt["file"]) as archive:
                        for member in archive:
                            self.assertTrue(member.isfile())
                            restored[member.name] = archive.extractfile(member).read()
                with Source(root / "data/fixture") as source:
                    for record in records:
                        with source.open_record(record) as stream:
                            self.assertEqual(restored[record["path"]], stream.read())
                self.assertEqual(set(restored), {r["path"] for r in records})
                self.assertNotIn(str(root), (target / "public/release.json").read_text())

    def test_missing_referenced_payload_blocks_prepare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            (root / "data/fixture/samples/CAM_FRONT/sample.bin").unlink()
            with self.assertRaisesRegex(ValueError, "referenced payloads absent"):
                prepare(config, root / "data", root / "release")
            self.assertFalse((root / "release/summary.json").exists())

    def test_symlink_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            p = root / "data/fixture/samples/CAM_FRONT/sample.bin"
            p.unlink()
            p.symlink_to(root / "data/fixture/samples/CAM_BACK/sample.bin")
            with self.assertRaisesRegex(ValueError, "Symlink"):
                prepare(config, root / "data", root / "release")

    def test_source_mutation_blocks_packing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            prepare(config, root / "data", root / "release")
            target = root / "release/fixture"
            records = [json.loads(x) for x in (target / "files.jsonl").read_text().splitlines()]
            changed = records[0]
            (root / "data/fixture" / changed["path"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Source changed"):
                pack(target, changed["shard"], root / "cache")

    def test_private_only_dry_run_resume_and_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            prepare(config, root / "data", root / "release")
            target = root / "release/fixture"
            receipt = pack(target, 1, root / "cache")
            archive = root / "cache" / receipt["file"]
            public = FakeHub("public")
            self.assertEqual(upload_shard(target, archive, False, public)["status"], "dry_run_no_upload")
            with self.assertRaisesRegex(ValueError, "not confirmed private"):
                upload_shard(target, archive, True, public)
            self.assertEqual(public.writes, 0)
            private = FakeHub()
            first = upload_shard(target, archive, True, private)
            upload_shard(target, archive, True, private)
            self.assertEqual(private.writes, 1)
            private.files[first["remote_path"]].sha256 = "wrong"
            with self.assertRaisesRegex(ValueError, "refusing overwrite"):
                upload_shard(target, archive, True, private)

    def test_path_traversal_is_rejected(self):
        for value in ("../secret", "/root/secret", "a/../../secret", "a\\b", ".", "a//b"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                safe_relative(value)

    def test_inventory_mutation_blocks_packing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            prepare(config, root / "data", root / "release")
            target = root / "release/fixture"
            with (target / "files.jsonl").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "Inventory changed"):
                pack(target, 1, root / "cache")


if __name__ == "__main__":
    unittest.main()
