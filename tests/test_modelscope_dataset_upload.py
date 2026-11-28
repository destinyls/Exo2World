import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from modelscope_dataset_release import prepare
from modelscope_dataset_upload import run
from test_modelscope_dataset_release import FakeHub, fixture


class BatchUploadTests(unittest.TestCase):
    def setup_release(self, root):
        config = fixture(root)
        config["shard_bytes"] = 10240
        summary = prepare(config, root / "data", root / "ready")
        summary.update(revision="master", total_shards=sum(d["shards"] for d in summary["datasets"]),
                       total_tar_bytes=sum(d["tar_bytes"] for d in summary["datasets"]))
        (root / "ready/summary.json").write_text(json.dumps(summary))

    def test_resume_after_first_shard_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, api = Path(tmp), FakeHub(1)
            self.setup_release(root)
            args = (root / "ready", root / "cache", root / "status.json")
            self.assertEqual(run(*args, api=api)["status"], "dry_run_no_upload")
            self.assertEqual(api.writes, 0)
            first = run(*args, execute=True, api=api, max_shards=1, discard_verified_cache=True)
            self.assertEqual(first["status"], "paused_after_shard_limit")
            self.assertFalse(list((root / "cache").rglob("*.tar")))
            final = run(*args, execute=True, api=api, discard_verified_cache=True)
            self.assertEqual(final["status"], "complete")
            self.assertEqual(final["verified_shards"], final["total_shards"])
            self.assertEqual(api.writes, final["total_shards"] + 3)
            self.assertTrue((root / "data/fixture/samples/CAM_FRONT/sample.bin").is_file())

    def test_public_repository_fails_before_packing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, api = Path(tmp), FakeHub(5)
            self.setup_release(root)
            with self.assertRaisesRegex(ValueError, "not confirmed private"):
                run(root / "ready", root / "cache", root / "status.json", execute=True, api=api)
            self.assertFalse((root / "cache").exists())
            self.assertEqual(json.loads((root / "status.json").read_text())["status"], "failed")
            self.assertEqual(api.writes, 0)

    def test_temporary_cookie_removed_only_after_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, api = Path(tmp), FakeHub(1)
            self.setup_release(root)
            home = root / "auth"
            cookie = home / "credentials/cookies"
            cookie.parent.mkdir(parents=True)
            cookie.write_bytes(b"test-only-placeholder")
            cookie.chmod(0o600)
            args = (root / "ready", root / "cache", root / "status.json")
            with patch.dict("os.environ", {"MODELSCOPE_HOME": str(home)}):
                run(*args, execute=True, api=api, max_shards=1, remove_cookie_on_complete=cookie)
                self.assertTrue(cookie.exists())
                final = run(*args, execute=True, api=api, remove_cookie_on_complete=cookie)
            self.assertEqual(final["status"], "complete")
            self.assertTrue(final["temporary_cookie_removed"])
            self.assertFalse(cookie.exists())

    def test_cookie_cleanup_rejects_unrelated_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, api = Path(tmp), FakeHub(1)
            self.setup_release(root)
            other = root / "unrelated"
            other.write_bytes(b"preserve")
            with patch.dict("os.environ", {"MODELSCOPE_HOME": str(root / "auth")}):
                with self.assertRaisesRegex(ValueError, "explicitly configured"):
                    run(root / "ready", root / "cache", root / "status.json", execute=True,
                        api=api, remove_cookie_on_complete=other)
            self.assertTrue(other.exists())
            self.assertEqual(api.writes, 0)


if __name__ == "__main__":
    unittest.main()
