import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from modelscope_occ2video_upload import PREFIX, expected_files, matches


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.bundle = root / "model"
        self.bundle.mkdir()
        self.card = root / "README.md"
        self.card.write_text("model card")
        (self.bundle / "weights.bin").write_bytes(b"weights")
        self.row = {"path": "weights.bin", "bytes": 7,
                    "sha256": hashlib.sha256(b"weights").hexdigest()}
        self.manifest = {"status": "complete", "files": [self.row], "total_bytes": 7}
        self.save_manifest()

    def save_manifest(self):
        (self.bundle / "manifest.json").write_text(json.dumps(self.manifest))

    def test_exact_bundle_and_card(self):
        rows = expected_files(self.bundle, self.card)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[PREFIX + "/model/weights.bin"]["sha256"], self.row["sha256"])

    def test_unlisted_files_rejected(self):
        (self.bundle / "cookies").write_text("not a model asset")
        with self.assertRaises(ValueError):
            expected_files(self.bundle, self.card)

    def test_path_escape_rejected(self):
        self.row["path"] = "../README.md"
        self.save_manifest()
        with self.assertRaises(ValueError):
            expected_files(self.bundle, self.card)

    def test_modified_size_rejected(self):
        (self.bundle / "weights.bin").write_bytes(b"different weights")
        with self.assertRaises(ValueError):
            expected_files(self.bundle, self.card)

    def test_existing_equal_file_skipped(self):
        remote = SimpleNamespace(size=7, sha256=self.row["sha256"])
        self.assertTrue(matches(None, remote, "weights.bin", self.row))
        self.assertFalse(matches(None, None, "weights.bin", self.row))

    def test_conflict_never_overwritten(self):
        remote = SimpleNamespace(size=7, sha256="0" * 64)
        with self.assertRaises(ValueError):
            matches(None, remote, "weights.bin", self.row)


if __name__ == "__main__":
    unittest.main()
