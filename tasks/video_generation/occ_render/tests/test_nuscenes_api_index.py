from __future__ import annotations

import sys
import unittest
from pathlib import Path


DATA_PROCESSING = Path(__file__).resolve().parents[1] / "data_processing"
sys.path.insert(0, str(DATA_PROCESSING))

from nuscenes_api_index import DEFAULT_CAMERAS, resolve_camera_names  # noqa: E402


class ResolveCameraNamesTest(unittest.TestCase):
    def test_prefers_cli_then_metadata_then_default(self) -> None:
        metadata = [{"camera_names": ["META_FRONT", "META_BACK"]}]
        self.assertEqual(
            resolve_camera_names(metadata, 0, camera_names="CLI_FRONT,CLI_BACK"),
            ("CLI_FRONT", "CLI_BACK"),
        )
        self.assertEqual(resolve_camera_names(metadata, 0), ("META_FRONT", "META_BACK"))
        self.assertEqual(resolve_camera_names([], 0), DEFAULT_CAMERAS)

    def test_rejects_duplicate_or_mismatched_camera_contract(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicates"):
            resolve_camera_names([], 0, camera_names="CAM_FRONT,CAM_FRONT")
        with self.assertRaisesRegex(ValueError, "num_camera_views=4"):
            resolve_camera_names([], 0, camera_names="CAM_FRONT,CAM_BACK", num_camera_views=4)


if __name__ == "__main__":
    unittest.main()
