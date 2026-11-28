"""The model reorganization must preserve imports without publishing local state."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_open_source_readiness as checks
import export_source_release as release
import source_layout as layout


class SourceLayoutTests(unittest.TestCase):
    def fixture(self, root):
        for target in layout.COMPATIBILITY_PATHS.values():
            (root / target).mkdir(parents=True, exist_ok=True)
        layout.create_compatibility_links(root)
        return [root / name for name in layout.COMPATIBILITY_PATHS]

    def test_canonical_modules_are_real_directories_with_one_copy(self):
        for alias, canonical in layout.COMPATIBILITY_PATHS.items():
            self.assertTrue((ROOT / canonical).is_dir())
            self.assertFalse((ROOT / canonical).is_symlink())
            self.assertTrue(layout.is_compatibility_link(ROOT / alias, ROOT))
            self.assertTrue((ROOT / alias / "README.md").samefile(ROOT / canonical / "README.md"))

    def test_canonical_and_legacy_mappings_round_trip(self):
        for alias, canonical in layout.COMPATIBILITY_PATHS.items():
            self.assertEqual(layout.canonical_path(alias + "/model.py"), canonical + "/model.py")
            self.assertEqual(layout.canonical_path(canonical + "/model.py"), canonical + "/model.py")
        for alias, canonical in layout.LEGACY_PATHS.items():
            self.assertEqual(layout.legacy_path(canonical + "/model.py"), alias + "/model.py")
        self.assertEqual(layout.canonical_path("occ_render_unrelated/model.py"), "occ_render_unrelated/model.py")

    def test_nested_renderer_alias_resolves_to_task_owned_sibling(self):
        for prefix in ["occ_render", "models/VideoGeneration", "tasks/video_generation/occ_render"]:
            path = prefix + "/occ_rasterizer/render.py"
            self.assertEqual(layout.canonical_path(path), "tasks/video_generation/occ_rasterizer/render.py")
            self.assertEqual(layout.legacy_path(path), "occ_rasterizer/render.py")

    def test_occupancy_rename_preserves_canonical_and_legacy_entrypoints(self):
        canonical = ROOT / "tasks/occupancy"
        legacy = ROOT / "tasks/occupancy_prediction"
        self.assertFalse(canonical.is_symlink())
        self.assertTrue(legacy.is_symlink())
        self.assertTrue((canonical / "common/grid.py").samefile(legacy / "common/grid.py"))
        for namespace in ("tasks.occupancy", "tasks.occupancy_prediction"):
            result = subprocess.run(
                [sys.executable, "-m", namespace + ".tools.fetch_sources", "--help"],
                cwd=ROOT, text=True, capture_output=True, timeout=20,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--output", result.stdout)
        self.assertEqual(layout.canonical_path("tasks/occupancy_prediction/tools/train.py"),
                         "tasks/occupancy/tools/train.py")
        self.assertTrue(release.selected("tasks/occupancy_prediction/common/grid.py"))
        self.assertTrue(release.selected("tasks/occupancy/common/grid.py"))

    def test_working_source_set_has_no_duplicate_alias_children_or_artifacts(self):
        names = [path.relative_to(ROOT).as_posix() for path in checks.git_visible_files(ROOT)]
        self.assertEqual(len(names), len(set(names)))
        for name in names:
            self.assertFalse(any(name.startswith(old + "/") for old in layout.COMPATIBILITY_PATHS), name)
            self.assertFalse(name.startswith(("local/", "outputs/", "temp/")), name)
            self.assertFalse(layout.legacy_path(name).startswith(checks.LOCAL_ONLY_PREFIXES), name)

    def test_release_accepts_only_the_allowlisted_internal_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            links = self.fixture(root)
            self.assertEqual(checks.check_file_boundaries(root, links), [])
            rogue = root / "extra-link"
            rogue.symlink_to("models/VideoGeneration", target_is_directory=True)
            self.assertTrue(checks.check_file_boundaries(root, [rogue]))

    def test_wrong_missing_and_absolute_targets_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            alias = root / "occ_render"
            for target in ["tasks/detection_3d/bevformer", "missing", str(root / "tasks/video_generation/occ_render")]:
                alias.unlink()
                alias.symlink_to(target, target_is_directory=True)
                self.assertFalse(layout.is_compatibility_link(alias, root))
                self.assertTrue(checks.check_file_boundaries(root, [alias]))

    def test_alias_cannot_escape_through_a_canonical_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            root.mkdir()
            outside = Path(directory) / "outside"
            (outside / "video_generation/occ_render").mkdir(parents=True)
            (root / "tasks").symlink_to(outside, target_is_directory=True)
            alias = root / "occ_render"
            alias.symlink_to("tasks/video_generation/occ_render", target_is_directory=True)
            self.assertFalse(layout.is_compatibility_link(alias, root))

    def test_create_aliases_never_overwrites_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            with self.assertRaises(FileExistsError):
                layout.create_compatibility_links(root)

    def test_manifest_detects_alias_retargeting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            links = self.fixture(root)
            records = [release.file_record(path, root) for path in links]
            (root / release.MANIFEST).write_text(json.dumps({"files": records}))
            with patch.object(release, "run_checks", return_value=(links, [])):
                self.assertEqual(release.verify_release(root)["status"], "passed")
                alias = root / "occ_render"
                alias.unlink()
                alias.symlink_to("models/BEVFormer", target_is_directory=True)
                with self.assertRaisesRegex(ValueError, "alias changed"):
                    release.verify_release(root)

    def test_canonical_sources_are_release_scope_but_local_archive_is_not(self):
        for name in ["models/README.md", "models/VideoGeneration/videox_fun/model.py",
                     "models/DiffusionDrive/upstream/LICENSE", "models/BEVFormer/bootstrap.py",
                     "tasks/README.md", "tasks/planning/README.md", "tasks/video_generation/README.md",
                     "tasks/detection_3d/README.md", "tasks/planning/diffusiondrive/upstream/LICENSE",
                     "tasks/video_generation/occ_render/videox_fun/model.py",
                     "tasks/video_generation/occ_rasterizer/render.py", "tasks/detection_3d/bevformer/bootstrap.py"]:
            self.assertTrue(release.selected(name))
        for name in ["local/VideoGeneration/train.py", "models/MomAD/model.py", "outputs/weights.pth",
                     "tasks/planning/momad/upstream/model.py", "tasks/unknown/model.py"]:
            self.assertFalse(release.selected(name))

    def test_alias_links_are_relative_for_relocatable_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "before"
            root.mkdir()
            self.fixture(root)
            new = Path(directory) / "after"
            root.rename(new)
            for rel in layout.COMPATIBILITY_PATHS:
                self.assertFalse(Path(os.readlink(new / rel)).is_absolute())
                self.assertTrue(layout.is_compatibility_link(new / rel, new))


if __name__ == "__main__":
    unittest.main()
