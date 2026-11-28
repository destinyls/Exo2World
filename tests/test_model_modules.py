"""Source-only module packaging checks; no accelerator or remote operations."""

import ast
import importlib.util
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


IMPORT = load("dd_source_import", ROOT / "reproductions/diffusiondrive/import_source.py")
EXPORT = load("vendor_source_export", ROOT / "scripts/export_vendor_sources.py")


class SourceImportTests(unittest.TestCase):
    def fixture(self, root):
        source = root / "source"
        source.mkdir()
        for name in IMPORT.ROOT_FILES:
            (source / name).write_text("source fixture\n")
        config = source / "projects/configs/diffusiondrive_configs/test.py"
        config.parent.mkdir(parents=True)
        config.write_text('_base_ = "/prior/provenance/configs/train.py"\n')
        base = root / "base.py"
        base.write_text('model = dict(type="Model")\n')
        return source, base

    def test_import_normalizes_only_paths_and_excludes_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, base = self.fixture(root)
            model = source / "projects/model.py"
            model.write_text("def forward(x):\n    return x * 2\n")
            (source / "projects/weight.pth").write_bytes(b"not source")
            (source / "projects/op.so").write_bytes(b"not source")
            destination = root / "module/upstream"
            manifest = IMPORT.import_source(source, base, destination)
            self.assertEqual((destination / "projects/model.py").read_bytes(), model.read_bytes())
            self.assertFalse((destination / "projects/weight.pth").exists())
            self.assertFalse((destination / "projects/op.so").exists())
            self.assertEqual(IMPORT.verify(destination)["status"], "passed")
            self.assertEqual(sum(r["path_normalized"] for r in manifest["files"]), 1)

    def test_import_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, base = self.fixture(root)
            destination = root / "module/upstream"
            IMPORT.import_source(source, base, destination)
            with self.assertRaises(FileExistsError):
                IMPORT.import_source(source, base, destination)

    def test_import_rejects_source_symlinks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, base = self.fixture(root)
            (source / "projects/link.py").symlink_to(base)
            with self.assertRaises(ValueError):
                IMPORT.import_source(source, base, root / "module/upstream")

    def test_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, base = self.fixture(root)
            destination = root / "module/upstream"
            IMPORT.import_source(source, base, destination)
            (destination / "LICENSE").write_text("changed")
            with self.assertRaises(ValueError):
                IMPORT.verify(destination)

    def test_extra_source_is_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, base = self.fixture(root)
            destination = root / "module/upstream"
            IMPORT.import_source(source, base, destination)
            (destination / "extra.py").write_text("pass")
            with self.assertRaises(ValueError):
                IMPORT.verify(destination)


class VendorExportTests(unittest.TestCase):
    def fixture(self, root):
        source = root / "vendor"
        source.mkdir()
        (source / "LICENSE").write_text("license")
        (source / "model.py").write_text("pass\n")
        return source

    def test_export_preserves_source_and_excludes_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.fixture(root)
            (source / "weight.pth").write_bytes(b"weight")
            result = EXPORT.export_sources(root, root / "out", ("vendor",))
            self.assertEqual(len(result["files"]), 2)
            self.assertEqual((root / "out/vendor/model.py").read_bytes(), (source / "model.py").read_bytes())
            self.assertFalse((root / "out/vendor/weight.pth").exists())
            self.assertTrue((root / "out/VENDOR_SOURCE_MANIFEST.json").is_file())

    def test_export_refuses_overwrite_or_source_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.fixture(root)
            with self.assertRaises(FileExistsError):
                EXPORT.export_sources(root, source, ("vendor",))
            with self.assertRaises(ValueError):
                EXPORT.export_sources(root, source / "new", ("vendor",))

    def test_export_rejects_external_symlink(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.fixture(root)
            outside = root / "private.py"
            outside.write_text("private")
            (source / "link.py").symlink_to(outside)
            with self.assertRaises(ValueError):
                EXPORT.export_sources(root, root / "out", ("vendor",))

    def test_nested_git_exports_working_modification_not_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.fixture(root)
            subprocess.run(["git", "init", "-q", str(source)], check=True)
            subprocess.run(["git", "-C", str(source), "add", "LICENSE", "model.py"], check=True)
            subprocess.run(["git", "-C", str(source), "-c", "user.name=Test", "-c",
                            "user.email=test@example.com", "commit", "-qm", "fixture"], check=True)
            (source / "model.py").write_text("changed = True\n")
            result = EXPORT.export_sources(root, root / "out", ("vendor",))
            self.assertEqual((root / "out/vendor/model.py").read_text(), "changed = True\n")
            self.assertFalse((root / "out/vendor/.git").exists())
            self.assertTrue(result["base_commits"]["vendor"])


class LocalModuleContractTests(unittest.TestCase):
    def test_imported_source_hashes_and_python_syntax(self):
        source = ROOT / "reproductions/diffusiondrive/upstream"
        self.assertEqual(IMPORT.verify(source)["status"], "passed")
        for path in source.rglob("*.py"):
            ast.parse(path.read_text(), filename=str(path))

    def test_all_config_bases_exist_locally_without_cycles(self):
        config_root = (ROOT / "reproductions/diffusiondrive/upstream/projects/configs").resolve()

        def visit(path, stack):
            self.assertNotIn(path, stack)
            self.assertTrue(path.is_relative_to(config_root))
            self.assertTrue(path.is_file(), str(path))
            for node in ast.parse(path.read_text()).body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "_base_" for t in node.targets
                ):
                    bases = ast.literal_eval(node.value)
                    for base in [bases] if isinstance(bases, str) else bases:
                        self.assertFalse(Path(base).is_absolute())
                        visit((path.parent / base).resolve(), stack + [path])

        for path in config_root.rglob("*.py"):
            visit(path, [])

    def test_model_changes_from_imported_baseline_are_explicit(self):
        manifest = json.loads((ROOT / "reproductions/diffusiondrive/SOURCE_MANIFEST.json").read_text())
        for row in manifest["files"]:
            if row["path"].startswith("projects/mmdet3d_plugin/"):
                if row["source_sha256"] != row["sha256"]:
                    self.assertTrue(row.get("local_modification"))
                    self.assertEqual(row["working_tree_sha256"], row["sha256"])

    def test_module_readme_links_exist(self):
        paths = ["README.md", "tasks/video_generation/occ_render/README.md", "reproductions/README.md",
                 "tasks/planning/diffusiondrive/README.md", "tasks/detection_3d/bevformer/README.md",
                 "tasks/video_generation/occ_rasterizer/README.md", "models/README.md", "tasks/README.md",
                 "tasks/video_generation/README.md", "tasks/planning/README.md", "tasks/detection_3d/README.md",
                 "docs/workspace-layout.md", "docs/model-modules.md", "THIRD_PARTY_NOTICES.md"]
        for rel in paths:
            path = ROOT / rel
            for link in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", path.read_text()):
                if link.startswith(("https:", "http:", "#", "mailto:")):
                    continue
                target = link.split("#", 1)[0]
                self.assertTrue((path.parent / target).exists(), f"{rel}: {target}")


if __name__ == "__main__":
    unittest.main()
