from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
CHECK_SCRIPT = REPO_ROOT / "scripts" / "check_open_source_readiness.py"
SPEC = importlib.util.spec_from_file_location("check_open_source_readiness", CHECK_SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Cannot load {CHECK_SCRIPT}")
CHECKS = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CHECKS
SPEC.loader.exec_module(CHECKS)


class RepositoryContractTest(unittest.TestCase):
    def test_public_repository_contract(self) -> None:
        _files, findings = CHECKS.run_checks(REPO_ROOT)
        self.assertEqual([], findings)

    def test_public_scope_excludes_local_state(self) -> None:
        files = {CHECKS.relative(path, REPO_ROOT) for path in CHECKS.git_visible_files(REPO_ROOT)}
        self.assertFalse(any(path.startswith(".codex/") for path in files))
        self.assertFalse(any(path.startswith("docs/superpowers/") for path in files))
        self.assertFalse(any(path.startswith("plan/") for path in files))
        self.assertFalse(any(path.startswith("occ_render/job_scripts/") for path in files))


if __name__ == "__main__":
    unittest.main()
