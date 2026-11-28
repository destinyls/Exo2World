"""Publication boundary and archive provenance, without network or model imports."""
import hashlib
import json
from pathlib import Path

import pytest

from tasks.e2e.common import fetch_sources
from tasks.e2e.common.source_provenance import upstream_identity

ROOT = Path(__file__).resolve().parents[1]


def test_all_task_families_and_momad_source_included():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from export_source_release import selected
    for path in ("tasks/occupancy_prediction/common/dataset.py",
                 "tasks/e2e/momad/adapted/open_loop/requirement.txt",
                 "requirements-dataset-release.txt"):
        assert selected(path)
    for path in ("tasks/e2e/bev_planner/upstream/model.py",
                 "tasks/e2e/gaussianad/upstream/model.py", "temp/private.json"):
        assert not selected(path)
    assert (ROOT / "tasks/e2e/momad/adapted/LICENSE").is_file()
    assert len(json.loads((ROOT / "tasks/occupancy_prediction/sources.json").read_text())) == 10


def test_gitless_vendor_uses_pinned_identity_and_detects_changed_source(tmp_path):
    e2e = tmp_path / "tasks/e2e"
    source = e2e / "ssr/upstream"
    source.mkdir(parents=True)
    file = source / "model.py"
    file.write_text("pass\n")
    spec = dict(repository="https://github.com/example/model.git", revision="a" * 40)
    (e2e / "sources.json").write_text(json.dumps(dict(ssr=spec)))
    prefix = "tasks/e2e/ssr/upstream"
    manifest = dict(base_commits={prefix: spec["revision"]}, files=[dict(
        path=prefix + "/model.py", sha256=hashlib.sha256(file.read_bytes()).hexdigest())])
    (tmp_path / "VENDOR_SOURCE_MANIFEST.json").write_text(json.dumps(manifest))
    assert upstream_identity(source)["upstream_commit"] == spec["revision"]
    file.write_text("changed\n")
    with pytest.raises(ValueError, match="changed"):
        upstream_identity(source)


def test_fetch_requires_terms_and_never_starts_network_implicitly(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("network must not run")
    monkeypatch.setattr(fetch_sources.subprocess, "run", unexpected)
    with pytest.raises(ValueError, match="terms"):
        fetch_sources.fetch("gaussianad")
