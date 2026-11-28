from pathlib import Path
from types import SimpleNamespace

import pytest

from tasks.detection_3d.common.source_identity import (
    SCHEMA,
    code_hashes,
    verify_runtime_sources,
    verify_source_identity,
)

ROOT = Path(__file__).resolve().parents[1] / "tasks/detection_3d"


@pytest.mark.parametrize("model", ["bevdepth", "bevformer"])
def test_native_implementation_and_framework_are_fingerprinted(model):
    files = code_hashes(model)
    assert any(p.startswith(f"{model}/upstream/") for p in files)
    assert any(p.startswith("bevformer/mmdetection3d/") for p in files)
    assert "common/source_identity.py" in files
    assert "common/bevdepth_decode_repair.py" not in files
    assert not any(p.startswith("sparsebev/") for p in files)


@pytest.fixture
def source(tmp_path):
    for name in code_hashes("bevdepth"):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("original")
    return tmp_path


@pytest.mark.parametrize("change", ["add", "edit", "delete"])
def test_qualification_rejects_inventory_changes(source, change):
    identity = dict(model="bevdepth", source_identity_schema=SCHEMA, code_sha256=code_hashes("bevdepth", root=source))
    verify_source_identity(identity, root=source)
    path = next((source / "bevdepth/upstream").rglob("*.py"))
    if change == "delete":
        path.unlink()
    elif change == "edit":
        path.write_text("edited")
    else:
        path.with_name("new_operator.py").write_text("new implementation")
    with pytest.raises(ValueError, match="Source differs"):
        verify_source_identity(identity, root=source)


def test_unrelated_detector_and_generated_files_do_not_invalidate(source):
    before = code_hashes("bevdepth", root=source)
    for name in ("sparsebev/repair.py", "bevformer/evaluation.py", "bevformer/data.py", "bevdepth/sampling.py",
                 "bevdepth/upstream/build/extension.py", "bevdepth/upstream/weights.pth"):
        p = source / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("unrelated")
    assert code_hashes("bevdepth", root=source) == before


@pytest.mark.parametrize("model", ["bevdepth", "bevformer", "polarformer", "sparsebev", "streampetr", "bevdet4d", "bevformer_v2"])
def test_shared_sources_are_owned_by_common(model):
    files = code_hashes(model)
    assert {"common/sampling.py", "common/evaluation.py"} <= files.keys()
    assert not {"bevdepth/sampling.py", "bevformer/evaluation.py"} & files.keys()
    assert ("bevformer/data.py" in files) == (model == "bevformer")
    if model == "bevformer_v2":
        assert "bevformer/bootstrap.py" in files


@pytest.mark.parametrize("name", ["sampling", "evaluation"])
def test_shared_changes_invalidate_their_consumers(source, name):
    identity = dict(model="bevdepth", source_identity_schema=SCHEMA, code_sha256=code_hashes("bevdepth", root=source))
    (source / "common" / f"{name}.py").write_text("changed shared component")
    with pytest.raises(ValueError, match="Source differs"):
        verify_source_identity(identity, root=source)


def test_legacy_inventory_cannot_satisfy_new_qualification():
    with pytest.raises(ValueError, match="new qualification"):
        verify_source_identity(dict(model="bevdepth", code_sha256={}))


def test_missing_tree_and_unknown_features_fail_closed(source):
    with pytest.raises(ValueError, match="Unsupported"):
        code_hashes("bevdepth", root=source, features=["sparsebev_lr_v1"])
    with pytest.raises(FileNotFoundError):
        code_hashes("sparsebev", root=source)


def test_runtime_cannot_shadow_fingerprinted_framework():
    modules = {"bevdepth": SimpleNamespace(__file__=str(ROOT / "bevdepth/upstream/bevdepth/__init__.py")),
               "mmdet3d": SimpleNamespace(__file__=str(ROOT / "bevformer/mmdetection3d/mmdet3d/__init__.py"))}
    assert len(verify_runtime_sources("bevdepth", modules)) == 2
    modules["mmdet3d.detector"] = SimpleNamespace(__file__="/different-install/mmdet3d/detector.py")
    with pytest.raises(ValueError, match="outside the fingerprinted"):
        verify_runtime_sources("bevdepth", modules)
    with pytest.raises(ValueError, match="not loaded"):
        verify_runtime_sources("bevdepth", {})
