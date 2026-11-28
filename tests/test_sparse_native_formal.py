"""Focused coverage for the new native SparseDrive/MomAD launch glue."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "tasks/e2e/common"


@pytest.mark.parametrize("model", ["sparsedrive", "momad"])
def test_isolated_build_keeps_model_and_freezes_coordinator(tmp_path, model):
    spec = importlib.util.spec_from_file_location("sparse_builder", COMMON / "build_sparse_formal.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    destination = tmp_path / model
    manifest = builder.build(model, destination)
    assert manifest["image_protocol"] == "gt_virtual_fourcam_native_v2"
    assert json.loads((destination / "formal_model.json").read_text())["model"] == model
    assert (destination / "_model_configure.py").read_bytes() == (ROOT / "tasks/e2e" / model / "configure.py").read_bytes()
    assert (destination / "_two_stage_run.py").read_bytes() == (ROOT / "tasks/e2e/diffusiondrive/two_stage_run.py").read_bytes()
    for name, expected in manifest["files"].items():
        assert hashlib.sha256((destination / name).read_bytes()).hexdigest() == expected
    with pytest.raises(FileExistsError):
        builder.build(model, destination)


def test_stage1_parent_changes_only_initializer_and_contract():
    tree = ast.parse((COMMON / "sparse_formal.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "bind_stage1_parent")
    calls = []
    namespace = {"validate": lambda *args: calls.append(args)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "bind", "exec"), namespace)
    hook = dict(type="SparseFormalContractHook", stage1_checkpoint="last")
    image_hook = dict(type="ImageProtocolContractHook", parent="last")
    cfg = SimpleNamespace(custom_hooks=[hook, image_hook], load_from="last", resume_from="old")
    namespace[fn.name](cfg, Path("/own/best/model.pth"))
    assert cfg.load_from == hook["stage1_checkpoint"] == "/own/best/model.pth"
    assert cfg.resume_from is None
    assert image_hook["parent"] == cfg.load_from
    assert calls == [(cfg, 2, cfg.load_from)]
    cfg.custom_hooks = []
    with pytest.raises(ValueError):
        namespace[fn.name](cfg, Path("/other/model.pth"))


def test_native_ego_pooling_has_one_token_and_valid_gradient():
    import torch
    # After the stride-32 backbone and stride-2 ego convolution: 11 x 20.
    x = torch.randn(2, 16, 11, 20, requires_grad=True)
    pooled = torch.nn.AvgPool2d((22 // 2, 40 // 2))(x)
    assert pooled.shape == (2, 16, 1, 1)
    torch.testing.assert_close(pooled, x.mean(dim=(-2, -1), keepdim=True))
    pooled.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 1 / 220))
