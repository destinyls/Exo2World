"""Targeted regression for clipped exponential depth, not model qualification."""
import ast
import importlib.util
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "sparsedrive_stable_depth", ROOT / "tasks/e2e/sparsedrive/stable_depth.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_finite_forward_gradient_and_update_exact(dtype):
    raw = torch.linspace(-10, 8, 64, dtype=dtype)
    old, new = raw.clone().requires_grad_(), raw.clone().requires_grad_()
    weight = torch.linspace(-1, 1, 64, dtype=dtype)
    before, after = old.exp(), MODULE.depth_exp(new)
    assert torch.equal(before, after)
    (before * weight).sum().backward()
    (after * weight).sum().backward()
    assert torch.equal(old.grad, new.grad)
    with torch.no_grad():
        old.add_(old.grad, alpha=-1e-4)
        new.add_(new.grad, alpha=-1e-4)
    assert torch.equal(old, new)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_clipped_overflow_has_zero_gradient(dtype):
    a = torch.tensor([2., 1000.], dtype=dtype, requires_grad=True)
    b = a.detach().clone().requires_grad_()
    old = (a.exp().clamp(0, 60) - 10).abs().mean()
    new = (MODULE.depth_exp(b).clamp(0, 60) - 10).abs().mean()
    assert torch.equal(old, new)
    old.backward()
    new.backward()
    assert torch.isnan(a.grad[1])
    assert torch.isfinite(b.grad).all()
    assert a.grad[0] == b.grad[0]
    assert b.grad[1] == 0


def test_unmasked_overflow_remains_visible():
    x = torch.tensor([1000.], requires_grad=True)
    MODULE.depth_exp(x).sum().backward()
    assert torch.isinf(x.grad).all()


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_input_is_not_hidden(value):
    x = torch.tensor([value], requires_grad=True)
    (MODULE.depth_exp(x) * 0).sum().backward()
    assert not torch.isfinite(x.grad).all()


def test_pinned_patch_has_no_inference_change():
    path = ROOT / "tasks/e2e/sparsedrive/upstream/projects/mmdet3d_plugin/models/blocks.py"
    patched = MODULE.patch_depth_source(path.read_text())
    compile(patched, str(path), "exec")
    assert "if self.training else logits.exp()" in patched
    with pytest.raises(ValueError):
        MODULE.patch_depth_source(patched)


@pytest.mark.parametrize("separate_loss", [False, True])
def test_real_depth_head_training_call_paths(separate_loss):
    path = ROOT / "tasks/e2e/sparsedrive/upstream/projects/mmdet3d_plugin/models/blocks.py"
    tree = ast.parse(MODULE.patch_depth_source(path.read_text()))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DenseDepthNet")
    node.decorator_list = []
    namespace = dict(torch=torch, nn=torch.nn, BaseModule=torch.nn.Module,
                     depth_exp=MODULE.depth_exp, autocast=lambda **kwargs: nullcontext())
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    model = namespace["DenseDepthNet"](embed_dims=1).train()
    with torch.no_grad():
        model.depth_layers[0].weight.fill_(1)
        model.depth_layers[0].bias.zero_()
    features = [torch.tensor([2., 1000.]).reshape(1, 1, 1, 1, 2).requires_grad_()]
    target = [torch.ones(1, 1, 1, 2)]
    loss = model.loss(model(features), target) if separate_loss else model(features, gt_depths=target)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert torch.isfinite(features[0].grad).all()
