"""Time/group alignment in the native SparseBEV sampling operator."""

import ast
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tasks/detection_3d/sparsebev/upstream/models/sparsebev_sampling.py"


def sampling_function():
    tree = ast.parse(SOURCE.read_text())
    method = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "sampling_4d")
    wrapper = SOURCE.parent / "csrc/wrapper.py"
    fallback = next(n for n in ast.parse(wrapper.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "msmv_sampling_pytorch")
    scope = {"torch": torch, "F": torch.nn.functional, "DUMP": SimpleNamespace(enabled=False)}
    exec(compile(ast.Module(body=[fallback], type_ignores=[]), str(wrapper), "exec"), scope)
    scope["msmv_sampling"] = scope["msmv_sampling_pytorch"]
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE), "exec"), scope)
    return scope["sampling_4d"]


@pytest.mark.parametrize("batch,frames,groups", [(1, 8, 4), (2, 3, 2), (1, 1, 4)])
def test_scale_weights_and_gradients_follow_time_group_feature_order(batch, frames, groups):
    queries, points, levels, cameras = 2, 2, 4, 4
    # All projections land inside view zero. Features distinguish every batch,
    # time, group and pyramid level; weights distinguish queries and points too.
    xyz = torch.ones(batch, queries, frames, groups, points, 3)
    projection = torch.eye(4).repeat(batch, frames * cameras, 1, 1)
    base = torch.arange(batch * frames * groups, dtype=torch.float64).reshape(-1, 1, 1, 1, 1)
    parameters = [(base * 100 + level + 1).clone().requires_grad_() for level in range(levels)]
    features = [value.expand(-1, 1, cameras, 2, 2) for value in parameters]
    weights = torch.arange(1, batch * queries * groups * frames * points * levels + 1,
                           dtype=torch.float64).reshape(batch, queries, groups, frames, points, levels)
    weights = (weights / weights.sum(dim=-1, keepdim=True)).requires_grad_()
    actual = sampling_function()(xyz.double(), features, weights, projection.double(), 2, 2)
    bank = torch.stack([f[:, 0, 0, 0, 0] for f in features], dim=-1)
    bank = bank.reshape(batch, frames, groups, levels).permute(0, 2, 1, 3)
    expected = (weights * bank[:, None, :, :, None, :]).sum(-1).flatten(3, 4)[..., None]
    torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=1e-5)
    actual_grads = torch.autograd.grad(actual.sum(), [weights, *parameters], retain_graph=True)
    expected_grads = torch.autograd.grad(expected.sum(), [weights, *parameters])
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("use_grid_mask", [False, True])
def test_frame_checkpointing_keeps_all_history_gradients(use_grid_mask):
    source = SOURCE.parent / "sparsebev.py"
    methods = [n for n in ast.walk(ast.parse(source.read_text()))
               if isinstance(n, ast.FunctionDef) and n.name in
               ("extract_feat", "extract_img_feat", "_extract_img_backbone")]
    for method in methods:
        method.decorator_list = []
    scope = {"torch": torch}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), scope)
    utils = SOURCE.parent / "utils.py"
    grid_mask = next(n for n in ast.parse(utils.read_text()).body
                     if isinstance(n, ast.ClassDef) and n.name == "GridMask")
    exec(compile(ast.Module(body=[grid_mask], type_ignores=[]), str(utils), "exec"),
         dict_scope := {"torch": torch, "nn": torch.nn, "np": np})
    model = torch.nn.Module()
    model.num_cams, model.stop_prev_grad, model.data_aug = 4, 0, None
    model.img_backbone = torch.nn.Conv2d(2, 3, 1)
    model.img_neck = lambda features: [features]
    model.with_img_neck = True
    model.use_grid_mask = use_grid_mask
    model.grid_mask = dict_scope["GridMask"]()
    for method in methods:
        setattr(model, method.name, MethodType(scope[method.name], model))
    image = torch.randn(2, 12, 2, 7, 7, requires_grad=True)
    rng_before = np.random.get_state()
    np.random.seed(0)  # Exercises the NumPy-random masking branch.
    model.checkpoint_frame_features = False
    expected = model.extract_feat(image, [{}, {}])[0]
    reference_grads = torch.autograd.grad(expected.square().sum(), [image, *model.img_backbone.parameters()])
    expected_next_random = np.random.rand()
    np.random.seed(0)
    model.checkpoint_frame_features = True
    actual = model.extract_feat(image, [{}, {}])[0]
    actual_grads = torch.autograd.grad(actual.square().sum(), [image, *model.img_backbone.parameters()])
    assert np.random.rand() == expected_next_random
    np.random.set_state(rng_before)
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, reference_grads):
        torch.testing.assert_close(actual_grad, expected_grad)
    assert torch.all(actual_grads[0].reshape(2, 3, -1).abs().sum(-1) > 0)
