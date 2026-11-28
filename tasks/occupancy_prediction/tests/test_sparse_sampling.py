"""Exercise the patched official sampler against an explicit BTG reference."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tasks.occupancy_prediction.sparseocc.adapter import PATCHES


def function_from_source(path, name, namespace, edits=()):
    source = path.read_text()
    for before, after, count in edits:
        assert source.count(before) == count
        source = source.replace(before, after)
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def test_four_camera_output_and_scale_weight_gradients():
    torch = pytest.importorskip("torch")
    upstream = Path(os.environ.get("OCC_UPSTREAM", "temp/occupancy-upstream")) / "sparseocc"
    if not upstream.is_dir():
        pytest.skip("Fetch pinned SparseOcc for native sampler regression")
    scope = dict(torch=torch, F=torch.nn.functional, DUMP=SimpleNamespace(enabled=False))
    scope["msmv_sampling"] = function_from_source(upstream / "models/csrc/wrapper.py", "msmv_sampling_pytorch", scope)
    sampler = function_from_source(upstream / "models/sparsebev_sampling.py", "sampling_4d", scope,
                                   PATCHES["models/sparsebev_sampling.py"])
    b, q, t, g, p, levels = 2, 3, 2, 4, 2, 2
    points = torch.ones(b, q, t, g, p, 3)
    projection = torch.eye(4).repeat(b, t * 4, 1, 1)
    projection[:, :, 0, 3] = 100
    projection[:, 2::4, 0, 3] = 0
    features = [torch.arange(b*t*g, dtype=torch.float32)[:, None, None, None, None].expand(-1, 4, 2, 2, 1).clone() + 10*(level+1)
                for level in range(levels)]
    weights = torch.arange(b*q*g*t*p*levels, dtype=torch.float32).reshape(b, q, g, t, p, levels).requires_grad_()
    got = sampler(points, features, weights, projection, 4, 4)
    expected = torch.zeros(b, q, g, t, p, 1)
    for bi in range(b):
        for ti in range(t):
            for gi in range(g):
                row = (bi*t+ti)*g+gi
                expected[bi, :, gi, ti, :, 0] = sum(weights[bi, :, gi, ti, :, level]*(row+10*(level+1)) for level in range(levels))
    expected = expected.flatten(3, 4)
    torch.testing.assert_close(got, expected)
    grad = torch.autograd.grad(got.square().sum(), weights, retain_graph=True)[0]
    ref_grad = torch.autograd.grad(expected.square().sum(), weights)[0]
    torch.testing.assert_close(grad, ref_grad)
