"""Regression for the upstream non-square-image normalization mismatch."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tasks.occupancy_prediction.stcocc.adapter import PATCHES


def test_center_pixel_uses_width_for_x_height_for_y():
    torch = pytest.importorskip("torch")
    root = Path(os.environ.get("OCC_UPSTREAM", "temp/occupancy-upstream")) / "stcocc"
    relative = next(p for p in PATCHES if p.endswith("bevformer_encoder.py"))
    path = root / relative
    if not path.is_file():
        pytest.skip("Fetch pinned STCOcc for native projection regression")
    source = path.read_text()
    for before, after, count in PATCHES[relative]:
        assert source.count(before) == count
        source = source.replace(before, after)
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "BEVFormerEncoder")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "point_sampling")
    method.decorator_list = []
    scope = dict(torch=torch, digit_version=lambda v: (2, 0), TORCH_VERSION="2.0")
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    projection = torch.eye(4).repeat(4, 1, 1)
    projection[:, 0, 2] = 640
    projection[:, 1, 2] = 352
    ref = torch.tensor([[[[.5, .5, 5. / 6.4]]]])
    metadata = [dict(lidar2img=projection, ego2lidar=torch.eye(4))]
    camera = [torch.eye(4).repeat(1, 4, 1, 1), None, None, None, torch.eye(4)[None]]
    xy, depth, mask = scope["point_sampling"](SimpleNamespace(final_dim=(704, 1280)),
                                               ref, [-40, -40, -4, 40, 40, 2.4], metadata, camera)
    torch.testing.assert_close(xy, torch.full_like(xy, .5))
    torch.testing.assert_close(depth, torch.ones_like(depth))
    assert mask.all()


def test_disabled_camera_embedding_is_finite_and_rng_neutral():
    import torch

    from tasks.occupancy_prediction.stcocc.adapter import initialize_inactive_camera_embeddings

    disabled, enabled = torch.nn.Module(), torch.nn.Module()
    disabled.use_cams_embeds = False
    enabled.use_cams_embeds = True
    disabled.cams_embeds = torch.nn.Parameter(torch.full((4, 8), float("nan")))
    enabled.cams_embeds = torch.nn.Parameter(torch.ones(4, 8))
    model = torch.nn.ModuleList([disabled, enabled])
    rng = torch.get_rng_state().clone()
    initialize_inactive_camera_embeddings(model)
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(disabled.cams_embeds, torch.zeros(4, 8))
    assert torch.equal(enabled.cams_embeds, torch.ones(4, 8))
    result = torch.ones(4, 8) + disabled.cams_embeds * 0
    result.sum().backward()
    assert torch.isfinite(result).all()
    assert torch.equal(disabled.cams_embeds.grad, torch.zeros(4, 8))
