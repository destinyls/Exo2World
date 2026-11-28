"""Small numerical HCU operator checks; references are never model fallbacks."""

import argparse
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path


def compare(actual, reference, parameters, tolerance=5e-4):
    import torch
    cotangent = torch.randn_like(actual)
    grads = torch.autograd.grad((actual * cotangent).sum(), parameters, retain_graph=True)
    refs = torch.autograd.grad((reference * cotangent).sum(), parameters)
    errors = {}
    for name, left, right in [("output", actual, reference)] + [
            (f"gradient_{i}", a, b) for i, (a, b) in enumerate(zip(grads, refs))]:
        assert torch.isfinite(left).all() and torch.isfinite(right).all(), name
        torch.testing.assert_close(left, right, atol=tolerance, rtol=tolerance)
        errors[name] = float((left - right).abs().max())
    return errors


def local_aggregation(root):
    import torch
    sys.path.insert(0, str(root / "model/head/localagg"))
    from local_aggregate import LocalAggregator
    torch.manual_seed(43)
    # The native backward indexes one query per voxel, matching the dense OCC grid.
    grid = torch.cartesian_prod(*[torch.arange(8, device="cuda")] * 3)
    pts = (grid[torch.randperm(len(grid), device="cuda")[:31]].float() + .5)[None]
    means = (torch.rand(1, 5, 3, device="cuda") * 4 + 2).requires_grad_()
    opacity = torch.rand(1, 5, device="cuda", requires_grad=True)
    semantics = torch.randn(1, 5, 17, device="cuda", requires_grad=True)
    cov = (torch.eye(3, device="cuda")[None, None].repeat(1, 5, 1, 1) * .5).requires_grad_()
    scales = torch.full((1, 5, 3), 4., device="cuda")
    op = LocalAggregator(3, 8, 8, 8, [0, 0, 0], 1.).cuda()
    actual = op(pts, means, opacity, semantics, scales, cov)
    d = means[0, None] - pts[0, :, None]
    c = cov[0]
    power = -.5 * (d.square() * c.diagonal(dim1=-2, dim2=-1)).sum(-1)
    power -= c[:, 0, 1] * d[..., 0] * d[..., 1]
    power -= c[:, 1, 2] * d[..., 1] * d[..., 2]
    power -= c[:, 0, 2] * d[..., 0] * d[..., 2]
    reference = (power.exp() * opacity[0]) @ semantics[0]
    return compare(actual, reference, [means, opacity, semantics, cov])


def deformable_aggregation(root):
    import torch
    import torch.nn.functional as functional
    path = root / "model/encoder/gaussian_encoder/ops"
    spec = importlib.util.spec_from_file_location("gaussian_probe_ops", path / "__init__.py",
                                                 submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    op = module.DeformableAggregationFunction
    torch.manual_seed(43)
    shapes = [(4, 6), (2, 3)]
    maps = [torch.randn(1, 4, 8, h, w, device="cuda", requires_grad=True) for h, w in shapes]
    # Include outside-image samples; the native kernel explicitly masks them.
    xy = (torch.rand(1, 7, 4, 2, device="cuda") * 1.4 - .2).requires_grad_()
    weights = torch.randn(1, 7, 4, 2, 2, device="cuda", requires_grad=True)
    actual = op.apply(*op.feature_maps_format(maps), xy, weights)
    reference = 0
    for level, feature in enumerate(maps):
        for camera in range(4):
            loc = xy[:, :, camera]
            sample = functional.grid_sample(feature[:, camera], (loc * 2 - 1).unsqueeze(2),
                                            align_corners=False).squeeze(-1).transpose(1, 2)
            mask = ((loc > 0) & (loc < 1)).all(-1, keepdim=True)
            weight = weights[:, :, camera, level].repeat_interleave(4, dim=-1)
            reference = reference + sample * mask * weight
    return compare(actual, reference, [*maps, xy, weights])


def sparse_convolution(duplicates=False):
    import spconv.pytorch as spconv
    import torch
    import torch.nn.functional as functional

    from .sparse import anchor_features
    torch.manual_seed(43)
    indices = torch.cartesian_prod(torch.arange(4), torch.arange(4), torch.arange(4))[::3].cuda()
    if duplicates:
        indices = torch.cat([indices, indices[::2]], dim=0)
    batch = torch.zeros((len(indices), 1), dtype=torch.int32, device="cuda")
    coords = torch.cat([batch, indices.int()], dim=1)
    features = torch.randn(len(indices), 8, device="cuda", requires_grad=True)
    op = spconv.SubMConv3d(8, 8, 5, padding=2, bias=False).cuda()
    output = op(spconv.SparseConvTensor(features, coords, [4, 4, 4], 1))
    actual = anchor_features(output.features, output.indices, coords, [4, 4, 4])
    z, y, x = indices.unbind(1)
    dense = torch.zeros(64, 8, device="cuda").index_add(0, z * 16 + y * 4 + x, features)
    dense = dense.T.reshape(1, 8, 4, 4, 4)
    result = functional.conv3d(dense, op.weight.permute(0, 4, 1, 2, 3).contiguous(), padding=2)
    reference = result[0, :, z, y, x].T
    return compare(actual, reference, [features, op.weight], tolerance=1e-4)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--built-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--without-spconv", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import torch
    assert torch.version.hip and torch.cuda.is_available(), "Real HIP device required"
    receipt = dict(torch=torch.__version__, hip=torch.version.hip, scope="operator numerical checks")
    receipt["sparse_coalescing"] = {
        name: os.environ.get(name) for name in ("SPCONV_COALESCE_DUPLICATE_INDICES", "SPCONV_COALESCE_DUP_MIN_N")
    }
    try:
        receipt["local_aggregation"] = local_aggregation(args.built_source)
        receipt["deformable_aggregation"] = deformable_aggregation(args.built_source)
        if not args.without_spconv:
            receipt["sparse_convolution"] = sparse_convolution()
            receipt["sparse_convolution_duplicate_anchors"] = sparse_convolution(duplicates=True)
        receipt["status"] = "passed"
    except Exception:
        receipt.update(status="failed", traceback=traceback.format_exc())
    args.output.write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))
    raise SystemExit(0 if receipt["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
