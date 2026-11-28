#!/usr/bin/env python3
"""Exercise the real Gaussian extension on one visible point, without datasets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-feature", action=argparse.BooleanOptionalAction, default=True,
                        help="Use the semantic-feature path used by the OCC renderer")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    if not torch.cuda.is_available():
        raise RuntimeError("Native accelerator required")
    settings = GaussianRasterizationSettings(
        image_height=64, image_width=64, tanfovx=1., tanfovy=1.,
        bg=torch.zeros(3, device="cuda"), scale_modifier=1.,
        viewmatrix=torch.eye(4, device="cuda"), projmatrix=torch.eye(4, device="cuda"),
        sh_degree=0, campos=torch.zeros(3, device="cuda"), prefiltered=False,
        debug=False, include_feature=args.include_feature)
    means = torch.tensor([[0., 0., 2.]], device="cuda", requires_grad=True)
    screen = torch.zeros_like(means, requires_grad=True)
    colors = torch.tensor([[.8, .2, .1]], device="cuda", requires_grad=True)
    opacity = torch.tensor([[.8]], device="cuda", requires_grad=True)
    scales = torch.full((1, 3), .1, device="cuda", requires_grad=True)
    rotations = torch.tensor([[1., 0., 0., 0.]], device="cuda")
    features = torch.ones(1, 20, device="cuda", requires_grad=True) if args.include_feature else None
    rgb, semantic, radii, _, alpha = GaussianRasterizer(settings)(
        means3D=means, means2D=screen, colors_precomp=colors,
        language_feature_precomp=features, opacities=opacity, scales=scales, rotations=rotations)
    if not torch.isfinite(rgb).all() or not (radii > 0).any() or not (rgb > 0).any():
        raise RuntimeError("Native render is blank or non-finite")
    loss = rgb.square().mean()
    if args.include_feature:
        if not torch.isfinite(semantic).all() or not (semantic > 0).any():
            raise RuntimeError("Semantic features are blank or non-finite")
        loss = loss + semantic.square().mean()
    loss.backward()
    if colors.grad is None or not torch.isfinite(colors.grad).all() or not torch.count_nonzero(colors.grad):
        raise RuntimeError("Native render backward failed")
    from PIL import Image

    pixels = rgb.detach().clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(args.output / "render.png")
    report = dict(status="passed", operator="diff_gaussian_rasterization", shape=list(rgb.shape),
                  nonzero_pixels=int((rgb > 0).sum()), alpha_max=float(alpha.max()),
                  color_grad_norm=float(colors.grad.norm()), device=torch.cuda.get_device_name(0),
                  include_feature=args.include_feature,
                  torch=torch.__version__, hip=torch.version.hip,
                  synthetic_operator_smoke=True, dataset_geometry_regression=False)
    (args.output / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
