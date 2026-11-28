"""Bounded real-image/depth checks and native accelerator pooling correctness."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from dataset import FourCameraData
from model import depth_loss


def check_pooling():
    from bevdepth.ops.voxel_pooling_inference import voxel_pooling_inference
    from bevdepth.ops.voxel_pooling_train import voxel_pooling_train

    torch.manual_seed(7)
    xyz = torch.tensor(
        [[[[[[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [-1, 0, 0]]], [[[1, 1, 0], [2, 0, 0]], [[0, 1, 0], [0, 0, 2]]]]]],
        device="cuda",
        dtype=torch.int32,
    )
    depth = torch.rand(1, 2, 2, 2, device="cuda")
    context = torch.rand(1, 4, 2, 2, device="cuda")
    features = (depth[:, None] * context[:, :, None]).permute(0, 2, 3, 4, 1).contiguous().requires_grad_(True)
    dims = torch.tensor([2, 2, 1], device="cuda", dtype=torch.int32)
    out = voxel_pooling_train(xyz, features, dims)
    ref = torch.zeros_like(out)
    flat, feats = xyz.reshape(-1, 3).cpu().tolist(), features.reshape(-1, 4)
    for i, (x, y, z) in enumerate(flat):
        if 0 <= x < 2 and 0 <= y < 2 and 0 <= z < 1:
            ref[0, :, y, x] += feats[i]
    torch.testing.assert_close(out, ref)
    grad = torch.autograd.grad(out.square().sum(), features, retain_graph=True)[0]
    expected = torch.autograd.grad(ref.square().sum(), features)[0]
    torch.testing.assert_close(grad, expected)
    infer = voxel_pooling_inference(xyz, depth.contiguous(), context.contiguous(), dims)
    torch.testing.assert_close(infer, out)
    return dict(forward=True, backward=True, inference=True, max_error=float((out - ref).abs().max()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--infos", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    rows = []
    for domain in ("gt", "virtual"):
        dataset = FourCameraData(args.infos / f"{domain}_train.jsonl")
        for i in (0, len(dataset.infos) // 2, len(dataset.infos) - 1):
            item = dataset.frame(i)
            prediction = torch.full((4, 112, 28, 50), 1 / 112)
            loss, cells = depth_loss(item["depth"], prediction)
            if not cells or not torch.isfinite(loss):
                raise RuntimeError("No usable depth cells")
            rows.append(
                dict(
                    domain=domain,
                    token=item["token"],
                    valid_depth_cells=cells,
                    camera_pixels=[int(np.count_nonzero(x)) for x in item["depth"][0].numpy()],
                    boxes=len(item["labels"]),
                )
            )
            if i == 0:
                tiles = []
                for c in range(4):
                    image = cv2.imread(dataset.infos[i]["cams"][list(dataset.infos[i]["cams"])[c]]["data_path"])
                    image = cv2.copyMakeBorder(cv2.resize(image, (800, 440)), 0, 8, 0, 0, cv2.BORDER_CONSTANT)
                    dep = item["depth"][0, c].numpy()
                    color = cv2.applyColorMap(np.clip(dep / 58 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                    mask = dep > 0
                    image[mask] = 0.5 * image[mask] + 0.5 * color[mask]
                    tiles.append(image)
                cv2.imwrite(str(args.output / f"{domain}_depth_projection.jpg"), np.concatenate(tiles, axis=1))
    result = dict(status="complete", samples=rows, native_pooling=check_pooling())
    (args.output / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
