"""Small native/CPU-oracle parity and exact repeated-backward checks on one device."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from tasks.occupancy_prediction.common.deterministic_resampling import grid_sample, interpolate, resampling_diagnosis
from tasks.occupancy_prediction.tools.diagnose_prepared_replay import compare_trees


def run_case(name, native, replacement, args, fused=False, strided_gradient=False):
    weight = torch.randn_like(native(*args))
    if strided_gradient:
        weight = weight.movedim(1, -1).contiguous().movedim(-1, 1)

    def run(function, inputs, gradient):
        inputs = [x.detach().clone().requires_grad_(x.requires_grad) for x in inputs]
        result = function(*inputs)
        grads = torch.autograd.grad(result, inputs, gradient)
        return result.detach(), tuple(g.detach() for g in grads)

    expected = run(native, args, weight)
    oracle = run(native, [x.detach().cpu().requires_grad_(x.requires_grad) for x in args], weight.cpu())
    start = time.time()
    with resampling_diagnosis(True, fused=fused):
        trials = [run(replacement, args, weight) for _ in range(3)]
        strict_algorithms = torch.are_deterministic_algorithms_enabled()
    torch.cuda.synchronize()
    comparisons = dict(native_gradients=compare_trees(expected[1], trials[0][1]),
                       cpu_oracle_gradients=compare_trees(oracle[1], tuple(g.cpu() for g in trials[0][1])))
    exact = all(torch.equal(trials[0][0], result) and all(torch.equal(a, b) for a, b in zip(trials[0][1], grads))
                for result, grads in trials[1:])
    return dict(name=name, exact_native_forward=torch.equal(expected[0], trials[0][0]),
                strict_deterministic_algorithms=strict_algorithms,
                exact_repeated_forward_and_backward=exact, comparisons=comparisons,
                replacement_seconds_per_trial=(time.time() - start) / 3,
                passed=exact and torch.equal(expected[0], trials[0][0])
                and all(c["passed"] for c in comparisons.values()))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fused", action="store_true")
    args = parser.parse_args()
    if args.fused:
        os.environ["TRITON_CACHE_DIR"] = "/tmp/occupancy-triton/operator-probe"
    torch.cuda.set_device(0)
    torch.manual_seed(56)
    torch.set_num_threads(1)
    rows = []
    for dims in (2, 3):
        for align in (False, True):
            for padding in ("zeros", "border"):
                image = torch.randn((2, 4) + (5,) * dims, device="cuda", requires_grad=True)
                grid = (torch.rand((2,) + (7,) * dims + (dims,), device="cuda") * 3 - 1.5).requires_grad_()
                opts = dict(align_corners=align, padding_mode=padding)
                rows.append(run_case(f"grid{dims}_{align}_{padding}",
                            lambda x, g: F.grid_sample(x, g, **opts),
                            lambda x, g: grid_sample(x, g, **opts), [image, grid], fused=args.fused))
    for dims, layout in ((2, torch.channels_last), (3, torch.channels_last_3d)):
        image = torch.randn((2, 4) + (5,) * dims, device="cuda").to(memory_format=layout).requires_grad_()
        grid = (torch.rand((2,) + (7,) * dims + (dims,), device="cuda") * 3 - 1.5).requires_grad_()
        rows.append(run_case(f"grid{dims}_strided", lambda x, g: F.grid_sample(x, g, align_corners=False),
                             lambda x, g: grid_sample(x, g, align_corners=False), [image, grid],
                             fused=args.fused, strided_gradient=True))
    for mode, shape in (("bilinear", (2, 4, 5, 7)), ("trilinear", (2, 4, 3, 5, 7))):
        for align in (False, True):
            for scale in (.7, 1.7, 2.):
                image = torch.randn(shape, device="cuda", requires_grad=True)
                opts = dict(mode=mode, align_corners=align, scale_factor=scale)
                rows.append(run_case(f"{mode}_{align}_{scale}", lambda x: F.interpolate(x, **opts),
                                     lambda x: interpolate(x, **opts), [image], fused=args.fused))
    result = dict(status="passed" if all(r["passed"] for r in rows) else "failed", rows=rows,
                  torch=torch.__version__, hip=torch.version.hip, tolerance=dict(rtol=2e-4, atol=1e-5),
                  scope="operator parity and replay, not model acceptance")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(dict(status=result["status"], failed=[r["name"] for r in rows if not r["passed"]])))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
