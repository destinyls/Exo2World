"""Bounded real-shape C64 VJP gate, before any new full-model run."""

import argparse
import json
import statistics
from pathlib import Path

import torch

from tasks.occupancy_prediction.common.kernel_diagnosis import load_reference
from tasks.occupancy_prediction.common.stride_coordinates import coordinate_gradient
from tasks.occupancy_prediction.tools.diagnose_prepared_replay import compare_trees


def timed(function, args):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    value = function(*args)
    end.record()
    end.synchronize()
    return value, start.elapsed_time(end)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError("This candidate requires the isolated HCU runtime")
    reference, identity = load_reference(args.reference)
    rows = []
    for real_shape in (False, True):
        shape = (32, 64, 4, 22, 40) if real_shape else (2, 64, 3, 7, 9)
        grid_shape = (shape[0], 600, 4, 1, 3) if real_shape else (shape[0], 19, 1, 1, 3)
        torch.manual_seed(43)
        image = torch.randn(shape, device="cuda")
        grid = torch.rand(grid_shape, device="cuda") * 3 - 1.5
        grid.flatten()[:9] = grid.new_tensor([-2., -1., 0., 1., 2., .5, -.5, .999, -.999])
        incoming = torch.randn((shape[0], 64, *grid_shape[1:-1]), device="cuda") * 1e-4
        for padding in ("zeros", "border"):
            for align in (False, True):
                call = (incoming, image, grid, padding, align)
                expected = reference.coordinate_gradient(*call)
                actual = coordinate_gradient(*call)
                same = torch.equal(expected, actual)
                repeat = torch.equal(actual, coordinate_gradient(*call))
                times = {"installed": [], "stride_tree": []}
                for iteration in range(6):
                    functions = [("installed", reference.coordinate_gradient),
                                 ("stride_tree", coordinate_gradient)]
                    for name, function in functions[::1 if iteration % 2 == 0 else -1]:
                        _, ms = timed(function, call)
                        times[name].append(ms)
                rows.append(dict(image_shape=list(image.shape), grid_shape=list(grid.shape),
                                 image_stride=list(image.stride()), incoming_stride=list(incoming.stride()),
                                 padding=padding, align=align, exact_installed=same, exact_repeat=repeat,
                                 comparison=compare_trees(expected, actual),
                                 median_ms={k: statistics.median(v) for k, v in times.items()}))
    receipt = dict(status="passed" if all(r["exact_installed"] and r["exact_repeat"] for r in rows) else "failed",
                   rows=rows, reference=identity, device=str(torch.cuda.get_device_properties(0)),
                   torch_version=torch.__version__, rtol=2e-4, atol=1e-5,
                   scope="real-shape operator gate; not full-model acceptance")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps(receipt))
    raise SystemExit(0 if receipt["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
