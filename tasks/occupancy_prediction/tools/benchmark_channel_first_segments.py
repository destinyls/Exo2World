"""Bounded layout-only VJP gate; not a model/replay or throughput acceptance."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch


def make_case(shape, points, mode, device):
    dims = len(shape) - 2
    volume = shape[0] * math.prod(shape[2:])
    grad = torch.randn((shape[0], shape[1], points) + (1,) * (dims - 1), device=device)
    count = shape[0] * points * 2 ** dims
    keys = torch.randint(0, volume + 1, (count,), device=device, dtype=torch.int32)
    if mode == "sentinel":
        keys.fill_(volume)
    elif mode == "long-segment":
        keys.zero_()
        keys[1::4] = volume
    elif mode != "random":
        raise ValueError(mode)
    weights = torch.randn(count, device=device)
    return grad, keys, weights, shape


def timed(function, call):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    result = function(*call)
    end.record()
    end.synchronize()
    return result, start.elapsed_time(end)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError("Use the isolated HCU runtime")
    from tasks.occupancy_prediction.common.channel_first_segments import segment_input_gradient as candidate
    from tasks.occupancy_prediction.common.fused_resampling import segment_input_gradient as installed
    from tasks.occupancy_prediction.tools.diagnose_prepared_replay import compare_trees

    cases = [(shape, points, mode) for shape in ((2, 3, 5, 7), (2, 17, 3, 5, 7), (2, 64, 3, 5, 7))
             for points, mode in ((0, "random"), (19, "random"), (19, "sentinel"), (19, "long-segment"))]
    cases += [((32, 64, 4, 22, 40), 2400, "random"), ((32, 64, 4, 176, 320), 2400, "random")]
    rows = []
    torch.manual_seed(43)
    for shape, points, mode in cases:
        call = make_case(shape, points, mode, "cuda")
        expected, actual = installed(*call), candidate(*call)
        same = torch.equal(expected, actual)
        repeat = torch.equal(actual, candidate(*call))
        comparison = compare_trees(expected, actual) if not same else dict(passed=True, exact=True)
        contiguous = actual.is_contiguous()
        del expected, actual
        times = {"installed": [], "channel_first": []}
        for iteration in range(4):
            functions = [("installed", installed), ("channel_first", candidate)]
            for name, function in functions[::1 if iteration % 2 == 0 else -1]:
                result, ms = timed(function, call)
                times[name].append(ms)
                del result
        row = dict(shape=list(shape), points=points, mode=mode, exact_installed=same,
                   exact_repeat=repeat, contiguous=contiguous, comparison=comparison,
                   median_ms={name: statistics.median(values) for name, values in times.items()})
        rows.append(row)
        print(json.dumps(row), flush=True)
        del call
    receipt = dict(status="passed" if all(r["exact_installed"] and r["exact_repeat"] and r["contiguous"]
                                          for r in rows) else "failed", rows=rows,
                   scope="Synthetic operator inputs with observed shapes; not full-model acceptance",
                   device=str(torch.cuda.get_device_properties(0)), torch_version=torch.__version__,
                   rtol=2e-4, atol=1e-5)
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2)
    raise SystemExit(0 if receipt["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
