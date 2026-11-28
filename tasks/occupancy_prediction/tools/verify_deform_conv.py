"""Validate the isolated DCNv1 input VJP on captured real OccFormer inputs."""

import argparse
import json
import os
from pathlib import Path

import torch

from tasks.occupancy_prediction.common.ordered_deform_conv import input_gradient
from tasks.occupancy_prediction.tools.diagnose_prepared_replay import compare_trees


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["TRITON_CACHE_DIR"] = "/tmp/occupancy-triton/deform-conv-probe"
    # All ranks at the first observed difference suffice; keep later captures as evidence.
    paths = sorted(args.captures.glob("backward_rank*_step1_deform_conv_backward_input_*.pt"))
    if len(paths) != 8:
        raise ValueError("Expected eight real first-step DCN captures")
    rows = []
    for path in paths:
        capture = torch.load(path, weights_only=False, map_location="cpu")
        image, offset, incoming, _, _, weight, _ = capture["args"]
        image, offset, incoming, weight = (t.cuda() for t in (image, offset, incoming, weight))
        expected = capture["outputs"][3].cuda()
        actual = [input_gradient(image, offset, incoming, weight, **capture["kwargs"]) for _ in range(3)]
        rows.append(dict(capture=str(path), comparison=compare_trees(expected, actual[0]),
                         exact_repeat=all(torch.equal(actual[0], t) for t in actual[1:]),
                         original_differences=capture["evidence"]["differences"]))
        del capture, image, offset, incoming, weight, expected, actual
    passed = all(r["comparison"]["passed"] and r["exact_repeat"] for r in rows)
    with args.output.open("x") as stream:
        json.dump(dict(status="passed" if passed else "failed", rows=rows, rtol=2e-4, atol=1e-5), stream, indent=2)
    print(json.dumps(dict(passed=passed, cases=len(rows))))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
