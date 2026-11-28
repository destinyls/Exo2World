"""Check the isolated value VJP on captured real COTR backward tensors."""

import argparse
import json
import os
from pathlib import Path

import torch

from tasks.occupancy_prediction.common.ordered_attention import value_gradient
from tasks.occupancy_prediction.tools.diagnose_prepared_replay import compare_trees


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["TRITON_CACHE_DIR"] = "/tmp/occupancy-triton/attention-probe"
    paths = sorted(args.captures.glob("backward_rank*_step*_ms_deform_attn_backward_*.pt"))
    if not paths:
        raise ValueError("Missing actual operator captures")
    rows = []
    for path in paths:
        capture = torch.load(path, weights_only=False, map_location="cpu")
        tensors = [x.cuda() if torch.is_tensor(x) else x for x in capture["args"]]
        v, shapes, _, loc, attn, incoming = tensors[:6]
        expected = capture["outputs"][6].cuda()
        values = [value_gradient(v, shapes, loc, attn, incoming) for _ in range(3)]
        comparison = compare_trees(expected, values[0])
        row = dict(capture=str(path), comparison=comparison,
                   exact_repeat=all(torch.equal(values[0], x) for x in values[1:]),
                   original_differences=capture["evidence"]["differences"])
        rows.append(row)
        del tensors, expected, values
    passed = all(r["comparison"]["passed"] and r["exact_repeat"] for r in rows)
    result = dict(status="passed" if passed else "failed", rows=rows,
                  rtol=2e-4, atol=1e-5, scope="captured native value VJP only, not continuous model acceptance")
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(dict(status=result["status"], cases=len(rows))))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
