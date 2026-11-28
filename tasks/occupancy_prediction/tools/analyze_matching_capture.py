"""CPU-only diagnosis of a trusted captured dot; FP64 is not an acceptance reference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def analyze(capture):
    left, right = capture['left'], capture['right']
    expected, actual = capture['expected'], capture['actual']
    limits = 1e-5 + 2e-4 * expected.abs()
    ratios = (actual - expected).abs() / limits
    indices = torch.topk(ratios.flatten(), min(8, ratios.numel())).indices.tolist()
    rows = []
    for index in indices:
        q, m = divmod(index, expected.shape[1])
        a, b = left[q], right[m]
        oracle = float(torch.dot(a.double(), b.double()))
        ordered = float(np.cumsum((a * b).numpy(), dtype=np.float32)[-1])
        old, new = float(expected[q, m]), float(actual[q, m])
        rows.append(dict(query=q, mask=m, expected_fp32=old, candidate_fp32=new,
                         diagnostic_fp64=oracle,
                         diagnostic_ordered_fp32=ordered,
                         expected_error_to_ordered_fp32=old-ordered,
                         expected_error_to_fp64=old-oracle, candidate_error_to_fp64=new-oracle,
                         tolerance_ratio=float(ratios[q, m]),
                         left_min=float(a.min()), left_max=float(a.max()),
                         left_mean=float(a.mean()), left_std=float(a.std()),
                         right_sum=float(b.sum()), right_min=float(b.min()), right_max=float(b.max())))
    return dict(scope='Diagnostic only; FP64 does not replace the unchanged FP32 acceptance reference',
                left_shape=list(left.shape), right_shape=list(right.shape),
                captured_metadata=capture['metadata'],
                matmul_precision=capture.get('matmul_precision'), allow_tf32=capture.get('allow_tf32'),
                outside_tolerance=int((ratios > 1).sum()), total=int(ratios.numel()),
                worst_pairs=rows)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    capture = torch.load(args.capture, map_location='cpu', weights_only=True)
    result = analyze(capture)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
