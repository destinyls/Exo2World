"""One trusted real capture, including transpose/packing/guards in elapsed time."""

import argparse
import json
import statistics
from pathlib import Path

import torch

from tasks.occupancy_prediction.common.matching_dot import matching_dot_ordered
from tasks.occupancy_prediction.tools.benchmark_matching_dot import elapsed


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--blocked', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.version.hip:
        raise RuntimeError('Isolated HCU required')
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)
    capture = torch.load(args.capture, map_location='cpu', weights_only=True)
    a, b = capture['left'].cuda(), capture['right'].cuda()
    expected = capture['expected'].cuda()
    native = torch.einsum('nc,mc->nm', a, b)
    if not torch.equal(native, expected):
        raise RuntimeError('Captured installed FP32 reference did not repeat exactly')
    actual = matching_dot_ordered(a, b, blocked=args.blocked)
    repeat = matching_dot_ordered(a, b, blocked=args.blocked)
    passed = bool(torch.allclose(actual, expected, rtol=2e-4, atol=1e-5)) and torch.equal(actual, repeat)
    result = dict(passed=passed, blocked=args.blocked, bitwise_reference_equal=torch.equal(actual, expected),
                  bitwise_repeat=torch.equal(actual, repeat), rtol=2e-4, atol=1e-5,
                  max_absolute_error=float((actual-expected).abs().max()),
                  scope='One real dot only; not matching, model state/replay or end-to-end acceptance')
    if passed:
        times = {'installed': [], 'candidate': []}
        for iteration in range(4):
            order = ('installed', 'candidate') if iteration % 2 == 0 else ('candidate', 'installed')
            for name in order:
                fn = (lambda: torch.einsum('nc,mc->nm', a, b)) if name == 'installed' else (
                    lambda: matching_dot_ordered(a, b, blocked=args.blocked))
                _, ms = elapsed(fn)
                times[name].append(ms)
        result['median_ms'] = {k: statistics.median(v) for k, v in times.items()}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
