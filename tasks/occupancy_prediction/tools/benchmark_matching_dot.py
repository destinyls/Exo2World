"""Synthetic real-shape micro gate; not a real-model assignment or speed gate."""

import argparse
import json
import statistics
from pathlib import Path

import torch

from tasks.occupancy_prediction.common.matching_dot import matching_dot


def elapsed(function):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    result = function()
    end.record()
    end.synchronize()
    return result, begin.elapsed_time(end)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.version.hip:
        raise RuntimeError('An isolated HCU is required')
    from scipy.optimize import linear_sum_assignment

    torch.cuda.set_device(0)
    torch.manual_seed(43)
    torch.use_deterministic_algorithms(True)
    rows = []
    for q, k, m in ((9, 4097, 3), (100, 639870, 3), (100, 639870, 4),
                    (100, 639870, 5), (100, 639870, 10), (100, 639870, 17)):
        a = torch.rand((q, k), device='cuda', dtype=torch.float32)
        labels = torch.randint(m, (k,), device='cuda')
        b = (torch.arange(m, device='cuda')[:, None] == labels).float()
        expected = torch.einsum('nc,mc->nm', a, b)
        actual = matching_dot(a, b)
        repeat = matching_dot(a, b)
        close = bool(torch.allclose(actual, expected, rtol=2e-4, atol=1e-5))
        exact_repeat = torch.equal(actual, repeat)
        old_assignment = linear_sum_assignment((expected / k).cpu().numpy())
        new_assignment = linear_sum_assignment((actual / k).cpu().numpy())
        assignment_equal = all((x == y).all() for x, y in zip(old_assignment, new_assignment))
        times = {'installed': [], 'candidate': []}
        for repetition in range(6):
            order = ('installed', 'candidate') if repetition % 2 == 0 else ('candidate', 'installed')
            for name in order:
                fn = ((lambda a=a, b=b: torch.einsum('nc,mc->nm', a, b)) if name == 'installed'
                      else (lambda a=a, b=b: matching_dot(a, b)))
                _, milliseconds = elapsed(fn)
                times[name].append(milliseconds)
        rows.append(dict(shape=[q, k, m], passed=close and exact_repeat and bool(assignment_equal),
                         close=close, exact_repeat=exact_repeat, synthetic_assignment_equal=bool(assignment_equal),
                         max_absolute_error=float((actual - expected).abs().max()),
                         median_ms={name: statistics.median(values) for name, values in times.items()}))
        del a, b, labels, expected, actual, repeat
    result = dict(status='passed' if all(r['passed'] for r in rows) else 'failed',
                  rtol=2e-4, atol=1e-5, rows=rows,
                  scope='Synthetic positive matching dots; real costs/assignments and model gates still required')
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))
    if result['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
