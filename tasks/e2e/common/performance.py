"""Summarize a paired bounded benchmark without importing model frameworks."""
import argparse
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def numerical_gate(root):
    """Fail closed if the baseline cannot reproduce its own parameter updates."""
    ranks = [read(root/f'rank_{rank}.json') for rank in range(8)]
    for rank, receipt in enumerate(ranks):
        if receipt['status'] != 'complete' or receipt['rank'] != rank:
            raise ValueError('Incomplete numerical comparison')
    for key in ('initial_model_sha256', 'initial_buffers_sha256', 'runtime_sha256',
                'bucket_view', 'deterministic_conv'):
        if len({receipt[key] for receipt in ranks}) != 1:
            raise ValueError(f'Numerical contract differs: {key}')
    for key in ('strict_determinism', 'ordered_coalesce', 'ordered_grid', 'ordered_deform',
                'exact_spconv', 'ordered_sparse', 'ordered_conv_bias', 'ordered_cross_entropy', 'ordered_dcn',
                'ordered_gru', 'ordered_gaussian_aggregation', 'aggregation_reference_baseline',
                'sparse_reference_baseline', 'sparse_host_plan_baseline'):
        if len({receipt.get(key, False) for receipt in ranks}) != 1:
            raise ValueError(f'Numerical contract differs: {key}')
    failures = []
    for receipt in ranks:
        baseline = receipt['trials']['baseline']
        if len(baseline) < 2:
            failures.append(dict(rank=receipt['rank'], reason='requires_multiple_updates'))
        for trial in ('baseline_replay', 'prefetch'):
            rows = receipt['trials'][trial]
            if len(rows) != len(baseline):
                raise ValueError('Numerical update counts differ')
            for row, reference in zip(rows, baseline):
                for key in ('step', 'input_sha256', 'rng_sha256'):
                    if row[key] != reference[key]:
                        failures.append(dict(rank=receipt['rank'], trial=trial, step=row['step'], reason=key))
                for key in ('loss', 'gradient_norm'):
                    if not math.isfinite(row[key]) or not math.isfinite(reference[key]):
                        failures.append(dict(rank=receipt['rank'], trial=trial, step=row['step'], reason=key))
                for key in ('losses_comparison', 'gradients', 'parameters'):
                    if not row[key]['passed']:
                        failures.append(dict(rank=receipt['rank'], trial=trial, step=row['step'], reason=key))
    return dict(passed=not failures, enable_optimization=not failures, failures=failures,
                tolerance=dict(rtol=1e-4, atol=1e-5), formal_training=False,
                scope='Fixed-state short eight-rank check, not long-run convergence')


def compare(root, candidate='prefetch_bucket_view'):
    if candidate not in ('prefetch_bucket_view', 'baseline_replay', 'prefetch'):
        raise ValueError('Unknown bounded comparison')
    base, fast = root/'baseline', root/candidate
    summaries = [read(path/'summary.json') for path in (base, fast)]
    if any(s['status'] != 'complete' or s['world_size'] != 8 for s in summaries):
        raise ValueError('Incomplete comparison')
    if summaries[0]['measured_updates'] != summaries[1]['measured_updates']:
        raise ValueError('Measurement lengths differ')
    max_loss_relative, max_gradient_relative = 0., 0.
    equivalent = True
    for rank in range(8):
        a, b = (read(p/f'rank_{rank}.json') for p in (base, fast))
        if a.get('numerical_parent_sha256') != b.get('numerical_parent_sha256'):
            raise ValueError('Numerical qualification differs')
        for key in ('input_sha256', 'runtime_sha256', 'infos_sha256', 'measured_updates',
                    'warmup', 'global_batch', 'gt_virtual_ratio', 'world_size', 'rank', 'precision'):
            if a[key] != b[key]:
                raise ValueError(f'Comparison contract differs: {key}')
        if len(a['records']) != len(b['records']):
            raise ValueError('Training record counts differ')
        for x, y in zip(a['records'], b['records']):
            for key in ('step', 'token', 'lr'):
                if x[key] != y[key]:
                    raise ValueError(f'Input sequence differs: {key}')
            if x['losses'].keys() != y['losses'].keys():
                raise ValueError('Native loss terms differ')
            for key in x['losses']:
                v, w = x['losses'][key], y['losses'][key]
                equivalent &= math.isclose(v, w, rel_tol=1e-4, abs_tol=1e-5)
                max_loss_relative = max(max_loss_relative, abs(v-w)/max(abs(v), 1e-7))
            v, w = x['gradient_norm'], y['gradient_norm']
            equivalent &= math.isclose(v, w, rel_tol=1e-4, abs_tol=1e-5)
            max_gradient_relative = max(max_gradient_relative, abs(v-w)/max(abs(v), 1e-7))
    original, optimized = (s['seconds_per_update'] for s in summaries)
    speedup = original/optimized
    return dict(model=root.name, candidate=candidate, baseline_seconds=original, optimized_seconds=optimized,
                speedup=speedup, time_reduction_pct=(1-optimized/original)*100,
                baseline_samples_per_second=summaries[0]['samples_per_second'],
                optimized_samples_per_second=summaries[1]['samples_per_second'],
                baseline_peak_gib=summaries[0]['peak_allocated_gib'],
                optimized_peak_gib=summaries[1]['peak_allocated_gib'],
                input_and_sequence_match=True, numerical_comparison_passed=equivalent,
                max_loss_relative_difference=max_loss_relative,
                max_gradient_relative_difference=max_gradient_relative,
                numerical_tolerance=dict(rtol=1e-4, atol=1e-5),
                recommend_for_longer_trial=candidate in ('prefetch_bucket_view', 'prefetch') and equivalent and speedup >= 1.05,
                scope='Short warm-cache 8-rank Mixed benchmark; not long-run equivalence or accuracy')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--candidate', choices=['prefetch_bucket_view', 'baseline_replay', 'prefetch'], default='prefetch_bucket_view')
    parser.add_argument('--numerics', action='store_true', help='Check fixed-state eight-rank receipts')
    args = parser.parse_args()
    result = numerical_gate(args.root) if args.numerics else compare(args.root, args.candidate)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.numerics and not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
