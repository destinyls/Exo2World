"""Derive fixed-GT-support class curves without changing training metrics or selection."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from tasks.occupancy_prediction.common.grid import CLASSES


def matrix_metrics(matrix, gt_support):
    """Rows are GT; absent GT classes never enter the fixed occupied-class mean."""
    matrix = np.asarray(matrix)
    support = np.asarray(gt_support)
    if (matrix.shape != (len(CLASSES), len(CLASSES))
            or not np.issubdtype(matrix.dtype, np.integer) or np.any(matrix < 0)):
        raise ValueError('Expected a nonnegative integer confusion matrix in CLASSES order')
    if not np.array_equal(matrix.sum(1), support):
        raise ValueError('GT support differs from the frozen reference')
    fixed = support > 0
    fixed[0] = False
    if not fixed.any():
        raise ValueError('No supported occupied classes')
    diagonal = matrix.diagonal()
    union = support + matrix.sum(0) - diagonal
    iou = np.divide(diagonal, union, out=np.full(len(CLASSES), np.nan), where=union > 0)
    dynamic = union > 0
    dynamic[0] = False
    trailer = CLASSES.index('trailer')
    fp = int(matrix[:, trailer].sum() - diagonal[trailer])
    valid = int(matrix.sum())
    occupied_union = int(valid - matrix[0, 0])
    return dict(
        fixed_miou=float(iou[fixed].mean()), dynamic_miou=float(iou[dynamic].mean()),
        fixed_classes=int(fixed.sum()), dynamic_classes=int(dynamic.sum()),
        occupied_iou=float(matrix[1:, 1:].sum() / occupied_union),
        valid_voxels=valid, trailer_gt=int(support[trailer]), trailer_tp=int(diagonal[trailer]),
        trailer_fp=fp, trailer_fp_per_million_valid=fp / valid * 1e6,
        trailer_fp_percent_valid=fp / valid * 100,
        trailer_fp_from_free=int(matrix[0, trailer]),
        trailer_fp_from_occupied=fp - int(matrix[0, trailer]),
        trailer_sources={name: int(matrix[i, trailer]) for i, name in enumerate(CLASSES)
                         if i != trailer},
    )


def analyze(snapshot):
    runs = snapshot['runs']
    reference = next(record for run in runs.values() for record in run['records'])
    support = np.asarray(reference['metric']['confusion_matrix']).sum(1)
    rows, trailer_rows, summaries = [], [], {}
    for key, run in runs.items():
        model, arm = key.split('/')
        points = []
        seen = set()
        for record in sorted(run['records'], key=lambda r: r['metric']['step']):
            m = record['metric']
            if (not record['coverage_verified'] or m['status'] != 'complete'
                    or m['samples'] != snapshot['expected_samples']
                    or m['world_size'] != snapshot['expected_world_size']
                    or m['duplicates'] != 0 or m['missing'] != 0
                    or record['frame_ids_sha256'] != reference['frame_ids_sha256']
                    or record['indices_sha256'] != reference['indices_sha256']):
                raise ValueError(f'Incomparable validation coverage: {record["source"]}')
            if tuple(m['per_class_iou']) != CLASSES:
                raise ValueError('Class order differs from the local metric contract')
            if m['step'] in seen:
                raise ValueError(f'Duplicate step in {key}')
            seen.add(m['step'])
            values = matrix_metrics(m['confusion_matrix'], support)
            if (values['valid_voxels'] != m['valid_voxels']
                    or not np.isclose(values['dynamic_miou'], m['semantic_miou'], rtol=0, atol=1e-12)
                    or not np.isclose(values['occupied_iou'], m['occupied_iou'], rtol=0, atol=1e-12)):
                raise ValueError(f'Cannot reproduce original metric: {record["source"]}')
            sources = values.pop('trailer_sources')
            row = dict(model=model, arm=arm, step=m['step'], original_miou=m['semantic_miou'],
                       **values, source=record['source'], source_sha256=record['source_sha256'])
            points.append(row)
            for name, count in sources.items():
                trailer_rows.append(dict(model=model, arm=arm, step=m['step'],
                                         source_gt_class=name, fp_voxels=count,
                                         fraction_of_trailer_fp=count / values['trailer_fp']
                                         if values['trailer_fp'] else None))
        if not points:
            raise ValueError(f'No completed validation for {key}')
        rows.extend(points)
        latest = points[-1]
        best = max(points, key=lambda r: (r['fixed_miou'], -r['step']))
        window = [r for r in points if r['step'] >= latest['step'] - 20000]
        slope = (float(np.polyfit([r['step'] / 10000 for r in window],
                                 [r['fixed_miou'] * 100 for r in window], 1)[0])
                 if len(window) >= 2 else None)
        selection = run['selection']
        original_selected = next((r for r in points
                                  if selection and r['step'] == selection['selected_step']), None)
        summaries[key] = dict(
            completed_evaluations=len(points), first_step=points[0]['step'], latest=latest,
            missing_2k_steps=sorted(set(range(2000, latest['step'] + 1, 2000)) - seen),
            diagnostic_best=best, original_selection=selection,
            original_selected_fixed_miou=original_selected['fixed_miou'] if original_selected else None,
            recent_window_start=window[0]['step'], recent_window_end=latest['step'],
            recent_window_count=len(window),
            recent_change_pp=(latest['fixed_miou'] - window[0]['fixed_miou']) * 100,
            recent_slope_pp_per_10k=slope,
            recent_min_percent=min(r['fixed_miou'] for r in window) * 100,
            recent_max_percent=max(r['fixed_miou'] for r in window) * 100,
            checkpoints_with_trailer_fp=sum(r['trailer_fp'] > 0 for r in points),
            max_trailer_fp=max(r['trailer_fp'] for r in points),
        )
    paired = []
    for model in sorted({r['model'] for r in rows}):
        gt = {r['step']: r for r in rows if r['model'] == model and r['arm'] == 'gt_only'}
        mixed = {r['step']: r for r in rows if r['model'] == model and r['arm'] == 'gt_virtual'}
        for step in sorted(gt.keys() & mixed.keys()):
            a, b = gt[step], mixed[step]
            paired.append(dict(model=model, step=step, gt_fixed_percent=a['fixed_miou'] * 100,
                               mixed_fixed_percent=b['fixed_miou'] * 100,
                               gain_pp=(b['fixed_miou'] - a['fixed_miou']) * 100,
                               relative_gain_percent=(b['fixed_miou'] / a['fixed_miou'] - 1) * 100
                               if a['fixed_miou'] else None,
                               gt_trailer_fp=a['trailer_fp'], mixed_trailer_fp=b['trailer_fp']))
    paired_trends = {}
    for model in sorted({r['model'] for r in paired}):
        recent = [r for r in paired if r['model'] == model][-5:]
        paired_trends[model] = dict(
            steps=[r['step'] for r in recent], mean_gain_pp=float(np.mean([r['gain_pp'] for r in recent])),
            min_gain_pp=min(r['gain_pp'] for r in recent), max_gain_pp=max(r['gain_pp'] for r in recent),
            positive_points=sum(r['gain_pp'] > 0 for r in recent), count=len(recent),
        )
    summary = dict(
        captured_at_unix=snapshot['captured_at_unix'],
        policy='Fixed occupied classes with positive GT support on the shared validation set',
        classes=list(CLASSES), gt_voxels_by_class=dict(zip(CLASSES, map(int, support))),
        included_classes=[name for i, name in enumerate(CLASSES) if i and support[i] > 0],
        excluded_occupied_classes=[name for i, name in enumerate(CLASSES) if i and support[i] == 0],
        frame_ids_sha256=reference['frame_ids_sha256'], runs=summaries,
        latest_paired={model: [r for r in paired if r['model'] == model][-1]
                       for model in sorted({r['model'] for r in paired})},
        recent_paired_trends=paired_trends,
        limitations=[
            'Diagnostic validation analysis only; original selection and test metrics are unchanged.',
            'Aggregated confusion matrices cannot identify affected frames, locations or objects.',
            'Temporal slopes are descriptive, not confidence intervals or convergence guarantees.',
            'Single seed; derived-label-valid voxels, not the official Occ3D visibility protocol.',
        ],
    )
    return rows, trailer_rows, paired, summary


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    models = ('tpvformer', 'surroundocc', 'stcocc')
    labels = ('TPVFormer', 'SurroundOcc', 'STCOcc')
    arms = (('gt_only', 'GT-only', '#1969aa'), ('gt_virtual', 'GT+Virtual', '#c94b35'))
    for name in ('miou_curves', 'trailer_false_predictions'):
        fig, axes = plt.subplots(2, 3, figsize=(16, 8.4), constrained_layout=True)
        for col, (model, label) in enumerate(zip(models, labels)):
            for arm, arm_label, color in arms:
                points = [r for r in rows if r['model'] == model and r['arm'] == arm]
                steps = [r['step'] / 1000 for r in points]
                if name == 'miou_curves':
                    axes[0, col].plot(steps, [r['fixed_miou'] * 100 for r in points],
                                      color=color, lw=1.8, marker='.', label=arm_label + ' fixed')
                    axes[0, col].plot(steps, [r['original_miou'] * 100 for r in points],
                                      color=color, lw=1, ls='--', alpha=.55, label=arm_label + ' original')
                    axes[1, col].plot(steps, [r['occupied_iou'] * 100 for r in points],
                                      color=color, lw=1.8, marker='.', label=arm_label)
                else:
                    axes[0, col].plot(steps, [r['trailer_fp'] for r in points],
                                      color=color, lw=1.8, marker='.', label=arm_label)
                    axes[1, col].plot(steps, [r['trailer_fp_per_million_valid'] for r in points],
                                      color=color, lw=1.8, marker='.', label=arm_label)
            axes[0, col].set_title(label, fontsize=14)
            for row in range(2):
                ax = axes[row, col]
                ax.grid(alpha=.2)
                ax.set_xlabel('Training steps (K)')
                ax.set_xlim(0, 100)
                ax.spines[['top', 'right']].set_visible(False)
                ax.legend(fontsize=8, loc='best')
                if name == 'miou_curves':
                    ax.set_ylabel('Semantic mIoU (%)' if row == 0 else 'Occupied IoU (%)')
                    ax.set_ylim((27, 44) if row == 0 else (40, 61))
                else:
                    ax.set_ylabel('Trailer FP voxels (symlog)' if row == 0
                                  else 'Trailer FP per million valid voxels')
                    if row == 0:
                        ax.set_yscale('symlog', linthresh=1)
                    ax.set_ylim(bottom=0)
        fig.suptitle('Fixed GT-supported class analysis | complete validation checkpoints only'
                     if name == 'miou_curves' else
                     'Trailer false predictions | zero trailer GT voxels in this validation set', fontsize=15)
        fig.savefig(output / (name + '.png'), dpi=170)
        fig.savefig(output / (name + '.svg'))
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    raw = args.snapshot.read_bytes()
    rows, trailer_rows, paired, summary = analyze(json.loads(raw))
    summary['snapshot_sha256'] = hashlib.sha256(raw).hexdigest()
    summary['analyzed_at_utc'] = datetime.now(timezone.utc).isoformat()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / 'curves.csv', rows)
    write_csv(args.output_dir / 'trailer_sources.csv', trailer_rows)
    write_csv(args.output_dir / 'paired_comparison.csv', paired)
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    plot_curves(rows, args.output_dir)
    print(json.dumps(dict(records=len(rows), output_dir=str(args.output_dir),
                          latest_paired=summary['latest_paired']), indent=2))


if __name__ == '__main__':
    main()
