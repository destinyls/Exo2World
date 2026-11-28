import numpy as np
import pytest

from tasks.occupancy_prediction.common.grid import CLASSES
from tasks.occupancy_prediction.tools.analyze_class_curves import analyze, matrix_metrics


def example():
    matrix = np.eye(len(CLASSES), dtype=np.int64) * 100
    matrix[CLASSES.index('trailer'), CLASSES.index('trailer')] = 0
    return matrix


def test_absent_trailer_changes_dynamic_denominator_but_preserves_source_penalty():
    m = example()
    before = matrix_metrics(m, m.sum(1))
    assert before['fixed_classes'] == before['dynamic_classes'] == 15
    assert before['fixed_miou'] == before['dynamic_miou'] == 1
    support = m.sum(1)
    car, trailer = CLASSES.index('car'), CLASSES.index('trailer')
    m[car, car] -= 1
    m[car, trailer] += 1
    after = matrix_metrics(m, support)
    assert after['fixed_classes'] == 15 and after['dynamic_classes'] == 16
    assert after['fixed_miou'] == pytest.approx((14 + .99) / 15)
    assert after['dynamic_miou'] == pytest.approx((14 + .99) / 16)
    assert after['trailer_fp'] == after['trailer_fp_from_occupied'] == 1
    assert after['trailer_sources']['car'] == 1
    assert after['trailer_fp_per_million_valid'] == pytest.approx(1e6 / 1600)


def test_free_voxel_false_positive_still_counted_separately():
    m = example()
    support = m.sum(1)
    m[0, 0] -= 7
    m[0, CLASSES.index('trailer')] = 7
    result = matrix_metrics(m, support)
    assert result['fixed_miou'] == 1
    assert result['trailer_fp'] == result['trailer_fp_from_free'] == 7
    assert result['occupied_iou'] == pytest.approx(1500 / 1507)


def test_actual_gt_trailer_is_included_and_true_positives_not_called_false():
    m = np.eye(len(CLASSES), dtype=np.int64) * 100
    result = matrix_metrics(m, m.sum(1))
    assert result['fixed_classes'] == 16
    assert result['trailer_gt'] == result['trailer_tp'] == 100
    assert result['trailer_fp'] == 0


def test_support_mismatch_fails_instead_of_mixing_validation_sets():
    m = example()
    with pytest.raises(ValueError, match='GT support differs'):
        matrix_metrics(m, m.sum(1) + 1)


@pytest.mark.parametrize('matrix', [np.zeros((2, 2), dtype=int), example().astype(float), -example()])
def test_invalid_matrix_rejected(matrix):
    with pytest.raises(ValueError, match='confusion matrix'):
        matrix_metrics(matrix, example().sum(1))


def snapshot():
    from copy import deepcopy

    metric = dict(status='complete', samples=1620, world_size=8, duplicates=0, missing=0,
                  step=2000, confusion_matrix=example().tolist(), valid_voxels=1600,
                  per_class_iou={name: None if name == 'trailer' else 1.0 for name in CLASSES},
                  semantic_miou=1.0, occupied_iou=1.0)
    record = dict(metric=metric, coverage_verified=True, source='readonly/metrics.json',
                  source_sha256='example', frame_ids_sha256='same-frames', indices_sha256='same-indices')
    runs = {f'tpvformer/{arm}': dict(records=[deepcopy(record)], selection=None)
            for arm in ('gt_only', 'gt_virtual')}
    return dict(runs=runs, expected_samples=1620, expected_world_size=8, captured_at_unix=0)


def test_analysis_preserves_input_and_uses_earliest_tied_best():
    from copy import deepcopy

    source = snapshot()
    run = source['runs']['tpvformer/gt_only']
    later = deepcopy(run['records'][0])
    later['metric']['step'] = 4000
    run['records'].append(later)
    run['selection'] = dict(selected_step=4000)
    before = deepcopy(source)
    rows, sources, pairs, summary = analyze(source)
    assert source == before
    assert len(rows) == 3 and len(pairs) == 1
    assert len(sources) == 3 * (len(CLASSES) - 1)
    assert summary['excluded_occupied_classes'] == ['trailer']
    result = summary['runs']['tpvformer/gt_only']
    assert result['diagnostic_best']['step'] == 2000
    assert result['original_selection']['selected_step'] == 4000
    assert result['missing_2k_steps'] == []


def test_analysis_rejects_nonmatching_frame_membership():
    source = snapshot()
    source['runs']['tpvformer/gt_virtual']['records'][0]['frame_ids_sha256'] = 'other-frames'
    with pytest.raises(ValueError, match='coverage'):
        analyze(source)


def test_analysis_rejects_unreproducible_original_metric():
    source = snapshot()
    source['runs']['tpvformer/gt_only']['records'][0]['metric']['semantic_miou'] = .5
    with pytest.raises(ValueError, match='reproduce original'):
        analyze(source)


def test_analysis_flags_missing_checkpoints_without_interpolation():
    source = snapshot()
    source['runs']['tpvformer/gt_only']['records'][0]['metric']['step'] = 4000
    _, _, _, summary = analyze(source)
    assert summary['runs']['tpvformer/gt_only']['missing_2k_steps'] == [2000]
    assert not summary['latest_paired']
