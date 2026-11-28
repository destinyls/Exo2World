import json
import os

import pytest
import torch

from tasks.e2e.common.protocol import sha256
from tasks.e2e.common.qualified_numerics import QualifiedNumerics, load_contract


def fixture(tmp_path, model='bev_planner'):
    parent, current, receipts = [tmp_path / name for name in ('parent', 'current', 'receipts')]
    for path in (parent, current, receipts):
        path.mkdir()
    manifest = dict(model=model, files={'adapter.py': 'original', 'e2e_common/ordered_grid.py': 'grid'})
    for path in (parent, current):
        (path/'runtime_manifest.json').write_text(json.dumps(manifest))
    baseline = [dict(step=n, input_sha256='input', rng_sha256='rng', loss=1., gradient_norm=1.) for n in (1, 2)]
    matched = [dict(row, losses_comparison=dict(passed=True), gradients=dict(passed=True),
                    parameters=dict(passed=True)) for row in baseline]
    receipt = dict(status='complete', initial_model_sha256='model', initial_buffers_sha256='buffer',
                   runtime_sha256=sha256(parent/'runtime_manifest.json'), bucket_view=False,
                   deterministic_conv=True, strict_determinism=True, ordered_grid=True,
                   trials=dict(baseline=baseline, baseline_replay=matched, prefetch=matched))
    for rank in range(8):
        (receipts/f'rank_{rank}.json').write_text(json.dumps(dict(receipt, rank=rank)))
    return parent, current, receipts, manifest


def test_contract_allows_only_driver_and_unused_operator_changes(tmp_path):
    parent, current, receipts, manifest = fixture(tmp_path)
    manifest['files'].update({'e2e_common/benchmark.py': 'new-driver', 'e2e_common/ordered_loss.py': 'unused',
                             'e2e_common/ordered_gaussian_aggregation.py': 'unused',
                             'e2e_common/gaussian_level_vjp.py': 'unused',
                             'e2e_common/sparse_indexed_add.py': 'unused',
                             'e2e_common/sparse_pair_plan.py': 'unused'})
    (current/'runtime_manifest.json').write_text(json.dumps(manifest))
    assert load_contract(receipts, parent, current)['strict_determinism']
    manifest['files']['adapter.py'] = 'different-model'
    (current/'runtime_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Qualified source changed'):
        load_contract(receipts, parent, current)


def test_contract_refuses_failed_update(tmp_path):
    parent, current, receipts, _ = fixture(tmp_path)
    path = receipts/'rank_1.json'
    receipt = json.loads(path.read_text())
    receipt['trials']['prefetch'][1]['parameters']['passed'] = False
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='did not pass'):
        load_contract(receipts, parent, current)


def test_contract_refuses_genad_two_update_pass(tmp_path):
    parent, current, receipts, _ = fixture(tmp_path, model='genad')
    with pytest.raises(ValueError, match='no approved extended numerical profile'):
        load_contract(receipts, parent, current)


def test_contract_accepts_genad_repaired_eight_updates(tmp_path):
    parent, current, receipts, _ = fixture(tmp_path, model='genad')
    for path in receipts.glob('rank_*.json'):
        value = json.loads(path.read_text())
        value['ordered_gru'] = True
        for name, rows in value['trials'].items():
            value['trials'][name] = [dict(rows[0], step=step) for step in range(1, 9)]
        path.write_text(json.dumps(value))
    assert load_contract(receipts, parent, current)['ordered_gru']


def test_scoped_settings_restored_even_on_error():
    before = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
              torch.are_deterministic_algorithms_enabled())
    with pytest.raises(RuntimeError), QualifiedNumerics({}) as profile:
        profile.model_ready(torch.nn.Identity(), torch.device('cpu'))
        assert torch.are_deterministic_algorithms_enabled()
        raise RuntimeError('test cleanup')
    assert before == (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
                      torch.are_deterministic_algorithms_enabled())


@pytest.mark.parametrize('operator', ['gaussian_level_vjp.py', 'sparse_indexed_add.py',
                                    'sparse_pair_plan.py'])
def test_gaussian_profile_requires_aggregation_and_four_updates(tmp_path, operator):
    parent, current, receipts, _ = fixture(tmp_path, model='gaussianad')
    with pytest.raises(ValueError, match='no approved extended numerical profile'):
        load_contract(receipts, parent, current)
    for path in receipts.glob('rank_*.json'):
        value = json.loads(path.read_text())
        value.update(dict.fromkeys(('ordered_grid', 'ordered_coalesce', 'exact_spconv', 'ordered_sparse',
                                    'ordered_cross_entropy', 'ordered_dcn', 'ordered_gaussian_aggregation'), True))
        for name, rows in value['trials'].items():
            value['trials'][name] = [dict(rows[0], step=step) for step in range(1, 5)]
        path.write_text(json.dumps(value))
    assert load_contract(receipts, parent, current)['ordered_gaussian_aggregation']
    manifest = json.loads((current/'runtime_manifest.json').read_text())
    manifest['files'][f'e2e_common/{operator}'] = 'changed-active-operator'
    (current/'runtime_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=f'Qualified source changed: e2e_common/{operator}'):
        load_contract(receipts, parent, current)


def test_environment_restored(monkeypatch):
    monkeypatch.delenv('GAUSSIANAD_ORDERED_COALESCE', raising=False)
    monkeypatch.setenv('SPCONV_USE_EXPLICIT_BWD', 'previous')
    with QualifiedNumerics({}) as profile:
        profile.environment('GAUSSIANAD_ORDERED_COALESCE', '1')
        profile.environment('SPCONV_USE_EXPLICIT_BWD', '1')
    assert 'GAUSSIANAD_ORDERED_COALESCE' not in os.environ
    assert os.environ['SPCONV_USE_EXPLICIT_BWD'] == 'previous'
