import copy
import json
from pathlib import Path

import pytest

from tasks.detection_3d.bevheight_plus.training import PREDICTION_REPAIR, validate_prediction_continuation
from tasks.detection_3d.common.prepare import digest


def fixture(tmp_path):
    parent = tmp_path / 'old/checkpoint_002000'
    parent.mkdir(parents=True)
    (parent / 'full_state.pth').write_bytes(b'full-state')
    for rank in range(8):
        (parent / f'rank_{rank}.pth').write_bytes(b'rng-ema-coverage')
    sha = digest(parent / 'full_state.pth')
    (parent / 'manifest.json').write_text(json.dumps(dict(status='complete', world_size=8,
        step=2000, full_state_sha256=sha)))
    old = dict(model='bevheight_plus', height_stage='fusion', world_size=8, mixed=True,
               budget=50000, seed=0, height_parent_selection=dict(selected=14000, source_changes={}),
               code_sha256={'bevheight_plus/model.py': 'old'})
    new = dict(old, height_prediction_repair=PREDICTION_REPAIR,
               code_sha256={'bevheight_plus/model.py': 'new'})
    output = tmp_path / 'new/fusion'
    evidence = tmp_path / 'acceptance.json'
    evidence.write_text(json.dumps(dict(status='complete', test_used=False, parent_sha256=sha,
        code_sha256=new['code_sha256'], samples=1620, world_size=8, returncode=0, missing=0,
        duplicates=0, predictions_preserved=True, only_zero_sizes_changed=True,
        resumed_eight_rank_qualification=True)))
    transition = dict(schema='height-prediction-continuation-v1', parent_checkpoint=str(parent),
        output=str(output), step=2000, parent_sha256=sha, parent_code_sha256=old['code_sha256'],
        qualified_code_sha256=new['code_sha256'], validation_receipt=str(evidence),
        validation_receipt_sha256=digest(evidence))
    return dict(protocol=old, step=2000), parent, output, new, transition


def test_prediction_continuation_preserves_full_state_contract(tmp_path):
    validate_prediction_continuation(*fixture(tmp_path))


@pytest.mark.parametrize('key,value', [('budget', 100000), ('seed', 1), ('mixed', False), ('world_size', 4)])
def test_prediction_continuation_rejects_training_changes(tmp_path, key, value):
    args = list(fixture(tmp_path))
    args[3][key] = value
    with pytest.raises(ValueError):
        validate_prediction_continuation(*args)


def test_prediction_continuation_rejects_evidence_change(tmp_path):
    args = fixture(tmp_path)
    evidence = args[4]['validation_receipt']
    Path(evidence).write_text('{}')
    with pytest.raises(ValueError, match='receipt changed'):
        validate_prediction_continuation(*args)


def test_prediction_continuation_rejects_empty_rank(tmp_path):
    args = fixture(tmp_path)
    (args[1] / 'rank_7.pth').write_bytes(b'')
    with pytest.raises(ValueError, match='parent checkpoint'):
        validate_prediction_continuation(*args)


def test_prediction_continuation_rejects_parent_selection_change(tmp_path):
    args = list(fixture(tmp_path))
    args[3]['height_parent_selection'] = copy.deepcopy(args[3]['height_parent_selection'])
    args[3]['height_parent_selection']['selected'] = 12000
    with pytest.raises(ValueError, match='selection changed'):
        validate_prediction_continuation(*args)
