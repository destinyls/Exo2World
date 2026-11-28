import copy
import hashlib
import json
import math

import pytest

from tasks.detection_3d.common.continuation import validate_parent
from tasks.detection_3d.common.experiment import candidate_steps, lr_scale, resumed_lr_scale


def test_continuous_100k_has_no_resume_lr_jump_and_reaches_floor():
    schedule = dict(kind="continuous_cosine", transition_step=8000, original_budget=200000)
    assert resumed_lr_scale(7999, 100000, schedule) == lr_scale(7999, 200000)
    assert resumed_lr_scale(8000, 100000, schedule) == lr_scale(7999, 200000)
    assert math.isclose(resumed_lr_scale(99999, 100000, schedule), .001)
    values = [resumed_lr_scale(i, 100000, schedule) for i in range(8000, 100000, 173)]
    assert all(a >= b for a, b in zip(values, values[1:]))
    assert resumed_lr_scale(499, 100000, schedule) == lr_scale(499, 200000)


def test_old_schedule_and_candidate_policy_unchanged():
    assert resumed_lr_scale(7000, 200000) == lr_scale(7000, 200000)
    assert len(candidate_steps(200000)) == 95
    assert candidate_steps(100000) == list(range(12000, 100001, 2000))


@pytest.mark.parametrize("start,budget", [(0, 100000), (100000, 100000), (99999, 100000), (8000, 200000)])
def test_rejects_invalid_schedule(start, budget):
    with pytest.raises(ValueError):
        resumed_lr_scale(start, budget, dict(transition_step=start, original_budget=200000))


@pytest.fixture
def parent(tmp_path):
    checkpoint = tmp_path / "old/checkpoint_008000"
    checkpoint.mkdir(parents=True)
    (checkpoint / "full_state.pth").write_bytes(b"local test state")
    digest = hashlib.sha256(b"local test state").hexdigest()
    (checkpoint / "manifest.json").write_text(json.dumps(dict(full_state_sha256=digest)))
    old = dict(model="polarformer", arm="gt_only", budget=200000, qualification=False,
               validation_steps=candidate_steps(200000), code_sha256={"old": "abc"},
               infos_sha256="frozen-data", seed=0, global_batch=8, precision="fp32")
    schedule = dict(kind="continuous_cosine", transition_step=8000, original_budget=200000)
    new = dict(old, budget=100000, validation_steps=candidate_steps(100000),
               code_sha256={"new": "def"}, schedule=schedule, execution="polarformer_grouped_v1")
    run = tmp_path / "new"
    transition = dict(schema="polarformer-continuation-v1", arm="gt_only", parent_checkpoint=str(checkpoint),
                      output=str(run), schedule=schedule, parent_protocol=copy.deepcopy(old),
                      parent_full_state_sha256=digest, new_code_sha256=new["code_sha256"])
    return dict(protocol=old, step=8000), checkpoint, run, new, transition


def test_explicit_parent_allows_only_recorded_budget_execution_transition(parent):
    validate_parent(*parent)


@pytest.mark.parametrize("field,value", [("infos_sha256", "different-data"), ("seed", 1),
                                         ("global_batch", 16), ("precision", "fp16")])
def test_parent_rejects_unapproved_protocol_changes(parent, field, value):
    parent[3][field] = value
    with pytest.raises(ValueError, match="changed data"):
        validate_parent(*parent)


def test_parent_rejects_modified_weights(parent):
    (parent[1] / "full_state.pth").write_bytes(b"modified")
    with pytest.raises(ValueError, match="digest"):
        validate_parent(*parent)
