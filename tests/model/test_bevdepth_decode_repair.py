"""PyTorch decoder and continuation regressions; run with make test-model."""

import hashlib
import json

import pytest
import torch

from tasks.detection_3d.common.bevdepth_decode_repair import (
    REPAIR,
    PositiveDimensionCoder,
    positive_dimensions,
    validate_parent,
)


def test_underflow_only():
    values = torch.tensor([0., 1.e-40, 1.e-20, .2, 3., 500.])
    fixed = positive_dimensions(values)
    assert fixed[0] == torch.finfo(torch.float32).tiny
    assert torch.equal(fixed[1:], values[1:])
    assert torch.equal(values, torch.tensor([0., 1.e-40, 1.e-20, .2, 3., 500.]))


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -1.])
def test_invalid_dimensions_still_fail(value):
    with pytest.raises(ValueError, match="Nonfinite or negative"):
        positive_dimensions(torch.tensor([value]))


def test_precision_is_not_silently_changed():
    with pytest.raises(ValueError, match="FP32"):
        positive_dimensions(torch.tensor([0.], dtype=torch.float64))


def test_wrapper_preserves_other_decoder_inputs():
    boxes = torch.tensor([[1., 2., 3., 0., 2., 1., .3, .4, .5]])
    captured = []
    class Coder:
        norm_bbox = True

        def decode(self, *args, **kwargs):
            captured.append((args, kwargs))
            return [dict(bboxes=boxes, scores="unchanged", labels="unchanged")]

    wrapper = PositiveDimensionCoder(Coder())
    objects = [object() for _ in range(5)]
    result = wrapper.decode(*objects[:4], torch.tensor([float('inf'), 2.]), objects[4], task_id=2)[0]
    args, kwargs = captured[0]
    assert all(args[i] is objects[i] for i in range(4))
    assert args[5] is objects[4] and kwargs == dict(task_id=2)
    assert wrapper.norm_bbox is True
    assert result['bboxes'][0, 3] == torch.finfo(torch.float32).tiny
    assert torch.equal(result['bboxes'][:, 4:], boxes[:, 4:])
    assert boxes[0, 3] == 0 and result['scores'] == result['labels'] == "unchanged"


@pytest.fixture
def continuation(tmp_path):
    parent = tmp_path / "old/checkpoint_006000"
    parent.mkdir(parents=True)
    (parent / "full_state.pth").write_bytes(b"full-state")
    sha = hashlib.sha256(b"full-state").hexdigest()
    (parent / "manifest.json").write_text(json.dumps(dict(
        status="complete", step=6000, world_size=8, full_state_sha256=sha)))
    for rank in range(8):
        (parent / f"rank_{rank}.pth").write_bytes(b"rank-state")
    old = dict(model="bevdepth", world_size=8, arm="gt_virtual", budget=100000,
               sampling_policy="dataset_proportional", seed=0,
               code_sha256={"common/benchmark.py": "old", "bevdepth/model.py": "same"})
    new = dict(old, bevdepth_decode_repair=REPAIR, code_sha256={
        "common/benchmark.py": "new", "common/bevdepth_decode_repair.py": "fix", "bevdepth/model.py": "same"})
    evidence = tmp_path / "acceptance.json"
    evidence.write_text(json.dumps(dict(status="complete", test_used=False,
        parent_sha256=sha, code_sha256=new["code_sha256"], samples=1620, world_size=8,
        missing=0, duplicates=0, predictions_preserved=True, only_zero_sizes_changed=True, returncode=0)))
    output = tmp_path / "new"
    transition = dict(schema="bevdepth-decode-continuation-v1", parent_checkpoint=str(parent),
        output=str(output), step=6000, parent_sha256=sha, parent_code_sha256=old["code_sha256"],
        qualified_code_sha256=new["code_sha256"], validation_receipt=str(evidence),
        validation_receipt_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest())
    return dict(step=6000, protocol=old), parent, output, new, transition


def test_validated_parent_may_continue(continuation):
    validate_parent(*continuation)


@pytest.mark.parametrize("field,value", [("seed", 1), ("budget", 200000), ("sampling_policy", "balanced")])
def test_training_protocol_cannot_change(continuation, field, value):
    continuation[3][field] = value
    with pytest.raises(ValueError, match="protocol changed"):
        validate_parent(*continuation)


def test_parent_weights_cannot_change(continuation):
    (continuation[1] / "full_state.pth").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Parent state changed"):
        validate_parent(*continuation)


def test_other_source_cannot_change(continuation):
    continuation[3]["code_sha256"]["bevdepth/model.py"] = "changed"
    with pytest.raises(ValueError, match="Unrelated source change"):
        validate_parent(*continuation)


def test_acceptance_must_be_unchanged(continuation):
    from pathlib import Path

    Path(continuation[4]["validation_receipt"]).write_text('{}')
    with pytest.raises(ValueError, match="Acceptance receipt changed"):
        validate_parent(*continuation)
