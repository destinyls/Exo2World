import copy
import json
from types import SimpleNamespace

import pytest

from tasks.detection_3d.common.prepare import digest
from tasks.detection_3d.common.sparsebev_repair import (
    REPAIR,
    apply_repair,
    validate_execution,
    validate_parent,
)


def fixture(tmp_path):
    parent = tmp_path / "diagnostic" / "checkpoint_004000"
    parent.mkdir(parents=True)
    for name in ["full_state.pth", *[f"rank_{r}.pth" for r in range(8)]]:
        (parent / name).write_bytes(b"test")
    sha = digest(parent / "full_state.pth")
    (parent / "manifest.json").write_text(json.dumps(dict(
        status="complete", step=4000, world_size=8, full_state_sha256=sha)))
    base = dict(model="sparsebev", arm="gt_only", mixed=False, budget=100000,
                qualification=False, infos_sha256="infos", code_sha256={"common/benchmark.py": "old"})
    old = dict(base, diagnostic=True, diagnosis=dict(REPAIR))
    new = dict(base, sparsebev_repair=dict(REPAIR),
               code_sha256={"common/benchmark.py": "new", "common/sparsebev_repair.py": "repair"})
    result = dict(baseline_map=.005, candidate_map=.08, parent_2000_map=.03,
                  samples=1620, world_size=8, missing=0, duplicates=0,
                  input_order_equal=True, returncodes=[0, 0, 0, 0], parent_sha256=sha)
    evidence = tmp_path / "acceptance.json"
    evidence.write_text(json.dumps(dict(status="complete", variant="lr", test_used=False,
                                       arms={arm: result for arm in ("gt_only", "gt_virtual")})))
    output = tmp_path / "formal"
    transition = dict(schema="sparsebev-lr-continuation-v1", arm="gt_only",
                      parent_checkpoint=str(parent), output=str(output), parent_sha256=sha,
                      parent_code_sha256=old["code_sha256"],
                      qualified_code_sha256=new["code_sha256"],
                      validation_receipt=str(evidence), validation_receipt_sha256=digest(evidence))
    return dict(step=4000, protocol=old), parent, output, new, transition


def test_valid_continuation(tmp_path):
    validate_parent(*fixture(tmp_path))


@pytest.mark.parametrize("change", ["batch", "history", "weights", "code", "step", "arm", "gate"])
def test_reject_protocol_and_evidence_changes(tmp_path, change):
    state, parent, output, protocol, transition = fixture(tmp_path)
    if change == "batch":
        protocol["global_batch"] = 16
    elif change == "history":
        state["protocol"]["diagnosis"]["history"] = True
    elif change == "weights":
        (parent / "full_state.pth").write_bytes(b"changed")
    elif change == "code":
        protocol["code_sha256"]["common/runner_data.py"] = "changed"
        transition["qualified_code_sha256"] = copy.deepcopy(protocol["code_sha256"])
    elif change == "step":
        state["step"] = 18000
    elif change == "arm":
        transition["arm"] = "gt_virtual"
    elif change == "gate":
        evidence = tmp_path / "acceptance.json"
        record = json.loads(evidence.read_text())
        record["arms"]["gt_virtual"]["candidate_map"] = .002
        evidence.write_text(json.dumps(record))
        transition["validation_receipt_sha256"] = digest(evidence)
    with pytest.raises(ValueError):
        validate_parent(state, parent, output, protocol, transition)


def test_execution_scope_and_lr_groups(tmp_path):
    source = tmp_path / "sampling.py"
    source.write_text("scale_weights.permute(0, 2, 3, 1, 4, 5)")
    validate_execution("sparsebev", 100000, "original", source)
    source.write_text("# aligned example: scale_weights.permute(0, 3, 2, 1, 4, 5)\n"
                      "scale_weights.permute(0,2,3,1,4,5)\n")
    validate_execution("sparsebev", 100000, "original", source)
    with pytest.raises(ValueError):
        validate_execution("polarformer", 100000, "original", source)
    source.write_text("scale_weights.permute(0, 3, 2, 1, 4, 5)")
    with pytest.raises(ValueError):
        validate_execution("sparsebev", 100000, "original", source)
    model = SimpleNamespace(detector=SimpleNamespace(stop_prev_grad=1, checkpoint_frame_features=False))
    optimizer = SimpleNamespace(param_groups=[{"lr": 2e-4}, {"lr": 8e-5}, {"lr": 2e-5}])
    apply_repair(model, optimizer)
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([5e-5, 2e-5, 5e-6])
