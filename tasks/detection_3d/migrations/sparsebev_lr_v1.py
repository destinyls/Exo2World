"""Frozen 4K LR-ablation acceptance policy; not a general training default."""

import json
from pathlib import Path

from ..common.prepare import digest
from ..sparsebev.repair import REPAIR, require


def validate_parent(state, parent, output, protocol, transition):
    parent, output = Path(parent).resolve(), Path(output).resolve()
    require(transition["schema"] == "sparsebev-lr-continuation-v1", "Wrong transition schema")
    require(transition["arm"] == protocol["arm"]
            and Path(transition["parent_checkpoint"]).resolve() == parent
            and Path(transition["output"]).resolve() == output, "Continuation target mismatch")
    require(output != parent.parent and parent.parent not in output.parents
            and output not in parent.parents, "Continuation must preserve diagnostic output")
    require(protocol["sparsebev_repair"] == REPAIR and state["step"] == 4000,
            "Only the accepted 4K LR branch may be continued")
    receipt = json.loads((parent / "manifest.json").read_text())
    require(receipt["status"] == "complete" and receipt["step"] == 4000
            and receipt["world_size"] == 8, "Incomplete 4K parent")
    require(all((parent / name).stat().st_size > 0
                for name in ["full_state.pth", *[f"rank_{r}.pth" for r in range(8)]]),
            "Missing full-state parent files")
    require(digest(parent / "full_state.pth") == receipt["full_state_sha256"]
            == transition["parent_sha256"], "Changed parent weights")
    old = state["protocol"]
    diagnosis = old["diagnosis"]
    require(old["diagnostic"] is True and old["qualification"] is False
            and all(diagnosis.get(k) == v for k, v in REPAIR.items()),
            "Parent is not the accepted LR diagnostic")
    old_core = {k: v for k, v in old.items()
                if k not in ("diagnosis", "diagnostic", "code_sha256")}
    new_core = {k: v for k, v in protocol.items()
                if k not in ("sparsebev_repair", "code_sha256")}
    require(old_core == new_core, "Changed data, schedule, batch or model protocol")
    require(old["code_sha256"] == transition["parent_code_sha256"]
            and protocol["code_sha256"] == transition["qualified_code_sha256"],
            "Unrecorded source change")
    changed = {k for k in old["code_sha256"].keys() | protocol["code_sha256"].keys()
               if old["code_sha256"].get(k) != protocol["code_sha256"].get(k)}
    require(changed <= {"common/benchmark.py", "common/sparsebev_repair.py"},
            "Continuation changes unqualified model or data code")
    evidence = Path(transition["validation_receipt"])
    require(digest(evidence) == transition["validation_receipt_sha256"], "Changed acceptance receipt")
    accepted = json.loads(evidence.read_text())
    require(accepted["status"] == "complete" and accepted["variant"] == "lr"
            and accepted["test_used"] is False, "Paired acceptance missing")
    for arm in ("gt_only", "gt_virtual"):
        result = accepted["arms"][arm]
        baseline, candidate = result["baseline_map"], result["candidate_map"]
        require(candidate >= baseline + .005 and candidate >= 1.25 * baseline
                and candidate >= result["parent_2000_map"], "Paired repair gate failed")
        require(result["samples"] == 1620 and result["world_size"] == 8
                and result["missing"] == result["duplicates"] == 0
                and result["input_order_equal"] is True
                and result["returncodes"] == [0, 0, 0, 0], "Incomplete paired validation")
    require(accepted["arms"][protocol["arm"]]["parent_sha256"] == transition["parent_sha256"],
            "Acceptance refers to a different parent")
