"""Frozen 6K decoder migration; preserve the original run and evidence gates."""

import json
from pathlib import Path

from ..bevdepth.decode_repair import REPAIR
from ..common.prepare import digest


def validate_parent(state, parent, output, protocol, transition):
    parent, output = Path(parent).resolve(), Path(output).resolve()
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    require(transition["schema"] == "bevdepth-decode-continuation-v1", "Wrong transition schema")
    require(protocol["model"] == "bevdepth" and protocol["bevdepth_decode_repair"] == REPAIR,
            "Wrong model or repair policy")
    require(Path(transition["parent_checkpoint"]).resolve() == parent
            and Path(transition["output"]).resolve() == output, "Wrong continuation paths")
    require(output != parent.parent and parent.parent not in output.parents and output not in parent.parents,
            "Continuation must preserve the original run")
    require(state["step"] == transition["step"] == 6000, "Expected the failed 6K parent")
    receipt = json.loads((parent / "manifest.json").read_text())
    require(receipt["status"] == "complete" and receipt["world_size"] == protocol["world_size"] == 8
            and receipt["step"] == state["step"], "Incomplete parent")
    require(all((parent / f"rank_{r}.pth").stat().st_size > 0 for r in range(8)), "Missing rank state")
    require(digest(parent / "full_state.pth") == receipt["full_state_sha256"]
            == transition["parent_sha256"], "Parent state changed")
    old = state["protocol"]
    require({k:v for k,v in old.items() if k != "code_sha256"}
            == {k:v for k,v in protocol.items() if k not in ("code_sha256", "bevdepth_decode_repair")},
            "Training/data/sampling/schedule protocol changed")
    require(old["code_sha256"] == transition["parent_code_sha256"]
            and protocol["code_sha256"] == transition["qualified_code_sha256"], "Source identity mismatch")
    changed = {k for k in old["code_sha256"].keys() | protocol["code_sha256"].keys()
               if old["code_sha256"].get(k) != protocol["code_sha256"].get(k)}
    require(changed <= {"common/benchmark.py", "common/bevdepth_decode_repair.py"},
            "Unrelated source change")
    evidence = Path(transition["validation_receipt"])
    require(digest(evidence) == transition["validation_receipt_sha256"], "Acceptance receipt changed")
    accepted = json.loads(evidence.read_text())
    require(accepted["status"] == "complete" and accepted["test_used"] is False
            and accepted["parent_sha256"] == transition["parent_sha256"]
            and accepted["code_sha256"] == protocol["code_sha256"], "Unqualified repaired parent")
    require(accepted["samples"] == 1620 and accepted["world_size"] == 8
            and accepted["missing"] == accepted["duplicates"] == 0
            and accepted["predictions_preserved"] is True
            and accepted["only_zero_sizes_changed"] is True
            and accepted["returncode"] == 0, "Full validation or prediction equivalence failed")
