"""Qualified height-family execution migration, with unchanged training equations."""

import json
from pathlib import Path


def positive_prediction(prediction):
    """Preserve all boxes/scores; represent exp underflow as the smallest normal FP32 size."""
    import numpy as np

    for box in prediction["boxes"]:
        if not np.isfinite(box).all() or min(box[3:6]) < 0:
            raise ValueError("Nonfinite or negative BEVHeight prediction")
        for axis in range(3, 6):
            if box[axis] == 0:
                box[axis] = float(np.finfo(np.float32).tiny)
    return prediction


def validate_continuation(state, parent, output, protocol, transition):
    from ..common.prepare import digest

    parent, output = Path(parent).resolve(), Path(output).resolve()
    old = state["protocol"]
    if (transition["schema"] != "height-efficiency-continuation-v1"
            or protocol["model"] not in ("bevheight_plus", "bevheight")
            or protocol.get("height_execution", {}).get("version") != "height_efficiency_v1"):
        raise ValueError("Wrong height execution migration")
    if Path(transition["parent_checkpoint"]).resolve() != parent or Path(transition["output"]).resolve() != output:
        raise ValueError("Continuation path mismatch")
    if output == parent.parent or parent.parent in output.parents or output in parent.parents:
        raise ValueError("Preserve the old run in a separate directory")
    omit = {"code_sha256", "workers", "height_execution"}
    if {k: v for k, v in old.items() if k not in omit} != {k: v for k, v in protocol.items() if k not in omit}:
        raise ValueError("Training/data/schedule/initialization protocol changed")
    receipt = json.loads((parent / "manifest.json").read_text())
    if (receipt["status"] != "complete" or receipt["world_size"] != protocol["world_size"]
            or receipt["step"] != state["step"] or state["step"] != transition["step"]):
        raise ValueError("Incomplete parent checkpoint")
    if any(not (parent / f"rank_{r}.pth").stat().st_size for r in range(protocol["world_size"])):
        raise ValueError("Missing rank state")
    if digest(parent / "full_state.pth") != receipt["full_state_sha256"] or receipt["full_state_sha256"] != transition["parent_sha256"]:
        raise ValueError("Parent checksum mismatch")
    if old["code_sha256"] != transition["parent_code_sha256"] or protocol["code_sha256"] != transition["qualified_code_sha256"]:
        raise ValueError("Source identity mismatch")
    allowed = {"common/benchmark.py", "common/runner_data.py", "common/multiview_inputs.py",
               "common/source_identity.py", "common/efficiency.py", "bevheight_plus/inputs.py",
               "bevheight_plus/model.py", "bevheight_plus/efficiency.py", "bevheight/model.py",
               "bevheight_plus/workflow.py", "bevheight/efficiency.py"}
    changed = {k for k in old["code_sha256"].keys() | protocol["code_sha256"].keys()
               if old["code_sha256"].get(k) != protocol["code_sha256"].get(k)}
    if not changed <= allowed:
        raise ValueError(f"Unrelated source changes: {sorted(changed - allowed)}")
    path = Path(transition["acceptance_receipt"])
    if digest(path) != transition["acceptance_sha256"]:
        raise ValueError("Acceptance receipt changed")
    evidence = json.loads(path.read_text())
    if (evidence["status"] != "complete" or evidence["world_size"] != 8
            or evidence["model"] != protocol["model"] or not evidence["output_gradient_equivalent"]
            or not evidence["resumed_eight_rank_qualification"] or evidence["test_used"]):
        raise ValueError("Efficiency not qualified")
