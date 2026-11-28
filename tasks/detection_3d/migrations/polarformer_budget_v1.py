"""Explicit parent lineage for an authorized paired budget/execution transition."""

import json

from ..common.prepare import digest


def validate_parent(state, checkpoint, run, protocol, transition):
    if transition["schema"] != "polarformer-continuation-v1":
        raise ValueError("Unknown continuation schema")
    if (protocol["model"] != "polarformer" or protocol["budget"] != 100000
            or state["protocol"]["budget"] != 200000 or state["protocol"]["qualification"]
            or protocol["qualification"]):
        raise ValueError("Continuation only permits formal PolarFormer 200k to 100k")
    if (str(checkpoint.resolve()) != transition["parent_checkpoint"]
            or str(run.resolve()) != transition["output"]
            or run.resolve() == checkpoint.parent.resolve()
            or transition["arm"] != protocol["arm"]
            or state["step"] != protocol["schedule"]["transition_step"]
            or transition["schedule"] != protocol["schedule"]):
        raise ValueError("Continuation path/arm/step/schedule mismatch")
    if state["protocol"] != transition["parent_protocol"]:
        raise ValueError("Parent protocol changed")
    receipt = json.loads((checkpoint / "manifest.json").read_text())
    if (receipt["full_state_sha256"] != transition["parent_full_state_sha256"]
            or digest(checkpoint / "full_state.pth") != receipt["full_state_sha256"]):
        raise ValueError("Parent full state digest mismatch")
    allowed = {"budget", "validation_steps", "code_sha256", "schedule", "execution"}
    before = {k: v for k, v in state["protocol"].items() if k not in allowed}
    after = {k: v for k, v in protocol.items() if k not in allowed}
    if before != after:
        raise ValueError("Continuation changed data, model, sampling or evaluation protocol")
    if transition["new_code_sha256"] != protocol["code_sha256"]:
        raise ValueError("Continuation source differs from qualified source")
