"""Explicit proportional-to-balanced continuation without resetting training state."""

import json
from pathlib import Path

import numpy as np

SCHEMA = "detection-sampling-continuation-v1"
MODELS = {"streampetr", "polarformer", "bevformer", "bevdepth"}
ALLOWED_SOURCE_CHANGES = {
    "common/benchmark.py", "common/experiment.py", "common/sampling_transition.py",
}


def contract(record):
    if (record.get("schema") != SCHEMA or record.get("from") != "dataset_proportional"
            or record.get("to") != "balanced" or type(record.get("step")) is not int
            or record["step"] <= 0):
        raise ValueError("Invalid sampling transition")
    return dict(schema=SCHEMA, step=record["step"], previous_policy=record["from"],
                policy="balanced", sequence="absolute_global_update",
                parent_sha256=record["parent_sha256"])


def expected_counts(sizes, updates, world_size, seed, transition):
    # Import here so the frozen runner's sampler implementation remains authoritative.
    from .experiment import CycleSampler

    start = transition["step"]
    if (transition.get("schema") != SCHEMA or transition.get("previous_policy") != "dataset_proportional"
            or transition.get("policy") != "balanced"
            or transition.get("sequence") != "absolute_global_update"
            or world_size != 8 or set(sizes) != {"gt", "virtual"} or updates < start):
        raise ValueError("Invalid phased sampling coverage")
    old = CycleSampler(sizes, seed, world_size, 1, True, "dataset_proportional")
    balanced = CycleSampler(sizes, seed, world_size, 1, True, "balanced")

    def prefix(domain, step):
        cycles, remainder = divmod(step * (world_size // 2), sizes[domain])
        result = np.full(sizes[domain], cycles, dtype=np.int64)
        result[balanced.permutation(domain, cycles)[:remainder]] += 1
        return result

    return {d: values + prefix(d, updates) - prefix(d, start)
            for d, values in old.expected_counts(start).items()}


def validate_protocol(old, new, transition):
    if (new.get("model") not in MODELS or old.get("sampling_policy") != "dataset_proportional"
            or new.get("sampling_policy", "balanced") != "balanced"
            or not new.get("mixed") or new.get("arm") != "gt_virtual"
            or new.get("world_size") != 8 or new.get("global_batch") != 8
            or new.get("per_rank_batch") != 1 or new.get("budget") != 100000
            or new.get("sampling_transition") != contract(transition)):
        raise ValueError("Wrong model, sampler, batch, budget or transition")
    ignore = {"sampling", "sampling_policy", "sampling_domain_sizes", "sampling_transition", "code_sha256"}
    if {k:v for k,v in old.items() if k not in ignore} != {k:v for k,v in new.items() if k not in ignore}:
        raise ValueError("Sampling continuation changed model/data/optimizer/schedule protocol")
    if new["sampling"] != "domain-wise permutation cycle":
        raise ValueError("Unexpected balanced sampler")
    if (old["code_sha256"] != transition["parent_code_sha256"]
            or new["code_sha256"] != transition["qualified_code_sha256"]):
        raise ValueError("Source identity mismatch")
    changed = {k for k in old["code_sha256"].keys() | new["code_sha256"].keys()
               if old["code_sha256"].get(k) != new["code_sha256"].get(k)}
    if not changed <= ALLOWED_SOURCE_CHANGES:
        raise ValueError(f"Unrelated source changes: {sorted(changed - ALLOWED_SOURCE_CHANGES)}")


def validate_parent(state, parent, output, protocol, transition):
    from .prepare import digest

    parent, output = Path(parent).resolve(), Path(output).resolve()
    validate_protocol(state["protocol"], protocol, transition)
    if (Path(transition["parent_checkpoint"]).resolve() != parent
            or Path(transition["output"]).resolve() != output
            or parent.parent == output or parent.parent in output.parents or output in parent.parents
            or state["step"] != transition["step"]):
        raise ValueError("Wrong parent, step or isolated output")
    receipt = json.loads((parent / "manifest.json").read_text())
    if (receipt["status"] != "complete" or receipt["world_size"] != 8
            or receipt["step"] != state["step"]
            or receipt["full_state_sha256"] != transition["parent_sha256"]
            or digest(parent / "full_state.pth") != transition["parent_sha256"]
            or not all((parent / f"rank_{r}.pth").stat().st_size > 0 for r in range(8))):
        raise ValueError("Incomplete or changed parent checkpoint")
