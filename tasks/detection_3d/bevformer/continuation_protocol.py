"""Validation-only selection and an explicit new low-LR continuation schedule."""

import math


def lr_ratio(step, budget):
    if not 0 <= step < budget:
        raise ValueError("Step is outside the continuation budget")
    return .01 + .99 * (1 + math.cos(math.pi * step / max(1, budget - 1))) / 2


def select_candidate(candidates):
    if not candidates or not all(math.isfinite(c["mAP_10class"]) for c in candidates):
        raise ValueError("Missing or non-finite validation candidates")
    return min(candidates, key=lambda c: (-c["mAP_10class"], c["step"]))


def prefetch_gate(reference, proposed):
    if reference["world_size"] != 8 or proposed["world_size"] != 8:
        raise ValueError("Eight ranks required")
    for key in ("source_sha256", "steps", "sampling_signature", "input_fingerprints"):
        if reference[key] != proposed[key]:
            raise ValueError(f"Profile inputs differ: {key}")
    if not reference["finite"] or not proposed["finite"]:
        raise ValueError("Non-finite profile")
    # Require a meaningful wall-clock improvement, not just device allocation.
    gain = reference["seconds_per_step"] / proposed["seconds_per_step"] - 1
    return dict(passed=gain >= .05, throughput_gain_fraction=gain)
