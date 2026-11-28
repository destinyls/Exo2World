"""Step budgets and an explicit, LR-continuous extension of a saved run."""

import math

ARMS = ("gt_only_40k", "gt_virtual_40k", "gt_only_100k", "gt_virtual_100k")


def budget_for_arm(arm):
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm: {arm}")
    return 100000 if arm.endswith("100k") else 40000


def learning_rate_scale(step, budget, anchor_step=0, anchor_scale=1.0):
    if not 0 <= anchor_step < step <= budget:
        raise ValueError("Update must follow the anchor and remain within budget")
    if anchor_step:
        if budget - anchor_step < 2 or anchor_scale < 0.001:
            raise ValueError("Invalid continuation interval or learning rate")
        progress = (step - anchor_step - 1) / (budget - anchor_step - 1)
        return 0.001 + (anchor_scale - 0.001) * (1 + math.cos(math.pi * progress)) / 2
    scale = 0.001 + 0.999 * (1 + math.cos(math.pi * (step - 1) / budget)) / 2
    return scale * ((1 / 3 + 2 / 3 * (step - 1) / 500) if step <= 500 else 1)


def validate_extension(parent, current, step):
    if parent.get("continuation"):
        raise ValueError("Nested budget extensions require a separate protocol")
    if parent["arm"].rsplit("_", 1)[0] != current["arm"].rsplit("_", 1)[0]:
        raise ValueError("Cannot change GT/Virtual arm during continuation")
    if not 0 < step < parent["budget"] < current["budget"]:
        raise ValueError("Expected an unfinished shorter-budget parent")
    for key in set(parent) | set(current):
        if key not in {"arm", "budget", "qualification"} and parent.get(key) != current.get(key):
            raise ValueError(f"Continuation protocol changed: {key}")
