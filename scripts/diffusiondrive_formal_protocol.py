"""Approved three-arm budgets, independent of the installed training runtime."""

import os

PROFILE = "formal_10k_40k"
ARMS = (
    dict(arm="gt_only_10k", role="gt", domain="gt_only", iterations=10000,
         validation_every=500, gt_per_step=48, virtual_per_step=0),
    dict(arm="gt_virtual_40k", role="mixed", domain="gt_virtual", iterations=40000,
         validation_every=2000, gt_per_step=24, virtual_per_step=24),
    dict(arm="gt_only_40k", role="gt", domain="gt_only", iterations=40000,
         validation_every=2000, gt_per_step=48, virtual_per_step=0),
)
NODES = {"gt": os.environ.get("DD_NODE_GT"), "mixed": os.environ.get("DD_NODE_MIXED")}
COMPARISONS = (
    ("equal_compute", "gt_only_40k", "gt_virtual_40k"),
    ("gt_budget_effect", "gt_only_10k", "gt_only_40k"),
    ("augmentation_and_budget", "gt_only_10k", "gt_virtual_40k"),
)


def validation_steps(item: dict) -> list[int]:
    maximum, interval = item["iterations"], item["validation_every"]
    if maximum <= 0 or interval <= 0 or maximum % interval or interval % 500:
        raise ValueError("Validation steps must be saved checkpoints, including the last step")
    steps = list(range(interval, maximum + 1, interval))
    if len(steps) != 20:
        raise ValueError("Every formal run must have exactly 20 selection candidates")
    return steps


def validate_protocol(protocol: dict) -> None:
    if not all(NODES.values()) or len(set(NODES.values())) != len(NODES):
        raise ValueError("Set distinct DD_NODE_GT and DD_NODE_MIXED before using the formal protocol")
    if protocol.get("profile") != PROFILE:
        raise ValueError("Not the approved formal budget profile")
    if protocol["seeds"] != [0, 1, 2] or protocol["world_size"] != 8 or protocol["global_batch"] != 48:
        raise ValueError("Formal seeds or batch contract changed")
    if protocol["evaluation_world_size"] != 8 or protocol["node_by_role"] != NODES:
        raise ValueError("Formal execution assignment changed")
    expected = {(f"{a['arm']}_seed{s}", s): a for s in protocol["seeds"] for a in ARMS}
    if len(protocol["runs"]) != len(expected):
        raise ValueError("Expected nine independent runs")
    seen = set()
    for item in protocol["runs"]:
        key = (item["name"], item["seed"])
        if key not in expected or key in seen:
            raise ValueError("Unexpected or repeated run")
        seen.add(key)
        if any(item.get(field) != value for field, value in expected[key].items()):
            raise ValueError(f"Changed formal budget: {item['name']}")
        validation_steps(item)
