"""Explicit LR-ablation policy, separate from the default SparseBEV recipe."""

import ast
from pathlib import Path

REPAIR = dict(variant="lr", layout="legacy", history=False, lr_multiplier=0.25,
              stop_prev_grad=1, checkpoint_frame_features=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_execution(model_name, budget, geometry, source):
    require(model_name == "sparsebev" and budget == 100000 and geometry == "original",
            "SparseBEV repair requires the original-resolution 100K protocol")
    tree = ast.parse(Path(source).read_text())
    permutations = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "permute" and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "scale_weights"):
            permutations.append(tuple(arg.value if isinstance(arg, ast.Constant) else None for arg in node.args))
    require(permutations == [(0, 2, 3, 1, 4, 5)],
            "The accepted LR branch requires its isolated legacy sampling layout")


def apply_repair(model, optimizer):
    require(model.detector.stop_prev_grad == 1 and not model.detector.checkpoint_frame_features,
            "History configuration differs from the accepted LR branch")
    for group in optimizer.param_groups:
        group["lr"] *= REPAIR["lr_multiplier"]
