"""Regression for legacy MMDetection's (0, 4) empty sampling result."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("positive", [False, True])
def test_sparsebev_empty_targets_preserve_background_and_positive_targets(positive):
    path = Path(__file__).resolve().parents[2] / (
        "tasks/detection_3d/sparsebev/upstream/models/sparsebev_head.py"
    )
    method = next(node for node in ast.walk(ast.parse(path.read_text()))
                  if isinstance(node, ast.FunctionDef) and node.name == "_get_target_single")
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    pos = torch.tensor([1] if positive else [], dtype=torch.long)
    neg = torch.tensor([0, 2] if positive else [0, 1, 2], dtype=torch.long)
    boxes = torch.arange(9, dtype=torch.float32).reshape(1, 9) if positive else torch.empty(0, 9)
    sampled = SimpleNamespace(pos_inds=pos, neg_inds=neg,
                              pos_assigned_gt_inds=torch.zeros(len(pos), dtype=torch.long),
                              pos_gt_bboxes=boxes if positive else torch.empty(0, 4))
    head = SimpleNamespace(num_classes=10, code_weights=None,
                           assigner=SimpleNamespace(assign=lambda *args: None),
                           sampler=SimpleNamespace(sample=lambda *args: sampled))
    prediction = torch.zeros(3, 10, requires_grad=True)
    result = scope["_get_target_single"](
        head, torch.zeros(3, 10), prediction,
        torch.tensor([2] if positive else [], dtype=torch.long), boxes)
    labels, label_weights, targets, weights, actual_pos, actual_neg = result
    assert targets.shape == (3, 9)
    assert torch.equal(actual_pos, pos) and torch.equal(actual_neg, neg)
    assert torch.all(labels[neg] == 10) and torch.all(label_weights == 1)
    assert torch.all(weights[neg] == 0)
    if positive:
        assert labels[1] == 2 and torch.equal(targets[1], boxes[0])
        assert torch.all(weights[1] == 1)
    else:
        assert not targets.any() and not weights.any()
    ((prediction[:, :9] - targets).square() * weights[:, :9]).sum().backward()
    assert torch.isfinite(prediction.grad).all()


def test_empty_denoising_outputs_are_retained():
    path = Path(__file__).resolve().parents[2] / (
        "tasks/detection_3d/sparsebev/upstream/models/sparsebev_head.py"
    )
    method = next(node for node in ast.walk(ast.parse(path.read_text()))
                  if isinstance(node, ast.FunctionDef) and node.name == "forward")
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    cls = torch.zeros(6, 1, 9, 10)
    boxes = torch.zeros_like(cls)
    mask = {"pad_size": 0}
    head = SimpleNamespace(
        init_query_bbox=torch.nn.Embedding(9, 10), label_enc=None,
        prepare_for_dn_input=lambda *args: (None, None, None, mask),
        transformer=lambda *args, **kwargs: (cls, boxes),
        pc_range=[-40, -40, -5, 40, 40, 5])
    result = scope["forward"](head, [torch.zeros(1, 1)], [{}])
    assert result["dn_mask_dict"] is mask
    known_cls, known_boxes = mask["output_known_lbs_bboxes"]
    assert known_cls.shape == known_boxes.shape == (6, 1, 0, 10)
    assert result["all_cls_scores"].shape == result["all_bbox_preds"].shape == (6, 1, 9, 10)


def test_empty_denoising_loss_joins_collective_and_keeps_zero_gradients():
    path = Path(__file__).resolve().parents[2] / (
        "tasks/detection_3d/sparsebev/upstream/models/sparsebev_head.py"
    )
    method = next(node for node in ast.walk(ast.parse(path.read_text()))
                  if isinstance(node, ast.FunctionDef) and node.name == "dn_loss_single")
    calls = []

    def reduce_mean(value):
        calls.append(value.clone())
        return value + 3.0

    scope = {"torch": torch, "reduce_mean": reduce_mean}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    cls = torch.empty(0, 10, requires_grad=True)
    boxes = torch.empty(0, 10, requires_grad=True)
    losses = scope["dn_loss_single"](None, cls, boxes, torch.empty(0, 9),
                                       torch.empty(0, dtype=torch.long), 0)
    assert len(calls) == 1 and calls[0].item() == 0
    assert all(value.item() == 0 for value in losses)
    sum(losses).backward()
    assert cls.grad is not None and boxes.grad is not None
