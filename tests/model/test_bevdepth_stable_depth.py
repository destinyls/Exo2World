"""PyTorch depth stability regressions; run with make test-model."""

import pytest
import torch
from torch.nn import functional as F

from tasks.detection_3d.bevdepth.model import depth_loss
from tasks.detection_3d.bevdepth.stable_depth import (
    CurrentDepthLogits,
    depth_loss_from_logits,
    softmax_binary_cross_entropy,
)


@pytest.mark.parametrize("scale", [.1, 1., 3.])
def test_matches_probability_bce_value_and_gradient(scale):
    generator = torch.Generator().manual_seed(41)
    logits = (torch.randn(31, 112, generator=generator, dtype=torch.double) * scale).requires_grad_()
    targets = torch.randint(112, (31,), generator=generator)
    expected = F.binary_cross_entropy(logits.softmax(-1), F.one_hot(targets, 112).double(), reduction="none").sum(-1)
    actual = softmax_binary_cross_entropy(logits, targets)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    old_grad = torch.autograd.grad(expected.sum(), logits, retain_graph=True)[0]
    new_grad = torch.autograd.grad(actual.sum(), logits)[0]
    torch.testing.assert_close(new_grad, old_grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("target", [0, 1])
@pytest.mark.parametrize("peak", [20., 100., 100000.])
def test_saturated_logits_have_finite_bounded_gradients(peak, target):
    logits = torch.tensor([[peak, 0., -peak]], requires_grad=True)
    loss = softmax_binary_cross_entropy(logits, torch.tensor([target])).sum()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().max() <= 2.01
    if target == 1:
        assert logits.grad[0, 1] < -.9


def test_regression_rounded_unit_probability_amplifies_legacy_gradient():
    logits = torch.tensor([[18., 0., 0.]], requires_grad=True)
    target = torch.tensor([1])
    probabilities = logits.softmax(-1)
    assert probabilities[0, 0] == 1.
    legacy = F.binary_cross_entropy(probabilities, F.one_hot(target, 3).float(), reduction="sum")
    legacy_grad = torch.autograd.grad(legacy, logits, retain_graph=True)[0]
    stable = softmax_binary_cross_entropy(logits, target).sum()
    stable_grad = torch.autograd.grad(stable, logits)[0]
    assert legacy_grad.abs().max() > 1000.
    assert stable_grad.abs().max() < 2.01


def test_same_depth_bins_mask_weight_and_reduction():
    torch.manual_seed(18)
    labels = torch.zeros(1, 4, 32, 32)
    labels[0, :, 1, 1] = torch.tensor([2., 1., 57.9, 58.])
    labels[0, :, 18, 18] = torch.tensor([4., 7., 12., 55.])
    logits = torch.randn(4, 112, 2, 2, requires_grad=True)
    old, old_count = depth_loss(labels, logits.softmax(1))
    new, new_count = depth_loss_from_logits(labels, logits)
    assert old_count == new_count == 6
    torch.testing.assert_close(new, old, rtol=1e-6, atol=1e-6)
    a = torch.autograd.grad(old, logits, retain_graph=True)[0]
    b = torch.autograd.grad(new, logits)[0]
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_empty_targets_are_differentiable_zero():
    logits = torch.randn(4, 112, 2, 2, requires_grad=True)
    loss, count = depth_loss_from_logits(torch.zeros(1, 4, 32, 32), logits)
    loss.backward()
    assert count == 0 and loss == 0 and logits.grad.count_nonzero() == 0


def test_capture_ignores_no_grad_history_and_requires_consumption():
    from types import SimpleNamespace

    net = torch.nn.Conv2d(3, 192, 1)
    capture = CurrentDepthLogits(SimpleNamespace(backbone=SimpleNamespace(depth_net=net)))
    capture.before_forward()
    out = net(torch.randn(4, 3, 2, 2))
    with pytest.raises(RuntimeError, match="Unconsumed"):
        capture.before_forward()
    with torch.no_grad():
        net(torch.randn(4, 3, 2, 2))
    loss, _ = capture.depth_loss(torch.ones(1, 4, 32, 32) * 8, out[:, :112].softmax(1))
    loss.backward()
    capture.before_forward()
    capture.close()
    assert not net._forward_hooks
