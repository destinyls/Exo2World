"""PyTorch optimizer regressions; run with make test-model."""

import copy

import torch

from tasks.detection_3d.common.efficiency import coalesce_adamw_groups, local_loss


def test_coalescing_retains_moments_and_per_parameter_hyperparameters():
    torch.manual_seed(3)
    before = [torch.nn.Parameter(torch.randn(7)) for _ in range(6)]
    original = torch.optim.AdamW([dict(params=[p], lr=.001 if i % 2 else .0001)
                                 for i, p in enumerate(before)], weight_decay=.01, foreach=True)
    for p in before:
        p.grad = torch.randn_like(p)
    original.step()
    after = [torch.nn.Parameter(p.detach().clone()) for p in before]
    resumed = torch.optim.AdamW([dict(params=[p], lr=.001 if i % 2 else .0001)
                                for i, p in enumerate(after)], weight_decay=.01, foreach=True)
    resumed.load_state_dict(copy.deepcopy(original.state_dict()))
    state_ids = {p: id(v) for p, v in resumed.state.items()}
    coalesce_adamw_groups(resumed)
    assert len(resumed.param_groups) == 2
    assert all(id(resumed.state[p]) == identity for p, identity in state_ids.items())
    for a, b in zip(before, after):
        a.grad = torch.randn_like(a)
        b.grad = a.grad.clone()
    original.step()
    resumed.step()
    for a, b in zip(before, after):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        for name in ("exp_avg", "exp_avg_sq", "step"):
            torch.testing.assert_close(original.state[a][name], resumed.state[b][name], rtol=0, atol=0)
    again = [torch.nn.Parameter(p.detach().clone()) for p in after]
    restored = torch.optim.AdamW([dict(params=[p], lr=.001 if i % 2 else .0001)
                                 for i, p in enumerate(again)], weight_decay=.01, foreach=True)
    coalesce_adamw_groups(restored)
    restored.load_state_dict(copy.deepcopy(resumed.state_dict()))
    for a, b in zip(after, again):
        torch.testing.assert_close(restored.state[b]["exp_avg"], resumed.state[a]["exp_avg"])


def test_loss_sum_keeps_the_native_objective_and_gradient():
    a = torch.tensor([1., 3.], requires_grad=True)
    b = torch.tensor([2., 4.], requires_grad=True)
    result = local_loss(dict(loss_a=a, loss_b=[b, a * 2], accuracy=b * 100))
    assert result.item() == 9.
    result.backward()
    torch.testing.assert_close(a.grad, torch.tensor([1.5, 1.5]))
    torch.testing.assert_close(b.grad, torch.tensor([.5, .5]))
