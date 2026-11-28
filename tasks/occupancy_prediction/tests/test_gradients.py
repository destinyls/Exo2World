import pytest
import torch

from tasks.occupancy_prediction.common.gradients import checked_clip_grad_norm


def reference(parameters):
    parameters = list(parameters)
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients or any(not torch.isfinite(g).all() for g in gradients):
        raise RuntimeError("Missing/non-finite gradients")
    norm = torch.nn.utils.clip_grad_norm_(parameters, 35.)
    if not torch.isfinite(norm) or norm <= 0:
        raise RuntimeError("Invalid gradient norm")
    return norm


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [.01, 1., 100.])
def test_identical_clipping_and_adamw_updates(dtype, scale):
    torch.manual_seed(10)
    a = torch.nn.Sequential(torch.nn.Linear(8, 12), torch.nn.Tanh(), torch.nn.Linear(12, 2)).to(dtype)
    b = torch.nn.Sequential(torch.nn.Linear(8, 12), torch.nn.Tanh(), torch.nn.Linear(12, 2)).to(dtype)
    b.load_state_dict(a.state_dict())
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-5, weight_decay=.01) for m in (a, b)]
    for _ in range(3):
        x = torch.randn(4, 8, dtype=dtype)
        norms = []
        for model, optimizer, clip in zip((a, b), optimizers, (reference, checked_clip_grad_norm)):
            optimizer.zero_grad(set_to_none=True)
            (model(x).square().sum() * scale).backward()
            norms.append(clip(model.parameters()))
            optimizer.step()
        assert torch.equal(*norms)
        for p, q in zip(a.parameters(), b.parameters()):
            assert torch.equal(p, q)
            assert torch.equal(p.grad, q.grad)
            for key, value in optimizers[0].state[p].items():
                other = optimizers[1].state[q][key]
                assert torch.equal(value, other) if torch.is_tensor(value) else value == other


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 0., 3e38])
def test_rejects_invalid_gradients(bad):
    for clip in (reference, checked_clip_grad_norm):
        p = torch.nn.Parameter(torch.ones(2))
        p.grad = torch.full_like(p, bad)
        with pytest.raises(RuntimeError):
            clip([p])


def test_no_gradients_rejected_and_none_entries_allowed():
    empty = torch.nn.Parameter(torch.ones(2))
    with pytest.raises(RuntimeError):
        checked_clip_grad_norm([empty])
    with pytest.raises(RuntimeError):
        checked_clip_grad_norm([])
    active = torch.nn.Parameter(torch.ones(2))
    active.grad = torch.ones_like(active)
    assert torch.equal(checked_clip_grad_norm(iter([empty, active])), torch.tensor(2.).sqrt())


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_rejected_before_mutating_gradients(bad):
    p = torch.nn.Parameter(torch.ones(2))
    p.grad = torch.tensor([1., bad])
    before = p.grad.clone()
    with pytest.raises(RuntimeError):
        checked_clip_grad_norm([p])
    torch.testing.assert_close(p.grad, before, rtol=0, atol=0, equal_nan=True)
