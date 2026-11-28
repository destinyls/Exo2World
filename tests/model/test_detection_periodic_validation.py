"""PyTorch validation-state regressions; run with make test-model."""

import random

import numpy as np
import pytest
import torch

from tasks.detection_3d.common.periodic_validation import preserve_training_state, validation_due


def test_all_saved_intervals_trigger_before_training_finishes():
    assert [step for step in range(1, 100001) if validation_due(step, 2000)] == list(range(2000, 100001, 2000))
    assert not validation_due(0, 2000)
    assert not validation_due(2000, 2000, smoke=True)
    with pytest.raises(ValueError):
        validation_due(2000, 0)


def train_toy(with_validation):
    random.seed(43)
    np.random.seed(43)
    torch.manual_seed(43)
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.BatchNorm1d(3), torch.nn.Dropout(.3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    model.train()
    for step in range(4):
        images = torch.randn(4, 3) + random.random() + np.random.random()
        optimizer.zero_grad(set_to_none=True)
        model(images).square().mean().backward()
        optimizer.step()
        if with_validation and step == 1:
            with preserve_training_state(model, torch.device("cpu")):
                assert not model.training
                with torch.no_grad():
                    model(torch.randn(4, 3))
                random.random()
                np.random.random()
                model[1].running_mean.add_(20)
    return model.state_dict(), optimizer.state_dict(), random.random(), np.random.random(), torch.rand(3)


def test_validation_preserves_exact_training_trajectory_and_rng():
    plain = train_toy(False)
    periodic = train_toy(True)
    for key in plain[0]:
        assert torch.equal(plain[0][key], periodic[0][key]), key
    for key, state in plain[1]["state"].items():
        for name, value in state.items():
            assert torch.equal(value, periodic[1]["state"][key][name])
    assert plain[2:4] == periodic[2:4]
    assert torch.equal(plain[4], periodic[4])


def test_modes_and_local_buffers_are_restored_even_after_error():
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Dropout())
    model.train()
    model[0].eval()
    modes = [m.training for m in model.modules()]
    before = {name: value.clone() for name, value in model.named_buffers()}
    synchronized = []

    def synchronize(buffer):
        synchronized.append(buffer)
        buffer.fill_(17)

    with pytest.raises(RuntimeError, match="evaluation failed"):
        with preserve_training_state(model, torch.device("cpu"), synchronize):
            assert not any(m.training for m in model.modules())
            raise RuntimeError("evaluation failed")
    assert len(synchronized) == len(before)
    assert [m.training for m in model.modules()] == modes
    for name, value in model.named_buffers():
        assert torch.equal(value, before[name])
