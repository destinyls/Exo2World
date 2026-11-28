"""The compatibility bridge only converts device identifiers."""
import importlib.util
from pathlib import Path

import torch


def test_stream_bridge_keeps_device_and_return_value():
    path = Path(__file__).parents[1] / 'tasks/e2e/diffusiondrive/torch_compat.py'
    spec = importlib.util.spec_from_file_location('dd_torch_compat', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seen = []
    marker = object()

    def original(device):
        seen.append(device)
        return marker

    bridge = module.device_stream_bridge(original)
    existing = torch.device('cuda', 3)
    for device in (2, -1, existing):
        assert bridge(device) is marker
    assert seen == [torch.device('cuda', 2), torch.device('cpu'), existing]
    assert seen[2] is existing


def test_evaluation_scatter_uses_native_ddp_without_extra_scatter():
    from types import SimpleNamespace
    path = Path(__file__).parents[1] / 'tasks/e2e/diffusiondrive/evaluation_compat.py'
    spec = importlib.util.spec_from_file_location('dd_eval_compat', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []

    def scatter(inputs, kwargs, device):
        calls.append((inputs, kwargs, device))
        return [(inputs[0] + 1,)], [dict(value=kwargs['value'] + 2)]

    def native(self, x, value):
        return x + value

    wrapper = SimpleNamespace(device_ids=[3], to_kwargs=scatter)
    forward = module.scatter_forward(native)
    assert forward(wrapper, 4, value=5) == 12
    assert calls == [((4,), dict(value=5), 3)]
    wrapper.device_ids = []
    assert forward(wrapper, 4, value=5) == 9
    assert len(calls) == 1
