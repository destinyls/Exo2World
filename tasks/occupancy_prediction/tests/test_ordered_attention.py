import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from tasks.occupancy_prediction.common import ordered_attention
from tasks.occupancy_prediction.common.backward_probe import extension_probe


def test_attention_only_replaces_value_gradient_and_restores(monkeypatch):
    def native(*args, **kwargs):
        for index in (6, 7, 8):
            args[index].fill_(index)

    extension = SimpleNamespace(ms_deform_attn_backward=native)
    module = ModuleType("mmcv")
    module._ext = extension
    monkeypatch.setitem(sys.modules, "mmcv", module)
    monkeypatch.setattr(ordered_attention, "value_gradient", lambda *args: torch.tensor([12.]))
    args = [torch.zeros(1) for _ in range(9)]
    with pytest.raises(RuntimeError, match="test cleanup"):
        with ordered_attention.attention_value_diagnosis(True):
            extension.ms_deform_attn_backward(*args, im2col_step=64)
            assert [args[i].item() for i in (6, 7, 8)] == [12., 7., 8.]
            raise RuntimeError("test cleanup")
    assert extension.ms_deform_attn_backward is native
    with ordered_attention.attention_value_diagnosis(False):
        assert extension.ms_deform_attn_backward is native


def test_real_extension_probe_preserves_native_result(monkeypatch, tmp_path):
    calls = []

    def native(*args, **kwargs):
        calls.append(1)
        args[6].add_(len(calls))

    extension = SimpleNamespace(ms_deform_attn_backward=native)
    module = ModuleType("mmcv")
    module._ext = extension
    monkeypatch.setitem(sys.modules, "mmcv", module)
    args = [torch.zeros(1) for _ in range(9)]
    with extension_probe(tmp_path / "capture.pt") as rows:
        extension.ms_deform_attn_backward(*args)
        assert args[6].item() == 1.
        assert rows[0]["differences"][0]["index"] == 6
        extension.ms_deform_attn_backward(*args)
        assert len(calls) == 3  # Stop repeating after the first divergent extension.
    assert extension.ms_deform_attn_backward is native
    capture = torch.load(next(tmp_path.glob("*.pt")), weights_only=True)
    assert capture["args"][6].item() == 0.
    assert capture["outputs"][6].item() == 1.
