import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tasks.occupancy_prediction.common import ordered_deform_conv as dcn
from tasks.occupancy_prediction.common.deterministic_resampling import _ordered_input_gradient


@pytest.mark.parametrize("groups,deform_groups,stride,dilation", [(1, 1, 1, 1), (2, 1, 1, 1), (4, 2, 2, 1), (2, 4, 1, 2)])
def test_grouped_zero_offset_input_vjp_matches_convolution(groups, deform_groups, stride, dilation):
    torch.manual_seed(5)
    x = torch.randn(2, 8, 7, 9, dtype=torch.float64, requires_grad=True)
    w = torch.randn(8, 8 // groups, 3, 3, dtype=torch.float64)
    y = F.conv2d(x, w, padding=1, stride=stride, dilation=dilation, groups=groups)
    dy = torch.randn_like(y)
    expected, = torch.autograd.grad(y, x, dy)
    ho, wo = y.shape[-2:]
    offsets = x.new_zeros(2, deform_groups * 18, ho, wo)
    kwargs = dict(kW=3, kH=3, dW=stride, dH=stride, padW=1, padH=1,
                  dilationW=dilation, dilationH=dilation, group=groups,
                  deformable_group=deform_groups, im2col_step=2)
    columns, pixel, shape = dcn.columns_and_grid(x, offsets, dy, w, **kwargs)
    grid = pixel.clone()
    grid[..., 0] = (grid[..., 0] + .5) * (2 / x.shape[-1]) - 1
    grid[..., 1] = (grid[..., 1] + .5) * (2 / x.shape[-2]) - 1
    actual = _ordered_input_gradient(columns, grid, shape, "zeros", False).reshape_as(x)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    offsets[:, 0] = .25
    offsets[:, 1] = -.75
    _, shifted, _ = dcn.columns_and_grid(x, offsets, dy, w, **kwargs)
    assert shifted[0, 0, 0, 0] == pytest.approx(-1.75)
    assert shifted[0, 0, 0, 1] == pytest.approx(-.75)


def test_scope_replaces_only_input_gradient_and_restores_on_error(monkeypatch):
    def native(*args, **kwargs):
        for i in (3, 4, 6):
            args[i].fill_(i)

    module = ModuleType("mmcv")
    module._ext = SimpleNamespace(deform_conv_backward_input=native)
    monkeypatch.setitem(sys.modules, "mmcv", module)
    monkeypatch.setattr(dcn, "input_gradient", lambda *args, **kwargs: torch.tensor([11.]))
    args = [torch.zeros(1) for _ in range(7)]
    with pytest.raises(RuntimeError, match="restore"):
        with dcn.deform_input_diagnosis(True):
            module._ext.deform_conv_backward_input(*args, group=4)
            assert [args[i].item() for i in (3, 4, 6)] == [11., 4., 6.]
            raise RuntimeError("restore")
    assert module._ext.deform_conv_backward_input is native
    with dcn.deform_input_diagnosis(False):
        assert module._ext.deform_conv_backward_input is native
