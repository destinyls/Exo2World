import pytest
import torch
import torch.nn.functional as F

from tasks.e2e.common.ordered_dcn import reference


@pytest.mark.parametrize('groups,offset_groups', [(1, 1), (2, 2), (2, 1)])
def test_zero_offsets_equal_grouped_convolution(groups, offset_groups):
    torch.manual_seed(43)
    x = torch.randn(2, 4, 5, 7, requires_grad=True)
    w = torch.randn(6, 4//groups, 3, 3, requires_grad=True)
    b = torch.randn(6, requires_grad=True)
    offset = torch.zeros(2, 18*offset_groups, 5, 7)
    mask = torch.ones(2, 9*offset_groups, 5, 7)
    expected = F.conv2d(x, w, b, padding=1, groups=groups)
    actual = reference(x, offset, w, b, mask, 1, 1, 1)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    incoming = torch.randn_like(expected)
    a = torch.autograd.grad(actual, (x, w, b), incoming)
    e = torch.autograd.grad(expected, (x, w, b), incoming)
    for first, second in zip(a, e):
        torch.testing.assert_close(first, second, rtol=1e-4, atol=1e-5)


def test_deformed_gradcheck():
    torch.manual_seed(43)
    variables = [torch.randn(1, 2, 3, 4, dtype=torch.double),
                 torch.rand(1, 2, 3, 4, dtype=torch.double)*.3+.1,
                 torch.randn(2, 2, 1, 1, dtype=torch.double),
                 torch.randn(2, dtype=torch.double),
                 torch.rand(1, 1, 3, 4, dtype=torch.double)]
    variables = [v.requires_grad_() for v in variables]
    assert torch.autograd.gradcheck(lambda *v: reference(*v, 1, 0, 1), variables)
