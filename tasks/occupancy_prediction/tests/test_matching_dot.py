import pytest
import torch

from tasks.occupancy_prediction.common.matching_dot import matching_dot


def test_rejects_autograd_and_non_fp32_before_kernel_import():
    with pytest.raises(ValueError, match='detached'):
        matching_dot(torch.ones(2, 4, requires_grad=True), torch.ones(3, 4))
    with pytest.raises(ValueError, match='FP32'):
        matching_dot(torch.ones(2, 4, dtype=torch.float64), torch.ones(3, 4))
    with pytest.raises(ValueError, match='HCU'):
        matching_dot(torch.ones(2, 4), torch.ones(3, 4))


@pytest.mark.parametrize('shape', [(0, 4), (3, 0), (3, 5), (3, 2, 2)])
def test_rejects_invalid_shapes(shape):
    with pytest.raises(ValueError, match='matrices'):
        matching_dot(torch.ones(2, 4), torch.ones(shape))


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason='HCU required')
@pytest.mark.parametrize('length', [1, 4096, 4097, 9001])
def test_chunk_boundaries_and_repeat(length):
    torch.manual_seed(43)
    a = torch.rand(9, length, device='cuda')
    b = torch.rand(3, length, device='cuda')
    expected = a @ b.T
    result = matching_dot(a, b)
    torch.testing.assert_close(result, expected, rtol=2e-4, atol=1e-5)
    assert torch.equal(result, matching_dot(a, b))
