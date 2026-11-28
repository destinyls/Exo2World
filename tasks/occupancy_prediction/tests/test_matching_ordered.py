import numpy as np
import pytest
import torch

from tasks.occupancy_prediction.common.matching_dot import matching_dot_ordered


def test_cpu_not_silently_accepted():
    with pytest.raises(ValueError, match='HCU'):
        matching_dot_ordered(torch.ones(2, 3), torch.ones(1, 3))


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason='HCU only')
@pytest.mark.parametrize('length', [31, 4097])
@pytest.mark.parametrize('blocked', [False, True])
def test_ordered_binary_mask_matches_sequential_fp32(length, blocked):
    torch.manual_seed(43)
    a = torch.rand(5, length, device='cuda')
    b = (torch.rand(3, length, device='cuda') > .5).float()
    b[0].zero_()
    actual = matching_dot_ordered(a, b, blocked=blocked).cpu()
    x, y = a.cpu().numpy(), b.cpu().numpy()
    expected = torch.tensor([[np.cumsum(x[i]*y[j], dtype=np.float32)[-1] for j in range(3)] for i in range(5)])
    assert torch.equal(actual, expected)
    assert torch.equal(matching_dot_ordered(a, b, blocked=blocked).cpu(), actual)
