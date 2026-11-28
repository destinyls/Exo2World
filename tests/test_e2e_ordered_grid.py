"""Only the new backward candidate; existing qualification is not repeated."""
import unittest

import torch
import torch.nn.functional as F

from tasks.e2e.common.ordered_deform import reference
from tasks.e2e.common.ordered_grid import check, grid_sample, installed


class OrderedGridTests(unittest.TestCase):
    def test_native_forward_backward_and_replay(self):
        check('cpu')

    def test_gradcheck(self):
        source = torch.randn(1, 2, 3, 4, dtype=torch.double, requires_grad=True)
        grid = (torch.rand(1, 2, 3, 2, dtype=torch.double)*1.8-.9).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(grid_sample, (source, grid)))

    def test_deform_reference_gradcheck(self):
        shapes = torch.tensor([[2, 3], [1, 2]])
        value = torch.randn(1, 8, 2, 2, dtype=torch.double, requires_grad=True)
        locations = torch.rand(1, 2, 2, 2, 2, 2, dtype=torch.double, requires_grad=True)
        weights = torch.rand(1, 2, 2, 2, 2, dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda v, loc, w: reference(v, shapes, loc, w),
                                                (value, locations, weights)))

    def test_identity_duplicates_edges_and_channel_chunks(self):
        for height, width in ((1, 1), (3, 4)):
            for padding in ('zeros', 'border'):
                source = torch.randn(2, 65, height, width, requires_grad=True)
                grid = torch.tensor([[[[-1., -1.], [0., 0.], [0., 0.], [1., 1.]]]]).repeat(2, 1, 1, 1).requires_grad_()
                for align in (False, True):
                    a = grid_sample(source, grid, padding_mode=padding, align_corners=align)
                    b = F.grid_sample(source, grid, padding_mode=padding, align_corners=align)
                    weight = torch.randn_like(a)
                    for x, y in zip(torch.autograd.grad(a, (source, grid), weight),
                                    torch.autograd.grad(b, (source, grid), weight)):
                        torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-5)

    def test_install_is_scoped_and_unsupported_rejected(self):
        original = F.grid_sample
        with installed():
            self.assertIsNot(F.grid_sample, original)
            source = torch.randn(1, 2, 3, 4)
            grid = torch.zeros(1, 2, 3, 2)
            torch.testing.assert_close(F.grid_sample(source, grid, mode='nearest', align_corners=False),
                                       original(source, grid, mode='nearest', align_corners=False), rtol=0, atol=0)
        self.assertIs(F.grid_sample, original)
        with self.assertRaises(ValueError):
            grid_sample(torch.zeros(1, 2, 3, 4), torch.zeros(1, 2, 3, 2), mode='nearest')


if __name__ == '__main__':
    unittest.main()
