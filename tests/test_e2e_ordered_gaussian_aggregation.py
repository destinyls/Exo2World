import pytest
import torch
import torch.nn.functional as F

from tasks.e2e.common.ordered_gaussian_aggregation import derivatives, reference_derivatives


@pytest.mark.parametrize('chunk', [4, 19])
def test_aggregation_derivatives_match_native_formula(chunk):
    torch.manual_seed(43)
    shapes, starts = torch.tensor([[5, 7], [3, 4]]), torch.tensor([0, 35])
    value = torch.randn(2, 3, 47, 16, requires_grad=True)
    locations = (torch.rand(2, 19, 3, 2)*1.4-.2).requires_grad_()
    weights = torch.rand(2, 19, 3, 2, 4, requires_grad=True)
    incoming = torch.randn(2, 19, 16)
    expected = 0
    for camera in range(3):
        loc = locations[:, :, camera]
        valid = ((loc > 0) & (loc < 1)).all(-1)
        for level, ((h, w), start) in enumerate(zip(shapes.tolist(), starts.tolist())):
            feature = value[:, camera, start:start+h*w].transpose(1, 2).reshape(2, 16, h, w)
            sampled = F.grid_sample(feature, (2*loc-1).unsqueeze(2), align_corners=False)
            sampled = sampled.squeeze(-1).transpose(1, 2).reshape(2, 19, 4, 4)
            expected = expected + (sampled*weights[:, :, camera, level, :, None]
                                   * valid[..., None, None]).flatten(-2)
    reference = torch.autograd.grad(expected, (value, locations, weights), incoming)
    actual = derivatives(value, shapes, starts, locations, weights, incoming, chunk=chunk)
    repeated = derivatives(value, shapes, starts, locations, weights, incoming, chunk=chunk)
    for a, b, c in zip(actual, reference, repeated):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(a, c, rtol=0, atol=0)


@pytest.mark.parametrize('chunk', [4, 19])
@pytest.mark.parametrize('visibility', ['mixed', 'none', 'all'])
def test_compaction_preserves_ordered_reference(chunk, visibility):
    torch.manual_seed(43)
    shapes, starts = torch.tensor([[5, 7], [3, 4]]), torch.tensor([0, 35])
    value = torch.randn(2, 3, 47, 16)
    locations = torch.rand(2, 19, 3, 2)
    if visibility == 'none':
        locations.fill_(-1000)
    elif visibility == 'mixed':
        # Excluded boundaries, far-out points, and repeated visible locations.
        locations[:, :4] = torch.tensor([0., 1., -1000., 1000.])[:, None, None]
        locations[:, 4:8] = .01
    weights = torch.randn(2, 19, 3, 2, 4)
    incoming = torch.randn(2, 19, 16)
    expected = reference_derivatives(value, shapes, starts, locations, weights, incoming, chunk)
    actual = derivatives(value, shapes, starts, locations, weights, incoming, chunk)
    repeated = derivatives(value, shapes, starts, locations, weights, incoming, chunk)
    for a, b, c in zip(actual, expected, repeated):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(a, c, rtol=0, atol=0)


def test_compaction_rejects_nonfinite_locations():
    with pytest.raises(ValueError, match='finite sampling'):
        derivatives(torch.zeros(1, 1, 1, 4), torch.tensor([[1, 1]]), torch.tensor([0]),
                    torch.full((1, 1, 1, 2), float('nan')), torch.ones(1, 1, 1, 1, 1),
                    torch.ones(1, 1, 4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Fused level VJP requires CUDA/HIP')
@pytest.mark.parametrize('channels,height,width,queries', [(16, 5, 7, 19), (128, 8, 22, 32768)])
def test_fused_level_matches_compact_reference(channels, height, width, queries):
    pytest.importorskip('triton')
    from tasks.e2e.common.gaussian_level_vjp import level_vjp
    from tasks.e2e.common.ordered_gaussian_aggregation import level_output

    torch.manual_seed(43)
    feature = torch.randn(1, height*width, channels, device='cuda').transpose(1, 2).reshape(1, channels, height, width)
    locations = torch.rand(1, queries, 2, device='cuda')*.999+.0005
    locations[:, :3] = .0005
    weights = torch.randn(1, queries, 4, device='cuda')
    incoming = torch.randn(1, queries, channels, device='cuda')
    inputs = [v.detach().requires_grad_() for v in (feature, locations, weights)]
    expected = torch.autograd.grad(level_output(*inputs), inputs, incoming)
    actual = level_vjp(feature, locations, weights, incoming)
    repeated = level_vjp(feature, locations, weights, incoming)
    for a, b, c in zip(actual, expected, repeated):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(a, c, rtol=0, atol=0)
