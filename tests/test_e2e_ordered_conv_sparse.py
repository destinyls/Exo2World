import pytest
import torch

from tasks.e2e.common.ordered_conv import check, installed
from tasks.e2e.common.ordered_loss import check as check_loss
from tasks.e2e.common.ordered_sparse import (
    PairCache,
    _AnchorGather,
    _Sparse,
    _SparseReference,
    canonical_indices,
    canonical_indices_reference,
)


def test_conv_bias_native_and_restore():
    check(torch.device('cpu'))
    module = torch.nn.Conv2d(2, 2, 1)
    identities = [id(p) for p in module.parameters()]
    with pytest.raises(RuntimeError), installed(module):
        assert [id(p) for p in module.parameters()] == identities
        raise RuntimeError('restore')
    assert 'forward' not in module.__dict__


def test_loss_reduction_preserves_weight_ignore_and_smoothing():
    check_loss(torch.device('cpu'))


@pytest.mark.parametrize('inverse', [False, True])
def test_sparse_formula_and_backward(inverse):
    torch.manual_seed(43)
    features = torch.randn(4, 3, requires_grad=True)
    weights = torch.randn(3, 3, 2, requires_grad=True)
    pairs = torch.tensor([[[0, 1, -1], [1, 2, -1]],
                          [[1, 2, 3], [0, 1, 2]],
                          [[0, 3, -1], [2, 3, -1]]], dtype=torch.int32)
    counts = torch.tensor([2, 3, 2], dtype=torch.int32)
    expected = torch.zeros(4, 2)
    for k, n in enumerate(counts):
        ii, oi = pairs[k, int(inverse), :n].long(), pairs[k, 1-int(inverse), :n].long()
        expected = expected.index_add(0, oi, features[ii] @ weights[k])
    actual = _Sparse.apply(features, weights, pairs, counts, 4, inverse)
    incoming = torch.randn(4, 2)
    first = torch.autograd.grad(actual, (features, weights), incoming)
    second = torch.autograd.grad(expected, (features, weights), incoming)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for a, b in zip(first, second):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize('bad', ['bounds', 'duplicate'])
def test_sparse_rejects_invalid_index_before_gather(bad):
    pairs = torch.tensor([[[0, 1], [0, 2 if bad == 'bounds' else 0]]], dtype=torch.int32)
    with pytest.raises(ValueError):
        _Sparse.apply(torch.ones(2, 3), torch.ones(1, 3, 4), pairs,
                      torch.tensor([2]), 2, False)


@pytest.mark.parametrize('inverse', [False, True])
def test_sparse_pair_permutation_preserves_exact_update(inverse):
    torch.manual_seed(7)
    n = 257
    features = torch.randn(n, 7, requires_grad=True)
    filters = torch.randn(2, 7, 5, requires_grad=True)
    pairs = torch.stack([torch.stack([torch.arange(n), torch.randperm(n)]) for _ in range(2)])
    permuted = torch.stack([pair[:, torch.randperm(n)] for pair in pairs])
    counts = torch.tensor([n, n])
    incoming = torch.randn(n, 5)
    a = _Sparse.apply(features, filters, pairs, counts, n, inverse)
    b = _Sparse.apply(features, filters, permuted, counts, n, inverse)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    for first, second in zip(torch.autograd.grad(a, (features, filters), incoming),
                             torch.autograd.grad(b, (features, filters), incoming)):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_anchor_gather_duplicate_rows_and_empty_voxels():
    torch.manual_seed(43)
    x = torch.randn(13, 5, requires_grad=True)
    index = torch.randint(7, (57,))
    dy = torch.randn(57, 5)
    result = _AnchorGather.apply(x, index)
    torch.testing.assert_close(result, x[index], rtol=0, atol=0)
    grad = torch.autograd.grad(result, x, dy)[0]
    expected = torch.zeros_like(x).index_add_(0, index, dy)
    torch.testing.assert_close(grad, expected, rtol=1e-4, atol=1e-5)
    assert torch.equal(grad[7:], torch.zeros_like(grad[7:]))


@pytest.mark.parametrize('inverse', [False, True])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_packed_sparse_exact_reference(inverse, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('GPU is required for the fused sparse writes')
    torch.manual_seed(43)
    n = 257
    features = torch.randn(n, 7, device=device, requires_grad=True)
    weights = torch.randn(3, 7, 5, device=device, requires_grad=True)
    pairs = torch.stack([torch.stack([torch.randperm(n), torch.randperm(n)]) for _ in range(3)]).to(device)
    counts = torch.tensor([n, 0, n-7], device=device)
    # Exercise strided incoming gradients and zero-edge offsets.
    incoming = torch.randn(5, n, device=device).T
    reference = _SparseReference.apply(features, weights, pairs, counts, n, inverse)
    actual = _Sparse.apply(features, weights, pairs, counts, n, inverse)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for first, second in zip(torch.autograd.grad(actual, (features, weights), incoming),
                             torch.autograd.grad(reference, (features, weights), incoming)):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_pair_cache_reuses_only_unmodified_identity_and_bounds():
    pairs = torch.tensor([[[0, 1], [1, 0]]])
    counts = torch.tensor([2])
    cache = PairCache(max_bytes=32)
    first = cache.prepare(pairs, counts, 2, 2, False)
    assert cache.prepare(pairs, counts, 2, 2, False) is first
    assert cache.hits == 1
    pairs[0, 1] = torch.tensor([0, 1])
    second = cache.prepare(pairs, counts, 2, 2, False)
    assert second is not first
    assert second[1].tolist() == [[0, 1], [0, 1]]
    counts[0] = 1
    assert cache.prepare(pairs, counts, 2, 2, False)[0] == [1]
    with pytest.raises(ValueError, match='out of bounds'):
        cache.prepare(pairs, counts, 0, 2, False)
    other = pairs.clone()
    cache.prepare(other, counts, 2, 2, False)
    assert cache.bytes <= 32
    assert len(cache.entries) <= 2


def test_cached_sparse_backward_and_stale_object():
    cache = PairCache()
    pairs = torch.tensor([[[0, 1], [1, 0]]])
    counts = torch.tensor([2])
    plan = cache.prepare(pairs, counts, 2, 2, False)
    x = torch.randn(2, 3, requires_grad=True)
    w = torch.randn(1, 3, 4, requires_grad=True)
    expected = _SparseReference.apply(x, w, pairs, counts, 2, False)
    actual = _Sparse.apply(x, w, pairs, counts, 2, False, plan)
    for a, b in zip(torch.autograd.grad(actual.sum(), (x, w)),
                    torch.autograd.grad(expected.sum(), (x, w))):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    del pairs
    new_pairs = torch.tensor([[[0, 1], [0, 1]]])
    cache.prepare(new_pairs, counts, 2, 2, False)
    assert len(cache.entries) == 1


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_canonical_plan_checked_order_and_padding(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('GPU required for device integer plan')
    pairs = torch.tensor([[[3, 0, 2, -999], [1, 3, 0, -999]],
                          [[-999]*4, [-999]*4]], device=device)
    counts = torch.tensor([3, 0], device=device, dtype=torch.int32)
    for inverse in (False, True):
        for dtype in (torch.int32, torch.int64):
            value = pairs.to(dtype).transpose(1, 2).contiguous().transpose(1, 2)
            a = canonical_indices_reference(value, counts, 4, 4, inverse)
            b = canonical_indices(value, counts, 4, 4, inverse)
            assert a[0] == b[0] and a[2] == b[2]
            torch.testing.assert_close(a[1], b[1], rtol=0, atol=0)
    for axis, replacement in ((0, -1), (1, 4), (0, 0), (1, 3)):
        bad = pairs.clone()
        bad[0, axis, 0] = replacement
        with pytest.raises(ValueError):
            canonical_indices(bad, counts, 4, 4, False)
    assert canonical_indices(pairs, counts*0, 4, 4, False)[1].shape == (2, 0)
