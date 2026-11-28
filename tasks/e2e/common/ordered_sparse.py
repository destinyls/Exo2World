"""Task-local, bounded-memory sparse convolution without custom HIP GEMM/backward.

The native sparse index generator and public filter layout are unchanged. Each
kernel offset is a one-to-one map; validate that contract before indexed writes.
"""
import sys
import weakref
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
import torch
from torch.autograd.function import once_differentiable


def validate_pairs(pairs, counts, n_in, n_out, inverse):
    host = pairs.detach().cpu().numpy()
    sizes = counts.detach().cpu().tolist()
    if host.ndim != 3 or host.shape[1] != 2 or len(sizes) != host.shape[0]:
        raise ValueError('Invalid sparse pair layout')
    for k, count in enumerate(sizes):
        if count < 0 or count > host.shape[2]:
            raise ValueError('Invalid sparse pair count')
        for axis, bound in ((int(inverse), n_in), (1-int(inverse), n_out)):
            indices = host[k, axis, :count]
            if count and (indices.min() < 0 or indices.max() >= bound):
                raise ValueError('Sparse pair index out of bounds')
            if np.unique(indices).size != count:
                raise ValueError('Sparse kernel offset is not one-to-one')
    return sizes


class _SparseReference(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, filters, pairs, counts, n_out, inverse):
        if features.dtype != torch.float32 or filters.dtype != features.dtype:
            raise ValueError('Ordered sparse candidate is FP32 only')
        sizes = validate_pairs(pairs, counts, features.shape[0], n_out, inverse)
        # Native pair builders may enumerate the same edges in different
        # orders. Canonicalize the reduction axis used by the weight gradient.
        pairs = pairs.clone()
        for k, count in enumerate(sizes):
            if count:
                order = pairs[k, int(inverse), :count].argsort(stable=True)
                pairs[k, :, :count] = pairs[k, :, :count].index_select(1, order)
        result = features.new_zeros((n_out, filters.shape[-1]))
        ctx.save_for_backward(features, filters, pairs)
        ctx.sizes, ctx.inverse = sizes, inverse
        for k, count in enumerate(sizes):
            if count:
                ii = pairs[k, int(inverse), :count].long()
                oi = pairs[k, 1-int(inverse), :count].long()
                value = features.index_select(0, ii).mm(filters[k])
                result.index_copy_(0, oi, result.index_select(0, oi) + value)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        features, filters, pairs = ctx.saved_tensors
        din, dw = torch.zeros_like(features), torch.zeros_like(filters)
        for k, count in enumerate(ctx.sizes):
            if count:
                ii = pairs[k, int(ctx.inverse), :count].long()
                oi = pairs[k, 1-int(ctx.inverse), :count].long()
                g = grad.index_select(0, oi)
                din.index_copy_(0, ii, din.index_select(0, ii) + g.mm(filters[k].T))
                dw[k] = features.index_select(0, ii).T.mm(g)
        return din, dw, None, None, None, None


def canonical_indices_reference(pairs, counts, n_in, n_out, inverse):
    """Validate and pack active edges once, reusing the host validation copy."""
    host = pairs.detach().cpu().numpy()
    sizes = counts.detach().cpu().tolist()
    if host.ndim != 3 or host.shape[1] != 2 or len(sizes) != host.shape[0]:
        raise ValueError('Invalid sparse pair layout')
    packed, offsets = [], [0]
    for k, count in enumerate(sizes):
        if count < 0 or count > host.shape[2]:
            raise ValueError('Invalid sparse pair count')
        ii, oi = host[k, int(inverse), :count], host[k, 1-int(inverse), :count]
        if count:
            if ii.min() < 0 or ii.max() >= n_in or oi.min() < 0 or oi.max() >= n_out:
                raise ValueError('Sparse pair index out of bounds')
            order = ii.argsort(kind='stable')
            ii, oi = ii[order], oi[order]
            if np.any(ii[1:] == ii[:-1]) or np.unique(oi).size != count:
                raise ValueError('Sparse kernel offset is not one-to-one')
        packed.append(np.stack((ii, oi)))
        offsets.append(offsets[-1] + count)
    array = np.concatenate(packed, axis=1) if packed else np.empty((2, 0), dtype=np.int64)
    indices = torch.from_numpy(array.astype(np.int64, copy=False)).to(pairs.device)
    return sizes, indices, offsets


def canonical_indices(pairs, counts, n_in, n_out, inverse):
    # Cap temporary dense integer maps; unusually large grids keep the host path.
    map_bytes = pairs.shape[0] * (n_in + n_out + 2) * 4
    if not pairs.is_cuda or map_bytes > 512 * 1024**2:
        return canonical_indices_reference(pairs, counts, n_in, n_out, inverse)
    sizes = counts.detach().cpu().tolist()
    if pairs.ndim != 3 or pairs.shape[1] != 2 or len(sizes) != pairs.shape[0]:
        raise ValueError('Invalid sparse pair layout')
    if any(count < 0 or count > pairs.shape[2] for count in sizes):
        raise ValueError('Invalid sparse pair count')
    from .sparse_pair_plan import device_plan
    return device_plan(pairs, counts, sizes, n_in, n_out, inverse)


class PairCache:
    """Scope to one installation; never identify tensors by recycled pointers."""
    def __init__(self, max_bytes=256 * 1024**2, max_entries=8, host_plan=False):
        self.entries = OrderedDict()
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self.bytes = self.hits = self.misses = 0
        self.prepare_plan = canonical_indices_reference if host_plan else canonical_indices

    def prepare(self, pairs, counts, n_in, n_out, inverse):
        try:
            version = pairs._version, counts._version
        except RuntimeError:  # Inference tensors do not carry version counters.
            return self.prepare_plan(pairs, counts, n_in, n_out, inverse)
        key = id(pairs), id(counts), n_in, n_out, bool(inverse)
        for old_key, entry in list(self.entries.items()):
            if entry[0]() is None or entry[1]() is None:
                self.bytes -= entry[4]
                del self.entries[old_key]
        entry = self.entries.get(key)
        if entry is not None:
            if entry[0]() is pairs and entry[1]() is counts and entry[2] == version:
                self.entries.move_to_end(key)
                self.hits += 1
                if entry[5] is not None:
                    stream = torch.cuda.current_stream(pairs.device)
                    stream.wait_event(entry[5])
                    entry[3][1].record_stream(stream)
                return entry[3]
            self.bytes -= entry[4]
            del self.entries[key]
        self.misses += 1
        plan = self.prepare_plan(pairs, counts, n_in, n_out, inverse)
        size = plan[1].numel() * plan[1].element_size()
        if size > self.max_bytes or self.max_entries <= 0:
            return plan
        while self.entries and (self.bytes + size > self.max_bytes or len(self.entries) >= self.max_entries):
            self.bytes -= self.entries.popitem(last=False)[1][4]
        ready = None
        if pairs.is_cuda:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(pairs.device))
        self.entries[key] = weakref.ref(pairs), weakref.ref(counts), version, plan, size, ready
        self.bytes += size
        return plan


def _indexed_add(result, indices, values):
    if result.is_cuda:
        from .sparse_indexed_add import indexed_add
        indexed_add(result, indices, values)
    else:
        result.index_copy_(0, indices, result.index_select(0, indices) + values)


class _Sparse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, filters, pairs, counts, n_out, inverse, plan=None):
        if features.dtype != torch.float32 or filters.dtype != features.dtype:
            raise ValueError('Ordered sparse candidate is FP32 only')
        if plan is None:
            plan = canonical_indices(pairs, counts, len(features), n_out, inverse)
        sizes, indices, offsets = plan
        ctx.save_for_backward(features, filters, indices)
        ctx.sizes, ctx.offsets = sizes, offsets
        result = features.new_zeros((n_out, filters.shape[-1]))
        for k, count in enumerate(sizes):
            if count:
                ii, oi = indices[:, offsets[k]:offsets[k+1]].unbind(0)
                value = features.index_select(0, ii).mm(filters[k])
                _indexed_add(result, oi, value)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        features, filters, indices = ctx.saved_tensors
        din, dw = torch.zeros_like(features), torch.zeros_like(filters)
        for k, count in enumerate(ctx.sizes):
            if count:
                ii, oi = indices[:, ctx.offsets[k]:ctx.offsets[k+1]].unbind(0)
                g = grad.index_select(0, oi)
                _indexed_add(din, ii, g.mm(filters[k].T))
                dw[k] = features.index_select(0, ii).T.mm(g)
        return (din, dw, None, None, None, None, None)[:len(ctx.needs_input_grad)]


class _AnchorGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, indices):
        ctx.save_for_backward(indices)
        ctx.rows = features.shape[0]
        return features.index_select(0, indices)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        order = indices.argsort(stable=True)
        lengths = torch.bincount(indices, minlength=ctx.rows)
        return torch.segment_reduce(grad.index_select(0, order), 'sum', lengths=lengths), None


def check_gather(device):
    generator = torch.Generator(device=device).manual_seed(43)
    x = torch.randn(257, 128, device=device, generator=generator, requires_grad=True)
    index = torch.randint(257, (25600,), device=device, generator=generator)
    incoming = torch.randn(25600, 128, device=device, generator=generator)
    first = _AnchorGather.apply(x, index)
    torch.testing.assert_close(first, x[index], rtol=0, atol=0)
    grad = torch.autograd.grad(first, x, incoming)[0]
    repeated = torch.autograd.grad(_AnchorGather.apply(x, index), x, incoming)[0]
    torch.testing.assert_close(grad, repeated, rtol=0, atol=0)
    expected = torch.zeros_like(x, dtype=torch.float64).index_add_(0, index, incoming.double())
    torch.testing.assert_close(grad.double(), expected, rtol=1e-4, atol=1e-5)
    return dict(status='passed', forward_bitwise=True, repeated_backward_bitwise=True)


@contextmanager
def installed():
    import sparse_features
    import spconv.pytorch.ops as ops
    original = ops.indice_conv
    native_anchor_features = sparse_features.anchor_features
    settings = dict(reference=False, host_plan=False)
    cache = PairCache()
    host_cache = PairCache(host_plan=True)
    settings['cache'] = cache

    def anchor_features(features, output_indices, anchor_indices, spatial_shape):
        rows = torch.arange(len(features), dtype=torch.long, device=features.device)[:, None]
        indices = native_anchor_features(rows, output_indices, anchor_indices, spatial_shape).flatten()
        return _AnchorGather.apply(features, indices)

    def dispatch(features, filters, indice_pairs, indice_pair_num, num_activate_out,
                 inverse=False, subm=False, algo=None, timer=None, assume_unique_indices=False):
        weight = ops._maybe_to_indice_conv_layout(features, filters)
        if settings['reference']:
            return _SparseReference.apply(features, weight, indice_pairs, indice_pair_num,
                                          num_activate_out, inverse)
        selected_cache = host_cache if settings['host_plan'] else cache
        plan = selected_cache.prepare(indice_pairs, indice_pair_num, len(features), num_activate_out, inverse)
        return _Sparse.apply(features, weight, indice_pairs, indice_pair_num,
                             num_activate_out, inverse, plan)

    ops.indice_conv = dispatch
    sparse_features.anchor_features = anchor_features
    try:
        yield settings
    finally:
        ops.indice_conv = original
        sparse_features.anchor_features = native_anchor_features
        module = sys.modules.get('model.encoder.gaussian_encoder.spconv3d_module')
        if module is not None and getattr(module, 'anchor_features', None) is anchor_features:
            module.anchor_features = native_anchor_features
