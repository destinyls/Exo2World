"""Coalesced loads, but no reassociation of the reference FP32 accumulation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mask_dot(Transposed, Indices, Output, Q: tl.constexpr, M: tl.constexpr,
              TARGET: tl.constexpr, N: tl.constexpr, BLOCK_Q: tl.constexpr):
    q = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    acc = tl.full((BLOCK_Q,), 0., tl.float32)
    for offset in range(N):
        index = tl.load(Indices + offset)
        value = tl.load(Transposed + index * Q + q, q < Q, other=0.)
        acc = acc + value
    tl.store(Output + q * M + TARGET, acc, q < Q)


@triton.jit
def _mask_dot_blocked(Transposed, Indices, Output, Q: tl.constexpr, M: tl.constexpr,
                     TARGET: tl.constexpr, N: tl.constexpr, BLOCK_Q: tl.constexpr,
                     BLOCK_K: tl.constexpr):
    q = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    kk = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_Q,), 0., tl.float32)
    for start in range(0, N, BLOCK_K):
        index = tl.load(Indices + start + kk, start + kk < N, other=0)
        values = tl.load(Transposed + index[:, None] * Q + q[None, :],
                         (start + kk[:, None] < N) & (q[None, :] < Q), other=0.)
        # Prefetch a tile, but add each selected row in the original order.
        for offset in tl.static_range(BLOCK_K):
            selected = tl.where(kk[:, None] == offset, values, 0.)
            acc = acc + tl.sum(selected, axis=0)
    tl.store(Output + q * M + TARGET, acc, q < Q)


def launch(left, right, *, blocked=False):
    q, _ = left.shape
    m = right.shape[0]
    transposed = left.T.contiguous()
    output = torch.empty((q, m), device=left.device, dtype=torch.float32)
    for target in range(m):
        # nonzero emits increasing voxel indices. Skipping +0 preserves finite sums.
        indices = torch.nonzero(right[target], as_tuple=True)[0]
        kernel = _mask_dot_blocked if blocked else _mask_dot
        arguments = [transposed, indices, output, q, m, target, indices.numel(), 32]
        if blocked:
            arguments.append(32)
        kernel[(triton.cdiv(q, 32),)](*arguments, num_warps=4, enable_fp_fusion=False)
    return output
