"""Two fixed reduction levels, retaining FP32 throughout the matching dot."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partials(A, B, P, K: tl.constexpr, M: tl.constexpr, T: tl.constexpr,
              A0: tl.constexpr, A1: tl.constexpr, B0: tl.constexpr, B1: tl.constexpr,
              BLOCK: tl.constexpr):
    q, m, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    k = tile * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + q * A0 + k * A1, k < K, other=0.)
    b = tl.load(B + m * B0 + k * B1, k < K, other=0.)
    value = tl.sum(a * b, axis=0)
    tl.store(P + (q * M + m) * T + tile, value)


@triton.jit
def _finish(P, Output, T: tl.constexpr, BLOCK: tl.constexpr):
    pair = tl.program_id(0)
    tile = tl.arange(0, BLOCK)
    value = tl.load(P + pair * T + tile, tile < T, other=0.)
    tl.store(Output + pair, tl.sum(value, axis=0))


def launch(left, right):
    q, k = left.shape
    m = right.shape[0]
    block = 4096
    tiles = triton.cdiv(k, block)
    partials = torch.empty((q, m, tiles), device=left.device, dtype=torch.float32)
    output = torch.empty((q, m), device=left.device, dtype=torch.float32)
    _partials[(q, m, tiles)](left, right, partials, k, m, tiles, *left.stride(), *right.stride(),
                            block, num_warps=4, enable_fp_fusion=False)
    _finish[(q * m,)](partials, output, tiles, triton.next_power_of_2(tiles),
                      num_warps=4, enable_fp_fusion=False)
    return output
