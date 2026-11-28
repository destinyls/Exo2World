"""Integer-only, checked canonical sparse pairs on the accelerator."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['NI', 'NO', 'S0', 'S1'])
def _build(pairs, counts, forward, reverse, errors,
           NI, NO, INVERSE: tl.constexpr,
           S0, S1, S2: tl.constexpr,
           BLOCK: tl.constexpr):
    k = tl.program_id(0)
    edge = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(counts + k)
    if tl.program_id(1) * BLOCK < count:
        active = edge < count
        ii = tl.load(pairs + k*S0 + INVERSE*S1 + edge*S2, active, other=-1)
        oi = tl.load(pairs + k*S0 + (1-INVERSE)*S1 + edge*S2, active, other=-1)
        valid = active & (ii >= 0) & (ii < NI) & (oi >= 0) & (oi < NO)
        invalid = tl.sum((active & ~valid).to(tl.int32), 0) > 0
        tl.atomic_or(errors, 1, mask=invalid, sem='relaxed')
        # Integer exchange detects duplicate rows without FP atomics. Mask all
        # inactive/invalid lanes, including padded entries in the native table.
        old_i = tl.atomic_xchg(forward + k*(NI+1) + tl.where(valid, ii, NI),
                               oi.to(tl.int32), mask=valid, sem='relaxed')
        old_o = tl.atomic_xchg(reverse + k*(NO+1) + tl.where(valid, oi, NO),
                               ii.to(tl.int32), mask=valid, sem='relaxed')
        duplicate = tl.sum((valid & ((old_i != -1) | (old_o != -1))).to(tl.int32), 0) > 0
        tl.atomic_or(errors, 2, mask=duplicate, sem='relaxed')


@triton.jit(do_not_specialize=['edges', 'NI'])
def _pack(coordinates, forward, output, edges, NI, BLOCK: tl.constexpr):
    edge = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    k = tl.load(coordinates + 2*edge, edge < edges, other=0)
    ii = tl.load(coordinates + 2*edge+1, edge < edges, other=0)
    oi = tl.load(forward + k*(NI+1) + ii, edge < edges, other=0)
    tl.store(output + edge, ii, edge < edges)
    tl.store(output + edges + edge, oi, edge < edges)


def device_plan(pairs, counts, sizes, n_in, n_out, inverse):
    if pairs.dtype not in (torch.int32, torch.int64) or counts.dtype not in (torch.int32, torch.int64):
        raise ValueError('Sparse pairs and counts must be integer tensors')
    offsets = [0]
    for count in sizes:
        offsets.append(offsets[-1] + count)
    edges = offsets[-1]
    if edges == 0:
        return sizes, torch.empty((2, 0), device=pairs.device, dtype=torch.int64), offsets
    forward = torch.full((len(sizes), n_in+1), -1, device=pairs.device, dtype=torch.int32)
    reverse = torch.full((len(sizes), n_out+1), -1, device=pairs.device, dtype=torch.int32)
    errors = torch.zeros((), device=pairs.device, dtype=torch.int32)
    _build[(len(sizes), triton.cdiv(max(sizes), 256))](
        pairs, counts.contiguous(), forward, reverse, errors, n_in, n_out, int(inverse),
        *pairs.stride(), 256, num_warps=4)
    error = errors.item()
    if error & 1:
        raise ValueError('Sparse pair index out of bounds')
    if error & 2:
        raise ValueError('Sparse kernel offset is not one-to-one')
    del reverse
    # nonzero is lexicographic: offset first, then input row, exactly as the
    # host stable sort for a checked one-to-one offset. No FP arithmetic here.
    coordinates = (forward[:, :n_in] >= 0).nonzero().contiguous()
    if coordinates.shape[0] != edges:
        raise ValueError('Sparse pair count changed during canonicalization')
    indices = torch.empty((2, edges), device=pairs.device, dtype=torch.int64)
    _pack[(triton.cdiv(edges, 256),)](coordinates, forward, indices, edges, n_in, 256)
    return sizes, indices, offsets
