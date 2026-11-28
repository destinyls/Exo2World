"""One-to-one sparse writes: one FP32 addition, no atomics or reduction change."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['rows'])
def _add(output, indices, values, rows, channels: tl.constexpr,
         os0: tl.constexpr, os1: tl.constexpr, vs0: tl.constexpr,
         vs1: tl.constexpr, block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    row, channel = offset // channels, offset % channels
    mask = row < rows
    target = tl.load(indices + row, mask, other=0)
    address = output + target * os0 + channel * os1
    previous = tl.load(address, mask, other=0)
    value = tl.load(values + row * vs0 + channel * vs1, mask, other=0)
    tl.store(address, previous + value, mask)


def indexed_add(output, indices, values):
    """Caller must validate unique, in-range row indices before this launch."""
    rows, channels = values.shape
    if rows and channels:
        _add[(triton.cdiv(rows * channels, 256),)](
            output, indices, values, rows, channels, *output.stride(),
            *values.stride(), 256, enable_fp_fusion=False)
