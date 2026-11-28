"""Bounded sparse-convolution candidate check against the dense 3D formula."""
import json
import os

os.environ['SPCONV_ALLOW_INEXACT_FUSED_FP32'] = '0'
os.environ['SPCONV_USE_EXPLICIT_BWD'] = '1'

import torch
import torch.nn.functional as F


def check(device):
    import spconv.pytorch as spconv
    import spconv.pytorch.ops as ops
    if ops._ALLOW_INEXACT_FUSED_FP32:
        raise RuntimeError('Candidate must not use the inexact FP32 route')
    generator = torch.Generator(device=device).manual_seed(43)
    coordinates = torch.cartesian_prod(torch.arange(3), torch.arange(3), torch.arange(3)).to(device)
    indices = torch.cat([torch.zeros((27, 1), device=device), coordinates], dim=1).int()
    features = torch.randn((27, 4), generator=generator, device=device, requires_grad=True)
    conv = spconv.SubMConv3d(4, 8, 3, padding=1, bias=False).to(device)
    if conv.weight.shape != (8, 3, 3, 3, 4):
        raise ValueError('Unexpected public sparse filter layout')
    with torch.no_grad():
        conv.weight.copy_(torch.randn(conv.weight.shape, generator=generator, device=device)*.1)
    sparse = spconv.SparseConvTensor(features, indices, [3, 3, 3], 1)
    actual = conv(sparse)
    torch.testing.assert_close(actual.indices, indices, rtol=0, atol=0)
    dense = features.reshape(3, 3, 3, 4).permute(3, 0, 1, 2)[None]
    weight = conv.weight.permute(0, 4, 1, 2, 3)
    expected = F.conv3d(dense, weight, padding=1)[0].permute(1, 2, 3, 0).reshape(27, 8)
    torch.testing.assert_close(actual.features, expected, rtol=1e-4, atol=1e-5)
    incoming = torch.randn((27, 8), generator=generator, device=device)
    a = torch.autograd.grad(actual.features, (features, conv.weight), incoming)
    b = torch.autograd.grad(expected, (features, conv.weight), incoming)
    for first, second in zip(a, b):
        torch.testing.assert_close(first, second, rtol=1e-4, atol=1e-5)
    again = conv(spconv.SparseConvTensor(features, indices, [3, 3, 3], 1))
    repeated = torch.autograd.grad(again.features, (features, conv.weight), incoming)
    for first, second in zip(a, repeated):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    return dict(status='passed', output_max_error=float((actual.features-expected).abs().max()),
                gradient_max_errors=[float((x-y).abs().max()) for x, y in zip(a, b)],
                gradient_repeat_bitwise=True, inexact_fp32=False)


if __name__ == '__main__':
    rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(rank)
    print(json.dumps(dict(rank=rank, **check(torch.device('cuda', rank)))), flush=True)
