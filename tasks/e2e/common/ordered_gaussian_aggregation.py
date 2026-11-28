"""Native GaussianAD aggregation forward with bounded, ordered derivatives."""
import importlib
from contextlib import contextmanager

import torch
from torch.autograd.function import once_differentiable

from .ordered_grid import grid_sample


def level_output(feature, locations, weights):
    batch, channels = feature.shape[:2]
    groups = weights.shape[-1]
    valid = ((locations > 0) & (locations < 1)).all(-1)
    sampled = grid_sample(feature, (2*locations-1).unsqueeze(2), align_corners=False)
    sampled = sampled.squeeze(-1).transpose(1, 2).reshape(batch, -1, groups, channels//groups)
    return (sampled * weights[..., None] * valid[..., None, None]).flatten(-2)


def reference_derivatives(value, shapes, starts, locations, weights, incoming, chunk=32768):
    batch, cameras, _, channels = value.shape
    dv, dl, dw = torch.zeros_like(value), torch.zeros_like(locations), torch.zeros_like(weights)
    for camera in range(cameras):
        for level, ((height, width), start) in enumerate(zip(shapes.tolist(), starts.tolist())):
            feature = value[:, camera, start:start+height*width].transpose(1, 2).reshape(batch, channels, height, width)
            for offset in range(0, locations.shape[1], chunk):
                end = offset + chunk
                with torch.enable_grad():
                    x = feature.detach().requires_grad_()
                    loc = locations[:, offset:end, camera].detach().requires_grad_()
                    w = weights[:, offset:end, camera, level].detach().requires_grad_()
                    output = level_output(x, loc, w)
                    gx, gl, gw = torch.autograd.grad(output, (x, loc, w), incoming[:, offset:end])
                dv[:, camera, start:start+height*width] += gx.flatten(2).transpose(1, 2)
                dl[:, offset:end, camera] += gl
                dw[:, offset:end, camera, level] = gw
    return dv, dl, dw


def compact_reference_derivatives(value, shapes, starts, locations, weights, incoming, chunk=32768):
    return _compact_derivatives(value, shapes, starts, locations, weights, incoming, chunk, fused=False)


def derivatives(value, shapes, starts, locations, weights, incoming, chunk=32768):
    return _compact_derivatives(value, shapes, starts, locations, weights, incoming, chunk,
                                fused=value.is_cuda and value.dtype == torch.float32)


def _compact_derivatives(value, shapes, starts, locations, weights, incoming, chunk, fused):
    """Compact masked points without changing chunk or valid contribution order.

    Outside-camera points have zero derivatives for all three inputs. Keeping
    them in the grid backward creates huge zero-valued edge-pixel segments.
    Stable compaction avoids those segments; it does not prune visible anchors.
    """
    if chunk <= 0 or not torch.isfinite(locations).all():
        raise ValueError('Positive chunk and finite sampling locations required')
    batch, cameras, _, channels = value.shape
    levels = list(zip(shapes.tolist(), starts.tolist()))
    dv, dl, dw = torch.zeros_like(value), torch.zeros_like(locations), torch.zeros_like(weights)
    for camera in range(cameras):
        valid = ((locations[:, :, camera] > 0) & (locations[:, :, camera] < 1)).all(-1)
        for offset in range(0, locations.shape[1], chunk):
            for b in range(batch):
                # nonzero preserves the original query order, including repeats.
                selected = valid[b, offset:offset+chunk].nonzero().flatten() + offset
                if selected.numel() == 0:
                    continue
                loc_value = locations[b:b+1, selected, camera]
                grad_value = incoming[b:b+1, selected]
                for level, ((height, width), start) in enumerate(levels):
                    feature = value[b:b+1, camera, start:start+height*width]
                    x = feature.transpose(1, 2).reshape(1, channels, height, width)
                    w = weights[b:b+1, selected, camera, level]
                    if fused:
                        from .gaussian_level_vjp import level_vjp
                        gx, gl, gw = level_vjp(x, loc_value, w, grad_value)
                    else:
                        with torch.enable_grad():
                            x = x.detach().requires_grad_()
                            loc = loc_value.detach().requires_grad_()
                            w = w.detach().requires_grad_()
                            output = level_output(x, loc, w)
                            gx, gl, gw = torch.autograd.grad(output, (x, loc, w), grad_value)
                    dv[b:b+1, camera, start:start+height*width] += gx.flatten(2).transpose(1, 2)
                    dl[b, :, camera].index_copy_(0, selected, dl[b, selected, camera] + gl[0])
                    dw[b, :, camera, level].index_copy_(0, selected, gw[0])
    return dv, dl, dw


@once_differentiable
def backward(ctx, incoming):
    value, shapes, starts, locations, weights = ctx.saved_tensors
    if value.dtype != torch.float32:
        raise ValueError('Ordered Gaussian aggregation requires native FP32')
    dv, dl, dw = derivatives(value, shapes, starts, locations, weights, incoming)
    return dv, None, None, dl, dw


@contextmanager
def installed(device):
    module = importlib.import_module('model.encoder.gaussian_encoder.ops.deformable_aggregation')
    function = module.DeformableAggregationFunction
    original = function.backward
    generator = torch.Generator(device=device).manual_seed(43)
    shapes = torch.tensor([[5, 7], [3, 4]], device=device)
    starts = torch.tensor([0, 35], device=device)
    value = torch.randn(2, 3, 47, 16, device=device, generator=generator, requires_grad=True)
    locations = (torch.rand(2, 19, 3, 2, device=device, generator=generator)*1.4-.2).requires_grad_()
    weights = torch.rand(2, 19, 3, 2, 4, device=device, generator=generator, requires_grad=True)
    incoming = torch.randn(2, 19, 16, device=device, generator=generator)
    expected = function.apply(value, shapes, starts, locations, weights)
    native = torch.autograd.grad(expected, (value, locations, weights), incoming)
    function.backward = staticmethod(backward)
    try:
        actual = function.apply(value, shapes, starts, locations, weights)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        corrected = torch.autograd.grad(actual, (value, locations, weights), incoming)
        repeated = torch.autograd.grad(function.apply(value, shapes, starts, locations, weights),
                                       (value, locations, weights), incoming)
        for a, b, c in zip(corrected, native, repeated):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(a, c, rtol=0, atol=0)
        yield
    finally:
        function.backward = staticmethod(original)
