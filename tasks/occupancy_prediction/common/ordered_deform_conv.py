"""Scoped DCNv1 input VJP diagnosis; native forward, offset and weight VJPs stay intact."""

from contextlib import contextmanager

import torch


def columns_and_grid(image, offset, incoming, weight, *, kW, kH, dW, dH, padW, padH,
                     dilationW, dilationH, group, deformable_group, im2col_step):
    batch, channels, height, width = image.shape
    _, outputs, ho, wo = incoming.shape
    kernels = kH * kW
    if (channels % group or outputs % group or channels % deformable_group
            or offset.shape != (batch, 2 * kernels * deformable_group, ho, wo)
            or weight.shape != (outputs, channels // group, kH, kW)):
        raise ValueError("Unsupported DCNv1 layout")
    w = weight.reshape(group, outputs // group, channels // group * kernels)
    dy = incoming.reshape(batch, group, outputs // group, ho * wo)
    columns = torch.matmul(w.transpose(-1, -2)[None], dy)
    columns = columns.reshape(batch, channels, kernels, ho, wo)
    columns = columns.reshape(batch, deformable_group, channels // deformable_group, kernels * ho, wo)
    columns = columns.reshape(batch * deformable_group, channels // deformable_group, kernels * ho, wo)
    off = offset.reshape(batch, deformable_group, kernels, 2, ho, wo)
    ky, kx = torch.meshgrid(torch.arange(kH, device=offset.device),
                           torch.arange(kW, device=offset.device), indexing="ij")
    y = (torch.arange(ho, device=offset.device) * dH - padH)[None, None, None, :, None]
    x = (torch.arange(wo, device=offset.device) * dW - padW)[None, None, None, None, :]
    y = y + (ky.flatten() * dilationH)[None, None, :, None, None] + off[:, :, :, 0]
    x = x + (kx.flatten() * dilationW)[None, None, :, None, None] + off[:, :, :, 1]
    grid = torch.stack((x, y), -1).reshape(batch * deformable_group, kernels * ho, wo, 2)
    shape = (batch * deformable_group, channels // deformable_group, height, width)
    return columns, grid, shape


def input_gradient(image, offset, incoming, weight, **kwargs):
    from .fused_resampling import input_gradient as sample_vjp

    if image.device.type != "cuda" or image.dtype != torch.float32:
        raise ValueError("Ordered DCN diagnosis requires accelerator FP32")
    columns, grid, shape = columns_and_grid(image, offset, incoming, weight, **kwargs)
    return sample_vjp(columns, grid, shape, "zeros", False, unit_coordinates=2).reshape_as(image)


@contextmanager
def deform_input_diagnosis(enabled=False):
    if not enabled:
        yield
        return
    from mmcv import _ext

    native = _ext.deform_conv_backward_input

    def backward(image, offset, incoming, grad_image, grad_offset, weight, columns, **kwargs):
        native(image, offset, incoming, grad_image, grad_offset, weight, columns, **kwargs)
        grad_image.copy_(input_gradient(image, offset, incoming, weight, **kwargs))

    _ext.deform_conv_backward_input = backward
    try:
        yield
    finally:
        _ext.deform_conv_backward_input = native
