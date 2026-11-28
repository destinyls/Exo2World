"""Process-local HCU backend compatibility; shared framework files stay read-only."""
import importlib
from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint


def enable_mmcv_logging():
    utils = importlib.import_module('mmcv.utils')
    if not hasattr(utils, 'print_log'):
        utils.print_log = importlib.import_module('mmengine.logging').print_log


def non_reentrant_checkpoint(function, *args, **kwargs):
    kwargs['use_reentrant'] = False
    return checkpoint(function, *args, **kwargs)


def enable_ddp_checkpoint():
    # Scope the compatibility change to this process's native ResNet module;
    # do not mutate torch.utils.checkpoint or the shared environment on disk.
    module = importlib.import_module('mmseg.models.backbones.resnet')
    module.cp = SimpleNamespace(checkpoint=non_reentrant_checkpoint)


def torchvision_dcn(input, offset, mask, weight, bias=None, stride=1, padding=0,
                    dilation=1, groups=1, deform_groups=1):
    from torchvision.ops import deform_conv2d
    kernel = weight.shape[-2] * weight.shape[-1]
    if input.shape[1] != weight.shape[1] * groups or offset.shape[1] != 2 * kernel * deform_groups:
        raise ValueError('DCNv2 convolution/deformable groups mismatch')
    return deform_conv2d(input, offset, weight, bias, stride, padding, dilation, mask)


def enable_hcu_dcn():
    if torch.version.hip:
        module = importlib.import_module('mmcv.ops.modulated_deform_conv')
        module.modulated_deform_conv2d = torchvision_dcn


def check_dcn():
    torch.manual_seed(0)
    cpu = [torch.randn(1, 4, 8, 8), torch.randn(1, 18, 8, 8) * .1,
           torch.rand(1, 9, 8, 8), torch.randn(4, 4, 3, 3)]
    cpu = [x.requires_grad_() for x in cpu]
    gpu = [x.detach().cuda().requires_grad_() for x in cpu]
    expected = torchvision_dcn(*cpu, padding=1)
    actual = torchvision_dcn(*gpu, padding=1)
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=1e-4)
    expected.square().mean().backward()
    actual.square().mean().backward()
    errors = []
    for first, second in zip(cpu, gpu):
        torch.testing.assert_close(second.grad.cpu(), first.grad, atol=1e-4, rtol=1e-3)
        errors.append(float((second.grad.cpu() - first.grad).abs().max()))
    return dict(status='passed', backend='torchvision native DCNv2',
                nonzero_offset=True, output_max_error=float((actual.cpu() - expected).abs().max()),
                input_offset_mask_weight_gradient_errors=errors)


def voxelize(module, points):
    # The provided HCU MMCV hard-voxelizer launches a 512-thread kernel compiled
    # with a 256-thread bound. Use its genuine CPU implementation for this
    # already-nondifferentiable preprocessing, not a fabricated sparse tensor.
    if torch.version.hip and points.is_cuda:
        return tuple(value.to(points.device) for value in module(points.cpu()))
    return module(points)


def check_voxelization():
    from mmcv.ops import Voxelization
    module = Voxelization([1., 1., 1.], [0., 0., 0., 2., 2., 2.], 2, 10)
    points = torch.tensor([[.1, .1, .1, 1.], [.2, .2, .2, 2.],
                           [1.1, .1, .1, 3.], [-.1, 0., 0., 4.]], device='cuda')
    voxels, coordinates, counts = voxelize(module, points)
    torch.testing.assert_close(coordinates.cpu(), torch.tensor([[0, 0, 0], [0, 0, 1]], dtype=coordinates.dtype))
    torch.testing.assert_close(counts.cpu(), torch.tensor([2, 1], dtype=counts.dtype))
    torch.testing.assert_close(voxels[0], points[:2])
    torch.testing.assert_close(voxels[1, 0], points[2])
    return dict(status='passed', backend='MMCV native CPU hard voxelization on HCU',
                voxels=2, points_per_voxel=[2, 1], excluded_out_of_range=1)
