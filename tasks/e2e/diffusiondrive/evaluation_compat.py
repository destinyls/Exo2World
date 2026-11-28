"""Preserve MMCV DataContainer scatter with the installed PyTorch DDP forward."""
import torch
from packaging.version import Version


def scatter_forward(native_forward):
    def forward(self, *inputs, **kwargs):
        if self.device_ids:
            inputs, kwargs = self.to_kwargs(inputs, kwargs, self.device_ids[0])
            inputs, kwargs = inputs[0], kwargs[0]
        return native_forward(self, *inputs, **kwargs)
    return forward


def install():
    if Version(torch.__version__.split('+')[0]) < Version('2.1'):
        return
    from mmcv.parallel import MMDistributedDataParallel
    from torch.nn.parallel import DistributedDataParallel
    from torch_compat import install as install_stream_bridge
    install_stream_bridge()
    MMDistributedDataParallel._run_ddp_forward = scatter_forward(
        DistributedDataParallel._run_ddp_forward)
