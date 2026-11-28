"""Process-local bridge for MMCV 1.x scatter on modern PyTorch."""
from functools import wraps

import torch
from packaging.version import Version


def device_stream_bridge(original):
    @wraps(original)
    def get_stream(device):
        if isinstance(device, int):
            device = torch.device('cpu') if device == -1 else torch.device('cuda', device)
        return original(device)
    get_stream._geniedrive_device_bridge = True
    return get_stream


def install():
    if Version(torch.__version__.split('+')[0]) < Version('2.1'):
        return
    from mmcv.parallel import _functions
    if not getattr(_functions._get_stream, '_geniedrive_device_bridge', False):
        _functions._get_stream = device_stream_bridge(_functions._get_stream)
