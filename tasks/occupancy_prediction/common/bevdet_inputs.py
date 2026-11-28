"""Seven-tensor BEVDet inputs, distinct from the older LSS tuple."""

import numpy as np


def bevdet_inputs(sensor, device, *, temporal=False):
    import torch

    order = list(reversed(range(len(sensor["images"])))) if temporal else [-1]
    images = sensor["images"][order].copy()
    images -= np.array([123.675, 116.28, 103.53], dtype=np.float32)[None, None, :, None, None]
    images /= np.array([58.395, 57.12, 57.375], dtype=np.float32)[None, None, :, None, None]
    poses = sensor["ego_to_global"][order]
    cameras = (np.linalg.inv(poses)[:, None] @ sensor["ego_to_global"][-1]
               @ sensor["camera_to_reference"][order])
    count = len(order) * 4
    arrays = [images.transpose(1, 0, 2, 3, 4).reshape(count, 3, 704, 1280),
              cameras.reshape(count, 4, 4),
              np.repeat(poses[:, None], 4, axis=1).reshape(count, 4, 4),
              sensor["intrinsics"][order, :, :3, :3].reshape(count, 3, 3),
              np.tile(np.eye(3), (count, 1, 1)), np.zeros((count, 3)), np.eye(3)]
    return [torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)[None]
            for a in arrays]
