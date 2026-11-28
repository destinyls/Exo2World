"""Four-camera inputs, with current-anchor-only LiDAR auxiliary supervision."""

import numpy as np
import torch

from ..common.geometry import MODEL_FROM_NATIVE
from ..common.multiview_inputs import MultiViewAdapter
from ..common.schema import CAMERAS
from .geometry import height_calibration, project_supervision


class HeightAdapter(MultiViewAdapter):
    def image_frame_indices(self, sample):
        return [len(sample.frames) - 1] if self.current_only else range(len(sample.frames))

    def encode(self, sample, targets=None, *, current_only=False):
        if current_only and (self.model != "bevheight_plus" or targets is None):
            raise ValueError("Compact images are restricted to current-only ++ training")
        self.current_only = current_only
        batch = super().encode(sample, targets)
        cameras = np.asarray([meta["cam2lidar"] for meta in batch["metas"]])
        virtual, reference = zip(*(height_calibration(c) for c in cameras.reshape(-1, 4, 4)))
        batch.update(camera_to_reference=torch.tensor(cameras, dtype=torch.float32),
                     sensor2virtual=torch.tensor(np.asarray(virtual).reshape(*cameras.shape[:2], 4, 4)),
                     reference_heights=torch.tensor(np.asarray(reference).reshape(*cameras.shape[:2], 1)),
                     raw_intrinsics=torch.tensor(np.asarray([
                         [f.cameras[c]["intrinsic"] for c in CAMERAS] for f in sample.frames]), dtype=torch.float32))
        if targets is not None and self.model == "bevheight_plus":
            points = np.fromfile(sample.current.lidar_path, dtype=np.float32).reshape(-1, 5)[:, :3]
            if not len(points) or not np.isfinite(points).all():
                raise ValueError("Finite nonempty current-anchor LiDAR required for depth/height supervision")
            points = points @ MODEL_FROM_NATIVE.T
            maps = [project_supervision(points, matrix, np.asarray(sample.current.cameras[c]["intrinsic"]), self.geometry)
                    for c, matrix in zip(CAMERAS, cameras[-1])]
            if not any(mask.any() for _, _, mask in maps):
                raise ValueError("No projected current-anchor depth/height targets")
            for key, values in zip(("gt_depth", "gt_height", "height_valid"), zip(*maps)):
                batch[key] = torch.from_numpy(np.stack(values))[None]
        return batch


def native_inputs(batch):
    order = list(reversed(range(len(batch["metas"]))))
    images = batch["images"]
    if images.shape[1] == 1 and len(order) > 1:
        # Expansion happens on the device; inactive history is never decoded/uploaded.
        images = images.expand(-1, len(order), -1, -1, -1, -1)
    if images.shape[1] != len(order):
        raise ValueError("Image/calibration frame count mismatch")
    images = images[:, order].transpose(1, 2).flatten(1, 2).contiguous()
    cameras = batch["camera_to_reference"][order][None].flatten(1, 2)
    intrinsics = batch["raw_intrinsics"][order][None].flatten(1, 2)
    scale = batch["metas"][-1]["scale_factor"]
    post_rot = torch.diag(images.new_tensor([float(scale[0]), float(scale[1]), 1.]))[None, None].expand(
        1, cameras.shape[1], 3, 3)
    post_trans = images.new_zeros(1, cameras.shape[1], 3)
    return (images, cameras[..., :3, :3], cameras[..., :3, 3], intrinsics, post_rot, post_trans,
            batch["sensor2virtual"][order][None].flatten(1, 2),
            batch["reference_heights"][order][None].flatten(1, 2),
            torch.eye(3, device=images.device, dtype=images.dtype)[None])
