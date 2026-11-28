"""Native camera/depth tensors and reversible semantic conventions."""

import numpy as np

from .grid import IGNORE


def free_last(labels):
    labels = np.asarray(labels)
    out = np.full(labels.shape, IGNORE, dtype=np.int64)
    out[labels == 0] = 16
    occupied = (labels >= 1) & (labels <= 16)
    out[occupied] = labels[occupied].astype(np.int64) - 1
    return out


def canonical_labels(labels):
    labels = np.asarray(labels)
    if not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, range(17)).all():
        raise ValueError("Unmapped free-last prediction")
    return np.where(labels == 16, 0, labels + 1).astype(np.uint8)


def depth_target(sensor):
    """Current LiDAR supervision only; never called on the inference path."""
    points = np.fromfile(sensor["lidar_path"], dtype=np.float32).reshape(-1, 5)[:, :3]
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Missing or invalid metric LiDAR depth target")
    points = np.column_stack((points, np.ones(len(points)))) @ sensor["native_lidar_to_reference"].T
    maps = []
    for projection in sensor["ego2img"][-1]:
        projected = points @ projection.T
        valid = projected[:, 2] > 0
        projected = projected[valid]
        uv = projected[:, :2] / projected[:, 2:3]
        valid = (uv[:, 0] >= 0) & (uv[:, 0] < 1280) & (uv[:, 1] >= 0) & (uv[:, 1] < 704)
        pixel = np.floor(uv[valid]).astype(int)
        depth = np.full((704, 1280), np.inf, dtype=np.float32)
        np.minimum.at(depth, (pixel[:, 1], pixel[:, 0]), projected[valid, 2])
        depth[~np.isfinite(depth)] = 0
        maps.append(depth)
    depth = np.asarray(maps)
    if not (depth > 0).any():
        raise ValueError("No projected depth supervision in any camera")
    return depth


def bev_inputs(sensor, device, *, stereo=False):
    import torch
    order = list(reversed(range(len(sensor["images"])))) if stereo else [-1]
    images = sensor["images"][order].copy()
    images -= np.asarray([123.675, 116.28, 103.53], dtype=np.float32)[None, None, :, None, None]
    images /= np.asarray([58.395, 57.12, 57.375], dtype=np.float32)[None, None, :, None, None]
    def tensor(a):
        return torch.from_numpy(np.asarray(a, dtype=np.float32)).unsqueeze(0).to(device)
    cams = sensor["camera_to_reference"][order]
    intrinsics = sensor["intrinsics"][order]
    if not stereo:
        return [tensor(images[0]), tensor(cams[0, :, :3, :3]), tensor(cams[0, :, :3, 3]),
                tensor(intrinsics[0, :, :3, :3]), tensor(np.tile(np.eye(3), (4, 1, 1))),
                tensor(np.zeros((4, 3))), tensor(np.eye(3))]
    poses = sensor["ego_to_global"][order]
    current_pose = sensor["ego_to_global"][-1]
    local_cams = np.linalg.inv(poses)[:, None] @ current_pose @ cams
    t = len(order)
    return [tensor(images.transpose(1, 0, 2, 3, 4).reshape(4 * t, 3, 704, 1280)),
            tensor(local_cams.reshape(t * 4, 4, 4)),
            tensor(np.repeat(poses[:, None], 4, axis=1).reshape(t * 4, 4, 4)),
            tensor(intrinsics.reshape(t * 4, 4, 4)), tensor(np.tile(np.eye(4), (t * 4, 1, 1))),
            tensor(np.eye(4))]


def streaming_metadata(sensor):
    import torch

    from .runtime import current_metadata
    metadata = current_metadata(sensor)
    # Independent anchors reset temporal state: zero relative motion, real yaw.
    pose = sensor["ego_to_global"][-1]
    can_bus = np.zeros(18, dtype=np.float32)
    can_bus[-2] = np.arctan2(pose[1, 0], pose[0, 0])
    metadata[0].update(sequence_group_idx=0, start_of_sequence=True, curr_to_prev_ego_rt=torch.eye(4),
                       index=0, scene_name=sensor["scene_token"],
                       ego2global=pose, can_bus=can_bus)
    return metadata
