"""Read the frozen planning infos without constructing a nuScenes/map singleton.

Coordinates in infos are already canonical. Never rotate boxes or calibrations a
second time. Pixel geometry follows the shared resize-and-bottom-crop recipe.
"""
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from pyquaternion import Quaternion

from .image_protocol import NATIVE, image_spec, runtime_protocol
from .protocol import CAMERAS, SPEC


def agent_future(row, keep, steps=6):
    trajectories = np.asarray(row['gt_agent_fut_trajs'])[keep]
    masks = np.asarray(row['gt_agent_fut_masks'])[keep]
    if trajectories.ndim != 3 or trajectories.shape[1:] != (12, 2) or masks.shape != trajectories.shape[:2]:
        raise ValueError('Expected twelve half-second agent targets')
    if not 1 <= steps <= 12:
        raise ValueError('Agent target horizon must be within six seconds')
    return np.concatenate((trajectories[:, :steps].reshape(len(trajectories), steps * 2), masks[:, :steps]), axis=-1)


def pose(row):
    def transform(prefix):
        result = np.eye(4)
        result[:3, :3] = Quaternion(row[prefix + "_rotation"]).rotation_matrix
        result[:3, 3] = row[prefix + "_translation"]
        return result
    return transform("ego2global") @ transform("lidar2ego")


def ego_motion_bus(row, previous=None):
    """BEVFormer-style CAN pose uses vehicle heading, not canonical LiDAR +X."""
    rotation = Quaternion(row['ego2global_rotation']).rotation_matrix
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    bus = np.zeros(18, dtype=np.float32)
    bus[3:7] = row['ego2global_rotation']
    bus[-2] = yaw % (2 * np.pi)
    if previous is not None:
        bus[:3] = np.asarray(row['ego2global_translation']) - previous['ego2global_translation']
        old_rotation = Quaternion(previous['ego2global_rotation']).rotation_matrix
        old_yaw = np.arctan2(old_rotation[1, 0], old_rotation[0, 0])
        bus[-1] = np.rad2deg(np.arctan2(np.sin(yaw - old_yaw), np.cos(yaw - old_yaw)))
    return bus


def image_geometry(protocol=None):
    protocol = runtime_protocol() if protocol is None else protocol
    image_spec(protocol)
    if protocol == NATIVE:
        return (1280, 704), (0, 0, 1280, 704), np.eye(4, dtype=np.float32)
    # Same deterministic evaluation geometry as ResizeCropFlipImage in the
    # existing E2E protocol: 1280x704 -> 704x387, bottom crop to 704x256.
    scale = 704 / 1280
    resized = (704, int(704 * scale))
    top = resized[1] - 256
    affine = np.eye(4, dtype=np.float32)
    affine[0, 0] = affine[1, 1] = scale
    affine[1, 2] = -top
    return resized, (0, top, 704, top + 256), affine


def scene_partitions(rows, world_size):
    """Greedy whole-sequence allocation; no padded/duplicated eval samples."""
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["scene_token"], []).append(index)
    partitions = [[] for _ in range(world_size)]
    for indices in groups.values():
        indices.sort(key=lambda i: rows[i]["timestamp"])
        rank = min(range(world_size), key=lambda r: (len(partitions[r]), r))
        partitions[rank].extend(indices)
    return partitions


class FourCameraData:
    def __init__(self, infos, image_protocol=None):
        self.image_protocol = runtime_protocol() if image_protocol is None else image_protocol
        self.image_wh = tuple(image_spec(self.image_protocol)["model_size"])
        self.path = Path(infos)
        with self.path.open("rb") as stream:
            data = pickle.load(stream)  # Trusted, project-generated infos only.
        if data["metadata"].get("coordinate_system") != SPEC["coordinates"]:
            raise ValueError("Infos must already use the frozen model coordinate frame")
        self.rows = data["infos"]
        self.lookup = {(r["scene_token"], int(r["timestamp"])): i for i, r in enumerate(self.rows)}
        if len(self.lookup) != len(self.rows):
            raise ValueError("Duplicate scene/timestamp in infos")

    def neighbor(self, index, offset, required=False):
        row = self.rows[index]
        found = self.lookup.get((row["scene_token"], int(row["timestamp"]) + offset * 500000))
        if found is None and required:
            raise ValueError("Required temporal target is absent; do not manufacture a future frame")
        return found

    def images(self, index):
        """Deterministic CPU decoding; safe to prepare ahead of device work."""
        import torch
        row = self.rows[index]
        if list(row["cams"]) != CAMERAS:
            raise ValueError("Camera order mismatch")
        resized, crop, _ = image_geometry(self.image_protocol)
        images = []
        for camera in row["cams"].values():
            path = camera["data_path"]
            with Image.open(path) as image:
                if image.size != (1280, 704):
                    raise ValueError(f"Unexpected source dimensions: {path}")
                rgb = image.convert("RGB")
                if self.image_protocol != NATIVE:
                    rgb = rgb.resize(resized, Image.Resampling.BILINEAR).crop(crop)
                pixels = np.array(rgb, dtype=np.float32)
            images.append(torch.from_numpy(((pixels - [123.675, 116.28, 103.53]) /
                                            [58.395, 57.12, 57.375]).astype(np.float32).transpose(2, 0, 1)))
        return torch.stack(images)

    def frame(self, index, previous=None, training=False):
        import torch
        row = self.rows[index]
        images = self.images(index)
        _, _, affine = image_geometry(self.image_protocol)
        projections, filenames, intrinsics, camera_to_lidar = [], [], [], []
        for camera in row["cams"].values():
            path = camera["data_path"]
            extrinsic = np.eye(4)
            extrinsic[:3, :3] = camera["sensor2lidar_rotation"]
            extrinsic[:3, 3] = camera["sensor2lidar_translation"]
            intrinsic = np.eye(4)
            intrinsic[:3, :3] = camera["cam_intrinsic"]
            projections.append((affine @ intrinsic @ np.linalg.inv(extrinsic)).astype(np.float32))
            filenames.append(path)
            intrinsics.append(intrinsic)
            camera_to_lidar.append(extrinsic)
        current_pose = pose(row)
        valid = previous is not None and self.neighbor(index, -1) == previous
        bus = ego_motion_bus(row, self.rows[previous] if valid else None)
        meta = dict(token=row["token"], sample_idx=row["token"], scene_token=row["scene_token"],
                    timestamp=row["timestamp"] / 1e6, can_bus=bus, prev_bev_exists=valid,
                    lidar2img=projections, img_shape=[(*self.image_wh[::-1], 3)] * 4,
                    pad_shape=[(*self.image_wh[::-1], 3)] * 4, ori_shape=[(704, 1280, 3)] * 4,
                    filename=filenames, lidar2global=current_pose,
                    ego_fut_cmd=torch.as_tensor(row["gt_ego_fut_cmd"], dtype=torch.float32).reshape(1, 1, 3))
        # Future trajectories are training labels, never prediction metadata.
        if training:
            meta.update(ego_fut_trajs=torch.as_tensor(row["gt_ego_fut_trajs"], dtype=torch.float32)[None],
                        ego_fut_masks=torch.as_tensor(row["gt_ego_fut_masks"], dtype=torch.float32)[None])
        return images, meta

    def window(self, index, history, training=False, future=False):
        indices = []
        for offset in range(-history, 1):
            item = self.neighbor(index, offset)
            if item is not None:
                indices.append(item)
        while len(indices) < history + 1:
            indices.insert(0, indices[0])
        if future:
            if not training:
                raise ValueError("Future RGB is forbidden at inference")
            indices.append(self.neighbor(index, 1, required=True))
        frames, metas = [], []
        for i, current in enumerate(indices):
            frame, meta = self.frame(current, indices[i - 1] if i else None, training)
            frames.append(frame)
            metas.append(meta)
        return frames, metas, indices

    def future_boxes(self, index):
        import torch
        current = pose(self.rows[index])
        result = []
        for offset in range(1, 7):
            future = self.rows[self.neighbor(index, offset, required=True)]
            boxes = np.array(future["gt_boxes"][future["valid_flag"]], copy=True)
            transform = np.linalg.inv(current) @ pose(future)
            boxes[:, :3] = boxes[:, :3] @ transform[:3, :3].T + transform[:3, 3]
            direction = np.stack([np.cos(boxes[:, 6]), np.sin(boxes[:, 6])], -1) @ transform[:2, :2].T
            boxes[:, 6] = np.arctan2(direction[:, 1], direction[:, 0])
            result.append([torch.as_tensor(boxes, dtype=torch.float32)])
        return result
