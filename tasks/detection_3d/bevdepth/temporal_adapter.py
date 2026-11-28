"""Opt-in BEVDepth tensorization of the shared temporal detection contract."""

import cv2
import numpy as np
import torch

from tasks.detection_3d.common.geometry import MODEL_FROM_NATIVE, camera_in_reference
from tasks.detection_3d.common.image_geometry import ImageGeometry
from tasks.detection_3d.common.schema import CAMERAS, check_sample
from tasks.detection_3d.common.targets import target_arrays

from .geometry import camera_matrices, project_depth


def temporal_head_channels(num_frames):
    if type(num_frames) is not int or num_frames < 1:
        raise ValueError("num_frames must be a positive integer")
    return 80 * num_frames


class BEVDepthAdapter:
    """Current first; all camera geometry is expressed in the current model LiDAR."""

    def __init__(self, num_frames=3, *, missing_velocity="error", geometry=None):
        temporal_head_channels(num_frames)
        self.num_frames = num_frames
        self.missing_velocity = missing_velocity
        self.geometry = geometry or ImageGeometry()

    def encode(self, sample, targets=None):
        check_sample(sample, targets)
        if len(sample.frames) != self.num_frames:
            raise ValueError("Temporal data/head channel mismatch")
        # BaseLSSFPN computes depth loss only for sweep zero; history uses no_grad.
        order = [len(sample.frames) - 1, *range(len(sample.frames) - 1)]
        images, sensors, intrinsics, augmentations = [], [], [], []
        for index in order:
            frame = sample.frames[index]
            frame_images, frame_sensors, frame_intrinsics, frame_augmentations = [], [], [], []
            for name in CAMERAS:
                camera = camera_in_reference(frame.cameras[name], sample.current)
                image = cv2.imread(camera["data_path"])
                if image is None or image.shape != (704, 1280, 3):
                    raise ValueError(f"Expected 1280x704 source RGB: {camera['data_path']}")
                if self.geometry.resize_wh != self.geometry.source_wh:
                    image = cv2.resize(image, self.geometry.resize_wh)
                image = image.astype(np.float32)[:, :, ::-1].copy()
                image = (image - np.array([123.675, 116.28, 103.53], dtype=np.float32)) / np.array(
                    [58.395, 57.12, 57.375], dtype=np.float32)
                width, height = self.geometry.resize_wh
                pad_width, pad_height = self.geometry.pad_wh
                image = np.pad(image, ((0, pad_height - height), (0, pad_width - width), (0, 0))).transpose(2, 0, 1)
                frame_images.append(image)
                sensor, intrinsic, augmentation = camera_matrices(camera, geometry=self.geometry)
                frame_sensors.append(sensor)
                frame_intrinsics.append(intrinsic)
                frame_augmentations.append(augmentation)
            images.append(frame_images)
            sensors.append(frame_sensors)
            intrinsics.append(frame_intrinsics)
            augmentations.append(frame_augmentations)
        mats = {name: torch.from_numpy(np.asarray(values, dtype=np.float32))[None]
                for name, values in (("sensor2ego_mats", sensors), ("intrin_mats", intrinsics),
                                     ("ida_mats", augmentations))}
        mats["bda_mat"] = torch.eye(4)[None]
        result = dict(images=torch.from_numpy(np.asarray(images, dtype=np.float32))[None], mats=mats,
                      token=sample.current.token, frame_id=sample.current.frame_id,
                      history_valid=tuple(sample.valid_history[i] for i in order),
                      timestamps_us=tuple(sample.frames[i].timestamp_us for i in order),
                      protocol=dict(num_frames=self.num_frames, missing_velocity=self.missing_velocity,
                                    padding=sample.policy.missing, offsets_us=sample.policy.offsets_us,
                                    evaluation="fixed_window", reference="current_model_lidar"))
        if targets is not None:
            boxes, labels = target_arrays(targets, self.missing_velocity)
            points = np.fromfile(sample.current.lidar_path, dtype=np.float32).reshape(-1, 5)[:, :3]
            if not len(points) or not np.isfinite(points).all():
                raise ValueError("Invalid current-anchor depth point cloud")
            depth = [project_depth(points, camera_in_reference(sample.current.cameras[name], sample.current),
                                   MODEL_FROM_NATIVE, geometry=self.geometry) for name in CAMERAS]
            result.update(boxes=torch.from_numpy(boxes), labels=torch.from_numpy(labels),
                          depth=torch.from_numpy(np.stack(depth))[None])
        return result
