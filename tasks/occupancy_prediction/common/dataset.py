"""Read-only four-camera GT/Virtual inputs, reusing the frozen temporal split."""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

from tasks.detection_3d.common.geometry import MODEL_FROM_NATIVE, transform
from tasks.detection_3d.common.schema import CAMERAS, HistoryPolicy
from tasks.detection_3d.common.temporal import TemporalIndex

from .grid import GridSpec, aggregate_native, validate_native_metadata
from .pipeline import cached_target


class OccupancyDataset:
    def __init__(self, infos, domain, split, *, history=(0,), grid=GridSpec(), target_cache=None):
        self.index = TemporalIndex(infos, domain, split, policy=HistoryPolicy(tuple(history)))
        manifest_path = Path(infos) / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        self.root = Path(manifest["domains"][domain]["source"])
        self.grid = grid
        self.target_cache = target_cache
        meta_path = self.root / "gts/occ_meta.json"
        meta = json.loads(meta_path.read_text())
        validate_native_metadata(meta)
        self.scenes = {s["token"]: s["name"] for s in json.loads(
            (self.root / "v1.0-trainval/scene.json").read_text())}
        self.identity = dict(domain=domain, split=split,
                             infos_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                             occ_meta_sha256=hashlib.sha256(meta_path.read_bytes()).hexdigest(),
                             grid=grid.contract(), history_us=list(history))

    def __len__(self):
        return len(self.index)

    def target(self, index):
        frame = self.index[index].current
        scene = self.scenes[frame.source_scene]
        path = self.root / "gts" / scene / frame.token / "labels.npz"
        def build():
            with np.load(path, allow_pickle=False) as archive:
                return aggregate_native(archive["semantics"], self.grid)
        if self.target_cache is None:
            return build()
        identity = {k: v for k, v in self.identity.items() if k != "history_us"}
        return cached_target(self.target_cache, path, identity, self.grid.shape, build)

    def sensors(self, index):
        """No target files are accessed by this method, including for history."""
        import cv2
        sample = self.index[index]
        current = sample.current
        ego_to_global = transform(dict(rotation=current.ego_rotation, translation=current.ego_translation))
        images, projections, intrinsics, cam_to_ego, ego_poses, timestamps, filenames = [], [], [], [], [], [], []
        # The reference is native occupancy ego, NOT the detector's rotated LiDAR frame.
        for frame in sample.frames:
            frame_images, frame_proj, frame_k, frame_extrinsic, frame_names = [], [], [], [], []
            ego_poses.append(transform(dict(rotation=frame.ego_rotation, translation=frame.ego_translation)))
            timestamps.append((frame.timestamp_us - current.timestamp_us) / 1e6)
            for camera in CAMERAS:
                record = frame.cameras[camera]
                bgr = cv2.imread(record["path"], cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape != (704, 1280, 3):
                    raise ValueError(f"Missing or wrong-resolution RGB: {record['path']}")
                rgb = bgr[..., ::-1].copy().astype(np.float32)
                frame_images.append(rgb.transpose(2, 0, 1))
                k = np.eye(4)
                k[:3, :3] = np.asarray(record["intrinsic"])
                camera_to_reference = np.linalg.solve(ego_to_global, record["camera_to_global"])
                frame_proj.append(k @ np.linalg.inv(camera_to_reference))
                frame_k.append(k)
                frame_extrinsic.append(camera_to_reference)
                frame_names.append(record["path"])
            images.append(frame_images)
            projections.append(frame_proj)
            intrinsics.append(frame_k)
            cam_to_ego.append(frame_extrinsic)
            filenames.append(frame_names)
        lidar_rotation = np.eye(4)
        lidar_rotation[:3, :3] = MODEL_FROM_NATIVE
        return dict(frame_id=current.frame_id, scene_token=sample.anchor.sequence_id,
                    images=np.asarray(images, dtype=np.float32),
                    ego2img=np.asarray(projections, dtype=np.float32),
                    intrinsics=np.asarray(intrinsics, dtype=np.float32),
                    camera_to_reference=np.asarray(cam_to_ego, dtype=np.float32),
                    ego_to_global=np.asarray(ego_poses), timestamps=np.asarray(timestamps),
                    valid_history=list(sample.valid_history), filenames=filenames,
                    timestamp=current.timestamp_us / 1e6, grid=dataclasses.asdict(self.grid),
                    lidar_path=current.lidar_path,
                    native_lidar_to_reference=np.linalg.solve(ego_to_global, current.model_to_global) @ lidar_rotation)
