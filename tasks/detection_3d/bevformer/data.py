"""Read the frozen four-camera infos; never rewrite or re-split source data."""

import copy
import hashlib
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

CAMERAS = ("CAM_FRONT", "CAM_RIGHT", "CAM_LEFT", "CAM_BACK")
CLASSES = (
    "car", "truck", "construction_vehicle", "bus", "trailer", "barrier",
    "motorcycle", "bicycle", "pedestrian", "traffic_cone",
)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def history_indices(infos, queue_length=3):
    groups = defaultdict(list)
    for index, info in enumerate(infos):
        groups[info["scene_token"]].append(index)
    history = {}
    for indices in groups.values():
        indices.sort(key=lambda i: infos[i]["timestamp"])
        for position, index in enumerate(indices):
            history[index] = [indices[max(0, position - offset)]
                              for offset in reversed(range(queue_length))]
    return history


def scene_shards(infos, world_size):
    groups = defaultdict(list)
    for i, info in enumerate(infos):
        groups[info["scene_token"]].append(i)
    shards = [[] for _ in range(world_size)]
    for _, indices in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        rank = min(range(world_size), key=lambda r: (len(shards[r]), r))
        shards[rank].extend(sorted(indices, key=lambda i: infos[i]["timestamp"]))
    return shards


def pose_bus(info):
    from pyquaternion import Quaternion

    q = Quaternion(info["ego2global_rotation"])
    bus = np.zeros(18, dtype=np.float64)
    bus[:3] = info["ego2global_translation"]
    bus[3:7] = q.elements
    yaw = np.arctan2(q.rotation_matrix[1, 0], q.rotation_matrix[0, 0])
    bus[-2] = yaw
    bus[-1] = np.degrees(yaw)
    return bus


def camera_projection(camera):
    rotation = np.asarray(camera["sensor2lidar_rotation"], dtype=np.float64)
    translation = np.asarray(camera["sensor2lidar_translation"], dtype=np.float64)
    lidar_to_cam = np.eye(4)
    lidar_to_cam[:3, :3] = rotation.T
    lidar_to_cam[:3, 3] = -rotation.T @ translation
    intrinsic = np.eye(4)
    intrinsic[:3, :3] = camera["cam_intrinsic"]
    return intrinsic @ lidar_to_cam


def delta_metas(metas):
    result = copy.deepcopy(metas)
    previous = None
    for meta in result:
        absolute = meta["can_bus"].copy()
        same = previous is not None and previous[0] == meta["scene_token"]
        meta["prev_bev_exists"] = same
        meta["can_bus"][:3] = absolute[:3] - previous[1][:3] if same else 0
        meta["can_bus"][-1] = (
            (absolute[-1] - previous[1][-1] + 180) % 360 - 180 if same else 0
        )
        previous = (meta["scene_token"], absolute)
    return result


class FrozenFourCameraData:
    def __init__(self, path, cfg, training=True):
        from mmdet3d.datasets.pipelines import Compose

        self.path = Path(path)
        with self.path.open("rb") as stream:
            self.infos = pickle.load(stream)["infos"]
        self.training = training
        self.history = history_indices(self.infos, cfg.queue_length)
        self.pipeline = Compose(cfg.train_pipeline if training else cfg.test_pipeline)
        self.receipt = dict(path=str(self.path), sha256=digest(self.path),
                            samples=len(self.infos),
                            scenes=len({x["scene_token"] for x in self.infos}))

    def frame(self, index):
        from mmdet3d.core.bbox import LiDARInstance3DBoxes, Box3DMode

        info = self.infos[index]
        if set(info["cams"]) != set(CAMERAS):
            raise ValueError(f"Unexpected camera set: {info['token']}")
        data = dict(
            sample_idx=info["token"], scene_token=info["scene_token"],
            timestamp=info["timestamp"] / 1e6, can_bus=pose_bus(info),
            img_filename=[info["cams"][name]["data_path"] for name in CAMERAS],
            lidar2img=[camera_projection(info["cams"][name]) for name in CAMERAS],
            box_type_3d=LiDARInstance3DBoxes, box_mode_3d=Box3DMode.LIDAR,
            img_fields=[], bbox3d_fields=[], pts_mask_fields=[],
            pts_seg_fields=[], bbox_fields=[], mask_fields=[], seg_fields=[],
        )
        if self.training:
            valid = np.asarray(info["valid_flag"], dtype=bool)
            boxes = np.asarray(info["gt_boxes"])[valid].copy()
            velocity = np.asarray(info["gt_velocity"])[valid].copy()
            if not np.isfinite(boxes).all() or not np.isfinite(velocity).all():
                raise ValueError(f"Non-finite annotation: {info['token']}")
            names = np.asarray(info["gt_names"])[valid]
            boxes = np.concatenate([boxes, velocity], axis=1)
            data["ann_info"] = dict(
                gt_bboxes_3d=LiDARInstance3DBoxes(boxes, box_dim=9, origin=(.5, .5, .5)),
                gt_labels_3d=np.array([CLASSES.index(n) if n in CLASSES else -1
                                       for n in names], dtype=np.int64),
                gt_names=names,
            )
        return self.pipeline(data)

    def train_batch(self, index, device):
        import torch

        queue = [self.frame(i) for i in self.history[index]]
        metas = delta_metas([frame["img_metas"].data for frame in queue])
        return dict(
            img=torch.stack([frame["img"].data for frame in queue])[None].to(device),
            img_metas=[dict(enumerate(metas))],
            gt_bboxes_3d=[queue[-1]["gt_bboxes_3d"].data.to(device)],
            gt_labels_3d=[queue[-1]["gt_labels_3d"].data.to(device)],
        )

    def test_batch(self, index, device, previous=None):
        frame = self.frame(index)
        meta = copy.deepcopy(frame["img_metas"][0].data)
        if previous and previous["scene_token"] == meta["scene_token"]:
            angle = previous["prev_angle"]
            meta["can_bus"][-1] = angle + (meta["can_bus"][-1] - angle + 180) % 360 - 180
        return dict(img=[frame["img"][0].data[None].to(device)],
                    img_metas=[[meta]])
