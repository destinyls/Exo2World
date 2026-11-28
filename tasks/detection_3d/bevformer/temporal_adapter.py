"""Opt-in causal BEVFormer windows with sensor-only history and no cross-window cache."""

import copy

import numpy as np

from tasks.detection_3d.common.geometry import camera_in_reference, rotation
from tasks.detection_3d.common.schema import CAMERAS, check_sample
from tasks.detection_3d.common.targets import target_arrays

from .data import camera_projection, delta_metas


def history_pipeline_config(train_pipeline):
    """Accept the known project pipeline, failing closed on new label transforms."""
    result = []
    sensor_transforms = {"LoadMultiViewImageFromFiles", "PhotoMetricDistortionMultiViewImage",
                         "NormalizeMultiviewImage", "RandomScaleImageMultiViewImage", "PadMultiViewImage"}
    for original in train_pipeline:
        item = copy.deepcopy(original)
        name = item["type"]
        if name in {"LoadAnnotations3D", "ObjectRangeFilter", "ObjectNameFilter"}:
            continue
        if name in {"DefaultFormatBundle3D", "CustomDefaultFormatBundle3D"}:
            item["with_label"] = False
        elif name == "CustomCollect3D":
            item["keys"] = ["img"]
        elif name not in sensor_transforms:
            raise ValueError(f"Unqualified history transform: {name}")
        if name == "RandomScaleImageMultiViewImage" and len(item["scales"]) != 1:
            raise ValueError("Shared temporal geometric augmentation requires a single configured scale")
        result.append(item)
    return result


def frame_metadata(frame, sequence_id):
    bus = np.zeros(18, dtype=np.float64)
    bus[:3], bus[3:7] = frame.ego_translation, frame.ego_rotation
    rot = rotation(frame.ego_rotation)
    bus[-2] = np.arctan2(rot[1, 0], rot[0, 0])
    bus[-1] = np.degrees(bus[-2])
    return dict(sample_idx=frame.token, scene_token=sequence_id, timestamp=frame.timestamp_us / 1e6,
                can_bus=bus, img_filename=[frame.cameras[name]["path"] for name in CAMERAS],
                lidar2img=[camera_projection(camera_in_reference(frame.cameras[name], frame)) for name in CAMERAS],
                img_fields=[], bbox3d_fields=[], pts_mask_fields=[], pts_seg_fields=[],
                bbox_fields=[], mask_fields=[], seg_fields=[])


def window_metas(metas, valid_history):
    result = delta_metas(metas)
    for index, (meta, valid) in enumerate(zip(result, valid_history)):
        meta["history_valid"] = valid
        if not valid or index == 0 or not valid_history[index - 1]:
            meta["prev_bev_exists"] = False
            meta["can_bus"][:3] = 0
            meta["can_bus"][-1] = 0
    return result


class BEVFormerAdapter:
    def __init__(self, cfg, *, training, missing_velocity="error"):
        from mmdet3d.datasets.pipelines import Compose

        self.training = training
        self.num_frames = cfg.queue_length
        self.missing_velocity = missing_velocity
        self.sensor_pipeline = Compose(history_pipeline_config(cfg.train_pipeline) if training else cfg.test_pipeline)
        self.current_pipeline = Compose(cfg.train_pipeline) if training else self.sensor_pipeline

    def encode(self, sample, targets=None):
        import torch
        from mmdet3d.core.bbox import Box3DMode, LiDARInstance3DBoxes

        check_sample(sample, targets)
        if len(sample.frames) != self.num_frames or self.training != (targets is not None):
            raise ValueError("Queue length or training/target access mismatch")
        images, metas, current = [], [], None
        for index, frame in enumerate(sample.frames):
            data = frame_metadata(frame, sample.anchor.sequence_id)
            data.update(box_type_3d=LiDARInstance3DBoxes, box_mode_3d=Box3DMode.LIDAR)
            if targets is not None and index == len(sample.frames) - 1:
                boxes, labels = target_arrays(targets, self.missing_velocity)
                data["ann_info"] = dict(gt_bboxes_3d=LiDARInstance3DBoxes(boxes, box_dim=9, origin=(.5, .5, .5)),
                                        gt_labels_3d=labels, gt_names=np.asarray(targets.names))
                current = processed = self.current_pipeline(data)
            else:
                processed = self.sensor_pipeline(data)
            if processed is None:
                raise ValueError("Pipeline dropped a temporal frame")
            if self.training:
                images.append(processed["img"].data)
                metas.append(processed["img_metas"].data)
            else:
                if len(processed["img"]) != 1 or len(processed["img_metas"]) != 1:
                    raise ValueError("Fixed-window evaluation requires one augmentation")
                images.append(processed["img"][0].data)
                metas.append(processed["img_metas"][0].data)
        metas = window_metas(metas, sample.valid_history)
        result = dict(img=torch.stack(images)[None], img_metas=[dict(enumerate(metas))])
        if targets is not None:
            result.update(gt_bboxes_3d=[current["gt_bboxes_3d"].data],
                          gt_labels_3d=[current["gt_labels_3d"].data])
        return result

    def protocol(self):
        return dict(num_frames=self.num_frames, evaluation="fixed_window", labels="current_anchor_only",
                    missing_velocity=self.missing_velocity, history_augmentation="independent_photometric_fixed_scale")


def predict_fixed_window(model, batch):
    """Use the unwrapped detector in eval mode; never read/write prev_frame_info."""
    import torch

    if model.training:
        raise ValueError("Call model.eval() before fixed-window evaluation")
    if "gt_bboxes_3d" in batch or "gt_labels_3d" in batch:
        raise ValueError("Evaluation input must not contain labels")
    images, metas = batch["img"], copy.deepcopy(batch["img_metas"])
    if images.shape[0] != 1 or len(metas) != 1:
        raise ValueError("This adapter evaluates one independent temporal window at a time")
    previous = None
    with torch.no_grad():
        for index in range(images.shape[1] - 1):
            info = [metas[0][index]]
            if not info[0]["prev_bev_exists"]:
                previous = None
            features = model.extract_feat(img=images[:, index], img_metas=info)
            previous = model.pts_bbox_head(features, info, previous, only_bev=True)
        if not metas[0][images.shape[1] - 1]["prev_bev_exists"]:
            previous = None
        _, predictions = model.simple_test([metas[0][images.shape[1] - 1]], images[:, -1], prev_bev=previous)
    return predictions
