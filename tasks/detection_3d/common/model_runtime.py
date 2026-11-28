"""Native model calls with independent, current-label-only temporal windows."""

import copy

import numpy as np
import torch
from torch import nn

from .model_profiles import profile


def bevdet_inputs(batch: dict) -> tuple:
    # BEVDet v3 expects camera-major images but time-major calibration arrays.
    order = list(reversed(range(batch["images"].shape[1])))
    images = batch["images"][:, order].transpose(1, 2).flatten(1, 2).contiguous()
    cameras = batch["camera_to_model"][order][None].flatten(1, 2)
    poses = batch["poses"][order][None, :, None].expand(-1, -1, 4, -1, -1).flatten(1, 2)
    intrinsics = batch["raw_intrinsics"][order][None].flatten(1, 2)
    scale = batch["metas"][-1]["scale_factor"]
    post_rot = torch.diag(images.new_tensor([float(scale[0]), float(scale[1]), 1.]))[None, None].expand(1, len(order) * 4, 3, 3)
    post_trans = images.new_zeros(1, len(order) * 4, 3)
    bda = torch.eye(4, device=images.device, dtype=images.dtype)[None]
    # The native "ego" reference is explicitly the common model-LiDAR frame.
    return images, cameras, poses, intrinsics, post_rot, post_trans, bda


def decoded_prediction(result: dict) -> dict:
    boxes3d = result["boxes_3d"]
    boxes = torch.cat([boxes3d.gravity_center, boxes3d.tensor[:, 3:]], dim=1)
    return dict(boxes=boxes.detach().cpu().tolist(), scores=result["scores_3d"].detach().cpu().tolist(),
                labels=result["labels_3d"].detach().cpu().tolist())


class NativeDetector(nn.Module):
    def __init__(self, name: str, detector: nn.Module):
        super().__init__()
        self.name, self.detector = name, detector

    def _parse_losses(self, losses):
        return self.detector._parse_losses(losses)

    @staticmethod
    def native_boxes(batch):
        from mmdet3d.core.bbox import LiDARInstance3DBoxes

        return LiDARInstance3DBoxes(batch["boxes"], box_dim=9, origin=(.5, .5, .5))

    @staticmethod
    def metas(batch):
        from mmdet3d.core.bbox import LiDARInstance3DBoxes

        result = copy.deepcopy(batch["metas"])
        for meta in result:
            meta["box_type_3d"] = LiDARInstance3DBoxes
        return result

    def sparse_input(self, batch):
        order = list(reversed(range(batch["images"].shape[1])))
        metas = self.metas(batch)
        meta = copy.deepcopy(metas[-1])
        for key in ("filename", "img_timestamp", "ori_shape", "img_shape", "pad_shape", "lidar2img"):
            meta[key] = [value for i in order for value in metas[i][key]]
        return batch["images"][:, order].flatten(1, 2).contiguous(), [meta]

    def v2_metas(self, batch):
        metas = self.metas(batch)
        keys = range(1 - len(metas), 1)
        for key, meta in zip(keys, metas):
            meta["lidaradj2lidarcurr"] = None if key == 0 else np.linalg.solve(
                batch["poses"][-1].detach().cpu().numpy(), batch["poses"][key - 1].detach().cpu().numpy())
        return [dict(zip(keys, metas))]

    def mono_inputs(self, batch):
        from detectron2.structures import Boxes, Instances
        from projects.mmdet3d_plugin.dd3d.datasets.nuscenes import MAX_NUM_ATTRIBUTES
        from projects.mmdet3d_plugin.dd3d.structures.boxes3d import Boxes3D
        from pyquaternion import Quaternion

        device, records = batch["images"].device, []
        height, width = batch["images"].shape[-2:]
        for camera, values in enumerate(batch["perspective"]):
            k = batch["metas"][-1]["cam_intrinsic"][camera]
            instances = Instances((height, width))
            instances.gt_boxes = Boxes(torch.as_tensor(values["boxes2d"], device=device))
            instances.gt_classes = torch.as_tensor(values["labels"], device=device)
            vectors = [list(Quaternion(matrix=rotation.astype(np.float64), atol=1e-5).elements) + list(center) + list(size)
                       for rotation, center, size in zip(values["rotations"], values["centers3d"], values["sizes"])]
            instances.gt_boxes3d = Boxes3D.from_vectors(vectors, k, device=device)
            instances.gt_attributes = torch.full((len(vectors),), MAX_NUM_ATTRIBUTES, device=device, dtype=torch.long)
            ids = torch.as_tensor(values["indices"], device=device)
            instances.gt_speeds = torch.linalg.vector_norm(batch["boxes"][ids, 7:9], dim=-1)
            records.append(dict(instances=instances, inv_intrinsics=torch.as_tensor(np.linalg.inv(k), device=device),
                                height=height, width=width))
        return dict(mono_input_dict=[records], mono_ann_idx=[list(range(4))])

    def stream_window(self, batch, *, training: bool, feature_only: bool = False):
        from mmcv.parallel import DataContainer

        model, metas = self.detector, self.metas(batch)
        model.pts_bbox_head.reset_memory()
        model.prev_scene_token = None
        initial_mode = model.training
        output = None
        try:
            for index, meta in enumerate(metas):
                current = index == len(metas) - 1
                gradients = training and current
                model.train(gradients)
                with torch.set_grad_enabled(gradients):
                    image = batch["images"][:, index].clone()
                    features = model.extract_img_feat(image, 1)
                    if gradients:
                        features = features[:, 0]  # native train mode includes a queue dimension
                    device = image.device
                    data = dict(img=image, img_feats=features,
                                intrinsics=torch.as_tensor(meta["intrinsics"], device=device)[None],
                                extrinsics=torch.as_tensor(meta["extrinsics"], device=device)[None],
                                lidar2img=torch.as_tensor(meta["lidar2img"], device=device)[None],
                                ego_pose=batch["poses"][index:index + 1],
                                ego_pose_inv=torch.linalg.inv(batch["poses"][index:index + 1]),
                                timestamp=batch["times"][index:index + 1],
                                prev_exists=image.new_tensor([float(index > 0 and batch["valid_history"][index - 1]
                                                                      and batch["valid_history"][index])]))
                    location = model.prepare_location([meta], **data)
                    if gradients:
                        boxes = self.native_boxes(batch)
                        # Denoising queries require the native metadata containers.
                        meta.update(gt_bboxes_3d=DataContainer(boxes), gt_labels_3d=DataContainer(batch["labels"]))
                        roi = model.forward_roi_head(location, **data)
                        output = model.pts_bbox_head(location, [meta], roi["topk_indexes"], **data)
                        losses = model.pts_bbox_head.loss([boxes], [batch["labels"]], output)
                        aux = batch["perspective"]
                        arguments = [[[torch.as_tensor(v[k], device=device) for v in aux]]
                                     for k in ("boxes2d", "labels", "centers2d", "depths")]
                        losses.update(model.img_roi_head.loss(*arguments, roi, [meta]))
                        return losses
                    roi = model.forward_roi_head(location, **data) if current else {"topk_indexes": None}
                    output = model.pts_bbox_head(location, [meta], roi["topk_indexes"], **data)
            if feature_only:
                return output["all_bbox_preds"].detach().clone()
            boxes, scores, labels = model.pts_bbox_head.get_bboxes(output, [metas[-1]])[0]
            return dict(boxes_3d=boxes, scores_3d=scores, labels_3d=labels)
        finally:
            model.train(initial_mode)
            model.pts_bbox_head.reset_memory()
            model.prev_scene_token = None

    def forward(self, return_loss=True, **batch):
        if not return_loss:
            return self.predict(batch)
        if "boxes" not in batch or "labels" not in batch:
            raise ValueError("Current targets required for training")
        if self.name == "streampetr":
            return self.stream_window(batch, training=True)
        kwargs = dict(gt_bboxes_3d=[self.native_boxes(batch)], gt_labels_3d=[batch["labels"]])
        if self.name == "bevdet4d":
            return self.detector(return_loss=True, img_inputs=bevdet_inputs(batch),
                                 img_metas=[self.metas(batch)[-1]], **kwargs)
        if self.name == "sparsebev":
            images, metas = self.sparse_input(batch)
        elif self.name == "bevformer_v2":
            images, metas = batch["images"].clone(), self.v2_metas(batch)
            kwargs.update(self.mono_inputs(batch))
        else:
            images, metas = batch["images"][:, -1].clone(), [self.metas(batch)[-1]]
        return self.detector(return_loss=True, img=images, img_metas=metas, **kwargs)

    @torch.no_grad()
    def predict(self, batch):
        if self.training or any(k in batch for k in ("boxes", "labels", "perspective")):
            raise ValueError("Prediction requires eval mode and sensor-only inputs")
        if self.name == "streampetr":
            result = self.stream_window(batch, training=False)
        elif self.name == "bevdet4d":
            result = self.detector.simple_test(None, [self.metas(batch)[-1]], bevdet_inputs(batch))[0]["pts_bbox"]
        elif self.name == "sparsebev":
            images, metas = self.sparse_input(batch)
            result = self.detector.simple_test_offline(metas, images)[0]["pts_bbox"]
        elif self.name == "bevformer_v2":
            result = self.detector(return_loss=False, img=[batch["images"].clone()],
                                   img_metas=[self.v2_metas(batch)])[0]["pts_bbox"]
        else:
            result = self.detector.simple_test([self.metas(batch)[-1]], batch["images"][:, -1].clone())[0]["pts_bbox"]
        return decoded_prediction(result)

    @torch.no_grad()
    def history_feature(self, batch):
        """Pre-decoding temporal response; no score thresholds or label access."""
        if len(profile(self.name).offsets_us) == 1:
            raise ValueError("Single-frame model has no history feature")
        model = self.detector
        if self.name == "streampetr":
            return self.stream_window(batch, training=False, feature_only=True)
        if self.name == "bevdet4d":
            return model.extract_img_feat(bevdet_inputs(batch), [self.metas(batch)[-1]])[0][0]
        if self.name == "sparsebev":
            images, metas = self.sparse_input(batch)
            features = model.extract_feat(images, metas)
            return model.pts_bbox_head(features, metas)["all_bbox_preds"]
        metas = self.v2_metas(batch)[0]
        history = {key: batch["images"][:, i].clone() for i, key in enumerate(metas) if key != 0}
        previous = model.obtain_history_bev(history, metas)
        return torch.cat([value.flatten() for value in previous if value is not None])
