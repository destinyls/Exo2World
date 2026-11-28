"""Original native modules with bounded projection and canonical predictions."""

import torch
from layers.backbones.lss_fpn import LSSFPN
from layers.heads.bev_height_head import BEVHeightHead
from mmdet3d.core.bbox import LiDARInstance3DBoxes
from models.bev_height import BEVHeight
from torch import nn

from ..bevheight_plus.geometry import lift_height
from ..common.model_runtime import decoded_prediction


class VehicleLSSFPN(LSSFPN):
    def height2localtion(self, points, sensor2ego_mat, sensor2virtual_mat, intrin_mat, reference_heights):
        result, _ = lift_height(points[..., :3, 0], sensor2ego_mat[:, :, None, None, None],
                                intrin_mat[:, :, None, None, None, :3, :3])
        return torch.cat((result, torch.ones_like(result[..., :1])), -1).unsqueeze(-1)


class VehicleBEVHeight(BEVHeight):
    def __init__(self, backbone_conf, head_conf):
        nn.Module.__init__(self)
        self.backbone = VehicleLSSFPN(**backbone_conf)
        self.head = BEVHeightHead(**head_conf)
        self.is_train_height = False


def native_mats(batch):
    images = batch["images"]
    sensors = batch["camera_to_reference"][None]
    intrinsics = torch.eye(4, device=images.device).expand_as(sensors).clone()
    intrinsics[..., :3, :3] = batch["raw_intrinsics"][None]
    ida = torch.eye(4, device=images.device).expand_as(sensors).clone()
    scale = batch["metas"][-1]["scale_factor"]
    ida[..., 0, 0], ida[..., 1, 1] = float(scale[0]), float(scale[1])
    return dict(sensor2ego_mats=sensors, intrin_mats=intrinsics, ida_mats=ida,
                sensor2virtual_mats=batch["sensor2virtual"][None],
                reference_heights=batch["reference_heights"][None],
                bda_mat=torch.eye(4, device=images.device)[None])


class HeightDetector(nn.Module):
    def __init__(self, configuration):
        super().__init__()
        self.detector = VehicleBEVHeight(**configuration)

    def _parse_losses(self, losses):
        loss = sum(losses.values())
        return loss, {key: value.detach().item() for key, value in losses.items()}

    def forward(self, return_loss=True, **batch):
        if not return_loss:
            return self.predict(batch)
        prediction = self.detector(batch["images"], native_mats(batch))
        target = self.detector.get_targets([batch["boxes"]], [batch["labels"]])
        if getattr(self, "grouped_loss_normalization", False):
            from .efficiency import grouped_height_loss

            return dict(loss_detection=grouped_height_loss(self.detector.head, target, prediction))
        return dict(loss_detection=self.detector.loss(target, prediction))

    @torch.no_grad()
    def predict(self, batch):
        if self.training or "boxes" in batch or "labels" in batch:
            raise ValueError("Prediction requires sensor-only eval input")
        prediction = self.detector(batch["images"], native_mats(batch))
        boxes, scores, labels = self.detector.get_bboxes(prediction, [dict(box_type_3d=LiDARInstance3DBoxes)])[0]
        result = decoded_prediction(dict(boxes_3d=boxes, scores_3d=scores, labels_3d=labels))
        if getattr(self, "positive_dimensions", False):
            from ..bevheight_plus.efficiency import positive_prediction

            result = positive_prediction(result)
        return result

    def qualification_gradients(self):
        total = sum(float(p.grad.detach().abs().sum()) for p in self.detector.backbone.height_net.parameters()
                    if p.grad is not None)
        if not total > 0:
            raise ValueError("HeightNet did not receive a gradient")
        return dict(height_net_abs_gradient=total)
