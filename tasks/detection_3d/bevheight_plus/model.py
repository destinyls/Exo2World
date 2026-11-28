"""Native depth/height objectives and fusion; common canonical-box output only."""

import torch

from ..common.model_runtime import NativeDetector, decoded_prediction
from .efficiency import positive_prediction
from .inputs import native_inputs
from .losses import height_loss


class HeightPlusDetector(NativeDetector):
    def __init__(self, detector, stage):
        super().__init__("bevheight_plus", detector)
        self.stage = stage
        self.repair_zero_dimensions = False

    def forward(self, return_loss=True, **batch):
        if not return_loss:
            return self.predict(batch)
        if batch["images"].shape[1] != len(batch["metas"]) and self.detector.with_prev:
            raise ValueError("Compact images cannot be used when history is active")
        metas = [self.metas(batch)[-1]]
        features, depth, height = self.detector.extract_img_feat(native_inputs(batch), metas)
        losses = self.detector.forward_pts_train(features, [self.native_boxes(batch)], [batch["labels"]], metas, None)
        view = self.detector.img_view_transformer
        losses["loss_depth"] = view.get_depth_loss(batch["gt_depth"], depth)
        if self.stage == "fusion":
            losses["loss_height"] = height_loss(view, batch["gt_height"], batch["gt_depth"], batch["height_valid"], height)
        return losses

    @torch.no_grad()
    def predict(self, batch):
        if self.training or any(k in batch for k in ("boxes", "labels", "gt_depth", "gt_height", "height_valid")):
            raise ValueError("Prediction requires eval mode and sensor-only inputs")
        result = self.detector.simple_test(None, [self.metas(batch)[-1]], native_inputs(batch))[0]["pts_bbox"]
        prediction = decoded_prediction(result)
        return positive_prediction(prediction) if self.repair_zero_dimensions else prediction

    @torch.no_grad()
    def history_feature(self, batch):
        return self.detector.extract_img_feat(native_inputs(batch), [self.metas(batch)[-1]])[0][0]

    def qualification_gradients(self):
        depth = self.detector.img_view_transformer.depth_net
        branch = depth if self.stage == "depth" else depth.height_layer
        total = sum(float(p.grad.detach().abs().sum()) for p in branch.parameters() if p.grad is not None)
        frozen = [p for p in self.detector.parameters() if not p.requires_grad]
        if not total > 0 or any(p.grad is not None for p in frozen):
            raise ValueError("Height/depth branch gradient or frozen-transfer contract failed")
        return dict(stage=self.stage, branch_abs_gradient=total, frozen_parameters=len(frozen),
                    frozen_gradients_absent=True)
