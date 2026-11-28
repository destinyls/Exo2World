import importlib
import os
from pathlib import Path

import numpy as np

from ..common.compat import prepare
from ..common.inputs import canonical_labels, free_last
from ..common.prepared_inputs import training_kwargs
from ..common.runtime import adapt_geometry, current_metadata, namespace

PREFIX = "projects/mmdet3d_plugin/bevformer/"
PATCHES = {
    PREFIX + "dense_heads/pano_occ_head.py": [
        ("assert voxel_semantics.min()>=0 and voxel_semantics.max()<=17",
         "assert ((voxel_semantics == 255) | ((voxel_semantics >= 0) & (voxel_semantics < self.num_classes))).all()", 1)],
}


class Adapter:
    history = (-1_500_000, -1_000_000, -500_000, 0)

    def __init__(self, root, source, device):
        from mmcv import Config
        from mmdet3d.models import build_detector

        root = prepare(root, Path(os.environ["OCC_NATIVE_WORKDIR"]) / "panoocc", PATCHES)
        packages = ("projects", "projects.mmdet3d_plugin", "projects.mmdet3d_plugin.bevformer",
                    "projects.mmdet3d_plugin.bevformer.modules", "projects.mmdet3d_plugin.bevformer.detectors",
                    "projects.mmdet3d_plugin.bevformer.dense_heads", "projects.mmdet3d_plugin.models",
                    "projects.mmdet3d_plugin.models.losses", "projects.mmdet3d_plugin.models.utils",
                    "projects.mmdet3d_plugin.core", "projects.mmdet3d_plugin.core.bbox")
        for name in packages:
            namespace(name, root / name.replace(".", "/"))
        for module in ("models.losses.lovasz_losses", "models.utils.position_embedding", "bevformer.modules.occ_encoder",
                       "bevformer.modules.occ_temporal_attention", "bevformer.modules.occ_spatial_attention",
                       "bevformer.modules.occ_temporal_encoder", "bevformer.modules.occ_voxel_decoder",
                       "bevformer.modules.occ_mlp_decoder", "bevformer.modules.pano_transformer_occ",
                       "bevformer.dense_heads.pano_occ_head", "bevformer.detectors.pano_occ"):
            importlib.import_module("projects.mmdet3d_plugin." + module)
        self.device = device
        self.config = adapt_geometry(Config.fromfile(str(root / source["config"])).model)
        self.config.pretrained = None
        self.config.use_grid_mask = False
        head = self.config.pts_bbox_head
        head.update(num_classes=17, with_det=False, loss_det_occ=None)
        head.loss_occ.ignore_index = 255
        head.loss_occupancy_aux.ignore = 255
        head.transformer.update(with_det=False, num_cams=4)
        head.transformer.seg_decoder.num_classes = 17
        head.transformer.cam_encoder.transformerlayers.attn_cfgs[1].num_cams = 4
        self.model = build_detector(self.config)
        self.model.init_weights()
        self.model.to(device)

    def inputs(self, sensor, device=None):
        import torch

        images = sensor["images"][:, :, ::-1].copy()
        images -= np.array([103.53, 116.28, 123.675], np.float32)[None, None, :, None, None]
        poses = sensor["ego_to_global"]
        meta = {}
        for i, pose in enumerate(poses):
            row = current_metadata(sensor)[0]
            # Historical BEV is in its own ego frame, then warped by native PanoOcc.
            row.update(lidar2img=sensor["ego2img"][i] @ np.linalg.inv(poses[-1]) @ pose,
                       filename=sensor["filenames"][i], prev_bev_exists=i > 0,
                       ego2global_transformation=pose, ego2global_transform_lst=list(poses[:i + 1]),
                       lidar2ego_transformation=np.eye(4), can_bus=np.zeros(18, np.float32))
            row["can_bus"][-2] = np.arctan2(pose[1, 0], pose[0, 0])
            row["can_bus"][-1] = np.degrees(row["can_bus"][-2])
            meta[i] = row
        return torch.as_tensor(images, device=self.device if device is None else device)[None], [meta]

    def loss_inputs(self, sensor, target, device):
        import torch

        image, metadata = self.inputs(sensor, device)
        labels = torch.as_tensor(free_last(target), device=device)[None]
        return dict(img=image, img_metas=metadata, voxel_semantics=labels, mask_camera=labels != 255)

    def loss(self, sensor, target):
        return self.model.forward_train(**training_kwargs(self, sensor, target))

    def predict(self, sensor):
        image, metadata = self.inputs(sensor)
        history = self.model.obtain_history_bev(image[:, :-1], metadata)
        meta = [metadata[0][len(self.history) - 1]]
        features = self.model.extract_feat(image[:, -1], meta)
        logits = self.model.pts_bbox_head(features, meta, prev_bev=history)["occ"]
        return canonical_labels(logits.argmax(-1)[0].cpu().numpy())
