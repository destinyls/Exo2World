import importlib
import os
from pathlib import Path

import numpy as np

from ..common.build_ops import build_bev_pool
from ..common.compat import prepare
from ..common.grid import GridSpec
from ..common.inputs import bev_inputs, depth_target
from ..common.prepared_inputs import training_kwargs
from ..common.runtime import adapt_geometry, current_metadata, namespace

HEAD = "projects/mmdet3d_plugin/occformer/mask2former/"
PATCHES = {
    HEAD + "assigners/mask_hungarian_assigner.py": [
        ("@BBOX_ASSIGNERS.register_module()", "@BBOX_ASSIGNERS.register_module(name='OccFormerMaskHungarianAssigner')", 1)],
    HEAD + "samplers/mask_pseudo_sampler.py": [
        ("@BBOX_SAMPLERS.register_module()", "@BBOX_SAMPLERS.register_module(name='OccFormerMaskPseudoSampler')", 1)],
    HEAD + "losses/dice_loss.py": [
        ("@LOSSES.register_module()", "@LOSSES.register_module(name='OccFormerDiceLoss')", 1)],
    HEAD + "assigners/match_costs/match_cost.py": [
        ("@MATCH_COST.register_module()\nclass DiceCost", "@MATCH_COST.register_module(name='OccFormerDiceCost')\nclass DiceCost", 1),
        ("@MATCH_COST.register_module()\nclass CrossEntropyLossCost", "@MATCH_COST.register_module(name='OccFormerCrossEntropyLossCost')\nclass CrossEntropyLossCost", 1)],
    "projects/mmdet3d_plugin/utils/__init__.py": [
        ("from .ssc_metric import SSCMetrics", "# Evaluation uses the shared confusion-matrix interface.", 1)],
    "projects/mmdet3d_plugin/occformer/image2bev/ViewTransformerLSSVoxel.py": [
        ("from mmdet3d.ops.bev_pool import bev_pool", "from occformer_ops.bev_pool import bev_pool", 1)],
    "projects/mmdet3d_plugin/occformer/image2bev/ViewTransformerLSSBEVDepth.py": [
        ("from mmdet3d.ops.bev_pool import bev_pool", "from occformer_ops.bev_pool import bev_pool", 1),
        ("from mmdet3d.ops.voxel_pooling import voxel_pooling\n", "", 1),
        ("    def voxel_pooling_bevdepth(self, geom_feats, x):",
         "    def voxel_pooling_bevdepth(self, geom_feats, x):\n        from mmdet3d.ops.voxel_pooling import voxel_pooling", 1)],
    HEAD + "mask2former_nusc_occ.py": [
        ("        res['output_points'] = self.forward_lidarseg(",
         "        if points is None:\n            return res\n\n        res['output_points'] = self.forward_lidarseg(", 1),
        ("rand_point_coords = torch.rand((num_rand, 3), device=cls_score.device)",
         "rand_point_coords = point_coords[torch.randint(len(point_coords), (num_rand,), device=cls_score.device)]", 1)],
    HEAD + "base/mmdet_utils.py": [
        ("num_rand = num_sampled - point_coords.shape[0]\n        rand_point_coords = torch.rand((num_rand, 3), device=mask_pred.device)\n        point_coords = torch.cat((point_coords, rand_point_coords), dim=0)",
         "point_coords = point_coords[torch.randint(len(point_coords), (num_sampled,), device=mask_pred.device)]", 1),
        ("    point_coords = torch.stack(batch_point_coords, dim=0)\n    point_logits = point_sample_3d(mask_pred, point_coords[..., [2, 1, 0]],",
         "    point_coords = torch.stack(batch_point_coords, dim=0)\n    valid_candidates = point_coords\n    point_logits = point_sample_3d(mask_pred, point_coords[..., [2, 1, 0]],", 1),
        ("rand_point_coords = torch.rand((batch_size, num_random_points, 3), device=mask_pred.device)",
         "random_indices = torch.randint(num_sampled, (batch_size, num_random_points), device=mask_pred.device)\n        rand_point_coords = valid_candidates[torch.arange(batch_size, device=mask_pred.device)[:, None], random_indices]", 1)],
}


def labeled_centers(target):
    """Dense supervision support replaces nuScenes-only labeled LiDAR points."""
    xyz = np.argwhere(target != 255)
    if not len(xyz):
        raise ValueError("No valid occupancy supervision")
    points = (xyz + 0.5) * GridSpec().voxel_size + np.asarray(GridSpec().lower)
    return np.column_stack((points, target[tuple(xyz.T)])).astype(np.float32)


class Adapter:
    history = (0,)

    def __init__(self, root, source, device):
        from mmcv import Config
        from mmdet3d.models import build_detector

        root = prepare(root, Path(os.environ["OCC_NATIVE_WORKDIR"]) / "occformer", PATCHES)
        build_bev_pool(root, Path(os.environ["OCC_NATIVE_WORKDIR"]) / "occformer_bevpool",
                       "mmdetection3d/mmdet3d/ops/bev_pool", "bev_pool_ext")
        namespace("occformer_ops", root / "mmdetection3d/mmdet3d/ops")
        for name in ("projects", "projects.mmdet3d_plugin", "projects.mmdet3d_plugin.occformer",
                     "projects.mmdet3d_plugin.occformer.backbones"):
            namespace(name, root / name.replace(".", "/"))
        for module in ("occformer.backbones.occnet", "occformer.image2bev", "occformer.necks",
                       "occformer.mask2former", "occformer.detectors.occupancyformer"):
            importlib.import_module("projects.mmdet3d_plugin." + module)
        self.device = device
        self.config = adapt_geometry(Config.fromfile(str(root / source["config"])).model)
        self.config.img_backbone.pretrained = None
        self.config.img_backbone.with_cp = True
        train = self.config.train_cfg.pts
        train.assigner.type = "OccFormerMaskHungarianAssigner"
        train.assigner.mask_cost.type = "OccFormerCrossEntropyLossCost"
        train.assigner.dice_cost.type = "OccFormerDiceCost"
        train.sampler.type = "OccFormerMaskPseudoSampler"
        self.config.pts_bbox_head.loss_dice.type = "OccFormerDiceLoss"
        view = self.config.img_view_transformer
        if view.get("vp_megvii", False):
            raise ValueError("This adapter qualifies native BEVPool, not the unused Megvii variant")
        view.data_config.update(input_size=(704, 1280), Ncams=4)
        grid = GridSpec()
        for axis, key in enumerate(("xbound", "ybound", "zbound")):
            view.grid_config[key] = [grid.lower[axis], grid.upper[axis], 0.8]
        self.model = build_detector(self.config)
        self.model.init_weights()
        self.model.to(device)

    def loss_inputs(self, sensor, target, device):
        import torch

        inputs = bev_inputs(sensor, device)
        inputs.append(torch.as_tensor(depth_target(sensor), device=device)[None])
        return dict(img_inputs=inputs, img_metas=current_metadata(sensor),
                    gt_occ=torch.as_tensor(target.astype(np.int64), device=device)[None],
                    points_occ=[torch.as_tensor(labeled_centers(target), device=device)])

    def loss(self, sensor, target):
        return self.model.forward_train(**training_kwargs(self, sensor, target))

    def predict(self, sensor):
        import torch.nn.functional as F

        metadata = current_metadata(sensor)
        features, image_features, _ = self.model.extract_feat(
            points=None, img=bev_inputs(sensor, self.device), img_metas=metadata)
        result = self.model.pts_bbox_head.simple_test(
            voxel_feats=features, points=None, img_metas=metadata,
            img_feats=image_features, points_uv=None)["output_voxels"][0]
        if tuple(result.shape[-3:]) != GridSpec().shape:
            result = F.interpolate(result, size=GridSpec().shape, mode="trilinear", align_corners=True)
        return result.argmax(1)[0].cpu().numpy()
