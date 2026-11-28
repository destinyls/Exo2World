import os
import sys
from pathlib import Path

from ..common.bevdet_inputs import bevdet_inputs
from ..common.build_ops import build_bev_pool
from ..common.compat import prepare
from ..common.inputs import canonical_labels, depth_target, free_last
from ..common.prepared_inputs import training_kwargs
from ..common.runtime import adapt_geometry, current_metadata

PATCHES = {
    "mmdet3d/__init__.py": [("mmcv_maximum_version = '1.7.0'", "mmcv_maximum_version = '1.7.2'", 1)],
    "mmdet3d/models/detectors/cotr.py": [
        ("classes = torch.unique(semantics)", "classes = torch.unique(semantics)\n        classes = classes[classes != 255]", 1),
        ("voxel_semantic = group_split[voxel_semantic.flatten().long()].reshape(w, h, z)",
         "valid = voxel_semantic != 255\n                    mapped = torch.full_like(voxel_semantic, 255)\n                    mapped[valid] = group_split[voxel_semantic[valid].long()]\n                    voxel_semantic = mapped", 1)],
    "mmdet3d/models/dense_heads/cotr_head.py": [
        ("num_classes = gt_labels[-1]", "num_classes = cls_score.shape[-1] - 1", 1)],
}


class Adapter:
    history = (-1_000_000, -500_000, 0)

    def __init__(self, root, source, device):
        from mmcv import Config

        work = Path(os.environ["OCC_NATIVE_WORKDIR"])
        root = prepare(root, work / "cotr", PATCHES)
        build_bev_pool(root, work / "cotr_bevpool")
        sys.path.insert(0, str(root))
        from mmdet3d.models import build_detector

        self.device = device
        self.config = adapt_geometry(Config.fromfile(str(root / source["config"])).model)
        self.config.pretrained = None
        self.config.img_view_transformer.input_size = (704, 1280)
        self.config.group_split = [group[1:] for group in self.config.group_split]
        head = self.config.pts_bbox_head
        head.num_classes = 16
        head.group_classes[0] = 16
        head.predictor.nbr_classes = 16
        head.predictor.group_classes[0] = 16
        head.cls_freq = head.cls_freq[1:]
        head.loss_occ.ignore_index = 255
        head.transformer.num_cams = 4
        head.transformer.encoder.data_config.update(input_size=(704, 1280), Ncams=4)
        head.transformer.encoder.transformerlayers.attn_cfgs[1].num_cams = 4
        self.model = build_detector(self.config)
        self.model.init_weights()
        self.model.to(device)

    def loss_inputs(self, sensor, target, device):
        import torch

        labels = torch.as_tensor(free_last(target), device=device)[None]
        return dict(
            img_inputs=bevdet_inputs(sensor, device, temporal=True), img_metas=current_metadata(sensor),
            voxel_semantics=labels, mask_camera=labels != 255, mask_lidar=labels != 255,
            gt_depth=torch.as_tensor(depth_target(sensor), device=device)[None])

    def loss(self, sensor, target):
        return self.model.forward_train(**training_kwargs(self, sensor, target))

    def predict(self, sensor):
        result = self.model.simple_test(points=None, img_metas=current_metadata(sensor),
                                        img=bevdet_inputs(sensor, self.device, temporal=True))[0]
        if isinstance(result, dict):
            result = result["occ"]
        if hasattr(result, "detach"):
            result = result.detach().cpu().numpy()
        if result.ndim == 4 and result.shape[0] == 1:
            result = result[0]
        return canonical_labels(result)
