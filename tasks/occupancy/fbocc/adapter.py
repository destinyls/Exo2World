import os
import sys
from pathlib import Path

from ..common.build_ops import build_bev_pool
from ..common.compat import prepare
from ..common.inputs import bev_inputs, depth_target, streaming_metadata
from ..common.runtime import adapt_geometry

PATCHES = {
    "mmdet3d/__init__.py": [("mmcv_maximum_version = '1.7.0'", "mmcv_maximum_version = '1.7.2'", 1)],
    "mmdet3d/models/fbbev/detectors/fbocc.py": [("import spconv.pytorch as spconv\n", "", 1)],
    "mmdet3d/models/fbbev/detectors/__init__.py": [("from .fbocc_trt import FBOCCTRT", "", 1)],
    "mmdet3d/models/fbbev/__init__.py": [("from .custom_ops import *", "", 1)],
    "mmdet3d/models/fbbev/view_transformation/forward_projection/view_transformer.py": [
        ("from mmdet3d.models.fbbev.custom_ops.bev_pool_v2 import bev_pool_v2 as bev_pool_v2_trt",
         "def bev_pool_v2_trt(*args, **kwargs):\n    from mmdet3d.models.fbbev.custom_ops.bev_pool_v2 import bev_pool_v2 as native_trt\n    return native_trt(*args, **kwargs)", 1)],
    "mmdet3d/models/fbbev/modules/resnet3d.py": [
        ("import spconv.pytorch as spconv\n", "try:\n    import spconv.pytorch as spconv\nexcept ImportError:\n    spconv = None\n", 1),
        ("from spconv.pytorch import functional as Fsp\n", "if spconv is not None:\n    from spconv.pytorch import functional as Fsp\n", 1)],
}

for relative in ("multi_scale_deformable_attn_function.py", "spatial_cross_attention_depth.py"):
    PATCHES["mmdet3d/models/fbbev/view_transformation/backward_projection/bevformer_utils/" + relative] = [
        ("from mmdet3d.models.fbbev.custom_ops.multi_scale_deformable_attn import multi_scale_deformable_attn",
         "def multi_scale_deformable_attn(*args, **kwargs):\n    from mmdet3d.models.fbbev.custom_ops.multi_scale_deformable_attn import multi_scale_deformable_attn as native_trt\n    return native_trt(*args, **kwargs)", 1)]


class Adapter:
    history = (0,)

    def __init__(self, root, source, device):
        from mmcv import Config
        work = Path(os.environ["OCC_NATIVE_WORKDIR"])
        root = prepare(root, work / "fbocc", PATCHES)
        build_bev_pool(root, work / "fbocc_bevpool")
        sys.path.insert(0, str(root))
        from mmdet3d.models import build_detector
        self.device = device
        self.config = adapt_geometry(Config.fromfile(str(root / source["config"])).model)
        self.config.fix_void = False
        self.config.img_backbone.pretrained = None
        self.config.forward_projection.input_size = (704, 1280)
        self.config.backward_projection.transformer.encoder.data_config.input_size = (704, 1280)
        self.config.occupancy_head.update(out_channel=17, empty_idx=0, balance_cls_weight=False)
        self.model = build_detector(self.config)
        self.model.init_weights()
        self.model.to(device)

    def loss(self, sensor, target):
        import torch
        return self.model.forward_train(
            img_inputs=bev_inputs(sensor, self.device), img_metas=streaming_metadata(sensor),
            gt_occupancy=torch.from_numpy(target.astype("int64"))[None].to(self.device),
            gt_depth=torch.from_numpy(depth_target(sensor))[None].to(self.device))

    def predict(self, sensor):
        results = self.model.extract_feat(points=None, img=bev_inputs(sensor, self.device),
                                          img_metas=streaming_metadata(sensor))
        predictions = self.model.occupancy_head(results["img_bev_feat"])
        return predictions["output_voxels"][0].argmax(1)[0].cpu().numpy()
