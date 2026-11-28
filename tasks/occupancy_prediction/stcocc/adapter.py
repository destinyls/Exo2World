import importlib
import os
import sys
from pathlib import Path

import numpy as np

from ..common.build_ops import build_bev_pool
from ..common.compat import prepare
from ..common.grid import GridSpec, aggregate_native
from ..common.inputs import bev_inputs, canonical_labels, depth_target, free_last, streaming_metadata
from ..common.runtime import adapt_geometry

PATCHES = {
    "mmdet3d/__init__.py": [("mmcv_maximum_version = '1.7.0'", "mmcv_maximum_version = '1.7.2'", 1)],
    "mmdet3d/models/stcocc/view_transformation/backward_projection/bevformer_utils/bevformer_encoder.py": [
        ("\n        reference_points_cam[..., 0] /= ogfH", "\n        reference_points_cam[..., 0] /= ogfW", 1),
        ("\n        reference_points_cam[..., 1] /= ogfW", "\n        reference_points_cam[..., 1] /= ogfH", 1),
    ],
}


def metadata(sensor):
    import torch
    result = streaming_metadata(sensor)
    for record in result:
        for key in ("lidar2img", "ego2lidar"):
            record[key] = torch.as_tensor(record[key], dtype=torch.float32)
    return result


def adapt_classes(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"num_classes", "predictor_num_calsses"}:
                value[key] = 17
            elif key == "input_size":
                value[key] = (704, 1280)
            else:
                adapt_classes(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            adapt_classes(item)
    return value


def initialize_inactive_camera_embeddings(model):
    """The disabled native branch still multiplies an empty allocation by zero."""
    import torch
    with torch.no_grad():
        for module in model.modules():
            if getattr(module, "use_cams_embeds", None) is False:
                module.cams_embeds.zero_()


class Adapter:
    history = (-1_000_000, -500_000, 0)

    def __init__(self, root, source, device):
        from mmcv import Config
        work = Path(os.environ["OCC_NATIVE_WORKDIR"])
        root = prepare(root, work / "stcocc", PATCHES)
        build_bev_pool(root, work / "stcocc_bevpool")
        sys.path.insert(0, str(root))
        from mmdet3d.models import build_detector
        importlib.import_module("mmdet3d.models.stcocc")
        self.device = device
        self.config = adapt_classes(adapt_geometry(Config.fromfile(str(root / source["config"])).model))
        self.config.empty_idx = 16
        self.config.class_weights = self.config.class_weights[1:]
        self.model = build_detector(self.config)
        self.model.init_weights()
        initialize_inactive_camera_embeddings(self.model)
        self.model.to(device)

    def loss(self, sensor, target):
        import torch
        def convert(a):
            return torch.from_numpy(a).unsqueeze(0).to(self.device)
        labels = {"voxel_semantics": convert(free_last(target))}
        native = np.where(target == 0, 17, target).astype(np.uint8)
        for factor in (2, 4, 8):
            grid = GridSpec(lower=(0., 0., 0.), shape=tuple(n // factor for n in target.shape), voxel_size=float(factor))
            coarse = aggregate_native(native, grid, origin=(0., 0., 0.), voxel=1.)
            labels[f"voxel_semantics_1_{factor}"] = convert(free_last(coarse))
        return self.model.forward_train(img_inputs=bev_inputs(sensor, self.device, stereo=True),
                                        img_metas=metadata(sensor),
                                        gt_depth=convert(depth_target(sensor)), **labels)

    def predict(self, sensor):
        outputs = self.model.simple_test(points=None, img_metas=metadata(sensor),
                                         img_inputs=[bev_inputs(sensor, self.device, stereo=True)])
        return canonical_labels(outputs[0]["occ_results"][0])
