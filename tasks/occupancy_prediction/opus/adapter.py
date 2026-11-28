import importlib
import os
from pathlib import Path

import numpy as np

from ..common.compat import prepare
from ..common.grid import GridSpec
from ..common.inputs import canonical_labels, free_last
from ..common.prepared_inputs import training_kwargs
from ..common.runtime import adapt_geometry, current_metadata, namespace

PATCHES = {
    "models/opusv1/opus_head.py": [
        ("mask = voxel_semantics[i] != self.empty_label",
         "mask = (voxel_semantics[i] >= 0) & (voxel_semantics[i] < self.num_classes)", 1)],
    "models/opusv1/opus_sampling.py": [
        ("scale_weights = scale_weights.permute(0, 2, 3, 1, 4, 5)",
         "scale_weights = scale_weights.permute(0, 3, 2, 1, 4, 5)", 1)],
}


class Adapter:
    history = tuple(range(-3_500_000, 1, 500_000))

    def __init__(self, root, source, device):
        from mmcv import Config
        from mmdet3d.models import build_detector

        root = prepare(root, Path(os.environ["OCC_NATIVE_WORKDIR"]) / "opus", PATCHES)
        for name in ("models", "models.opusv1", "models.bbox"):
            namespace(name, root / name.replace(".", "/"))
        for module in ("models.opusv1.opus", "models.opusv1.opus_head", "models.opusv1.opus_transformer"):
            importlib.import_module(module)
        self.device = device
        self.config = adapt_geometry(Config.fromfile(str(root / source["config"])).model)
        self.config.data_aug.img_color_aug = False
        head = self.config.pts_bbox_head
        head.num_classes = 16
        head.empty_label = 16
        head.transformer.update(num_classes=16, num_views=4)
        self.config.train_cfg.pts.cls_weights = self.config.train_cfg.pts.cls_weights[1:]
        self.model = build_detector(self.config)
        self.model.init_weights()
        self.model.to(device)

    def inputs(self, sensor, device=None):
        import torch

        order = list(reversed(range(len(sensor["images"]))))
        images = sensor["images"][order, :, ::-1].copy().reshape(-1, 3, 704, 1280)
        meta = current_metadata(sensor)
        meta[0].update(ego2img=sensor["ego2img"][order].reshape(-1, 4, 4),
                       ego2occ=np.eye(4), filename=[f for t in order for f in sensor["filenames"][t]],
                       img_timestamp=np.repeat(sensor["timestamps"][order], 4))
        return torch.as_tensor(images, device=self.device if device is None else device)[None], meta

    def loss_inputs(self, sensor, target, device):
        import torch

        image, metadata = self.inputs(sensor, device)
        labels = torch.as_tensor(free_last(target), device=device)[None]
        return dict(img=image, img_metas=metadata, voxel_semantics=labels, mask_camera=labels != 255)

    def loss(self, sensor, target):
        return self.model.forward_train(**training_kwargs(self, sensor, target))

    def predict(self, sensor):
        image, metadata = self.inputs(sensor)
        result = self.model.simple_test_offline(img=image, img_metas=metadata)[0]
        dense = np.full(GridSpec().shape, 16, dtype=np.int64)
        indices = np.asarray(result["occ_loc"], dtype=np.int64)
        dense[tuple(indices.T)] = result["sem_pred"]
        return canonical_labels(dense)
