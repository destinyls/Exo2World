import copy
import importlib
import os
import sys
from pathlib import Path

import numpy as np

from ..common.compat import prepare
from ..common.grid import GridSpec
from ..common.inputs import canonical_labels, free_last
from ..common.runtime import adapt_geometry, normalized_image
from .ops import build as build_ops

SPARSE_GEOMETRY_COMPAT = {
    "model/encoder/gaussian_encoder/spconv3d_module.py": [
        ("import spconv.pytorch as spconv", "import spconv.pytorch as spconv\n"
         "from tasks.occupancy_prediction.gaussianformer.sparse import anchor_features", 1),
        ("spatial_shape = spatial_shape.to(torch.int32)",
         "spatial_shape = spatial_shape.ceil().to(torch.int32).tolist()", 1),
        ("output = output.features.unflatten(0, (bs, g))",
         "output = anchor_features(output.features, output.indices, batched_indices, "
         "spatial_shape).unflatten(0, (bs, g))", 1),
    ],
}


def semantic_config(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"num_classes", "semantic_dim"}:
                value[key] = 17
            elif key in {"pretrained", "init_cfg"}:
                value[key] = None
            else:
                semantic_config(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            semantic_config(item)
    return value


def mapped_loss_config(native):
    config = copy.deepcopy(native)
    if config["num_classes"] != 18 or config["empty_label"] != 17 or config["lovasz_ignore"] != 17:
        raise ValueError("Unexpected pinned GaussianFormer loss convention")
    if len(config["manual_class_weight"]) != 18:
        raise ValueError("Unexpected GaussianFormer class weights")
    # The original free class stays excluded from Lovasz; unknowns are masked
    # before either loss, while CE retains free-space supervision.
    config.update(num_classes=17, empty_label=16, lovasz_ignore=16,
                  manual_class_weight=config["manual_class_weight"][1:])
    return config


class Adapter:
    history = (0,)

    def __init__(self, root, source, device):
        # Never substitute dense/fake sparse operators for the published architecture.
        from mmengine.config import Config
        importlib.import_module("spconv.pytorch")
        from mmseg.models import build_segmentor
        root = prepare(root, Path(os.environ["OCC_NATIVE_WORKDIR"]) / "gaussianformer", SPARSE_GEOMETRY_COMPAT)
        build_ops(root, Path(os.environ["OCC_NATIVE_WORKDIR"]) / "gaussianformer_ops")
        sys.path.insert(0, str(root))
        importlib.import_module("model")
        native = Config.fromfile(str(root / source["config"]))
        expected_norm = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
        if dict(native.img_norm_cfg) != expected_norm:
            raise ValueError("Pinned GaussianFormer image normalization changed")
        self.device = device
        self.config = semantic_config(adapt_geometry(native.model))
        self.config.head.empty_label = 16
        self.config.head.cuda_kwargs.update(pc_min=list(GridSpec().lower), grid_size=.4)
        # localagg has a compile-time class count. A 17-class ABI must be built
        # separately; an unmodified 18-class kernel would read beyond its input.
        import local_aggregate
        if getattr(local_aggregate, "GENIEDRIVE_NUM_CHANNELS", None) != 17:
            raise RuntimeError("GaussianFormer requires a separately built 17-channel local_aggregate extension")
        self.model = build_segmentor(self.config)
        self.model.init_weights()
        self.model.to(device)
        losses = importlib.import_module("loss")
        loss_config = mapped_loss_config(native.loss.loss_cfgs[0])
        self.criterion = losses.OPENOCC_LOSS.build(loss_config).to(device)

    def forward(self, sensor, target=None):
        import torch
        grid = GridSpec()
        xyz = (np.indices(grid.shape).transpose(1, 2, 3, 0) + .5) * grid.voxel_size + grid.lower
        # The upstream head returns GT alongside logits. Inference receives only
        # shape placeholders; neither annotations nor visibility select queries.
        labels = np.zeros(grid.shape, dtype=np.int64) if target is None else free_last(target)
        def tensor(a):
            return torch.as_tensor(a, device=self.device).unsqueeze(0)
        metadata = dict(projection_mat=tensor(sensor["ego2img"][-1].astype(np.float32)),
                        image_wh=tensor(np.tile([1280., 704.], (4, 1)).astype(np.float32)),
                        occ_xyz=tensor(xyz.astype(np.float32)), occ_label=tensor(labels),
                        occ_cam_mask=tensor(labels != 255))
        return self.model(imgs=normalized_image(sensor, self.device, caffe=False), metas=metadata)

    def loss(self, sensor, target):
        return {"loss_occupancy": self.criterion(self.forward(sensor, target))}

    def predict(self, sensor):
        labels = self.forward(sensor)["final_occ"][0].reshape(GridSpec().shape).cpu().numpy()
        return canonical_labels(labels)
