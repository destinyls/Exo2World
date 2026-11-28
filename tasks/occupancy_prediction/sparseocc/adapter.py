import importlib
import os
import sys
from pathlib import Path

import numpy as np

from ..common.compat import prepare
from ..common.grid import CLASSES, GridSpec
from ..common.inputs import canonical_labels, free_last
from ..common.runtime import adapt_geometry, current_metadata

PATCHES = {
    "models/sparseocc_head.py": [
        ("lovasz_softmax(torch.softmax(seg_pred_i_sparse, dim=1), voxel_semantics_sparse)",
         "lovasz_softmax(torch.softmax(seg_pred_i_sparse, dim=1), voxel_semantics_sparse, ignore=255)", 1)],
    "models/sparseocc_transformer.py": [
        ("N, T, G, C = 6, TN // 6, 4, GC // 4", "N, T, G, C = 4, TN // 4, 4, GC // 4", 1)],
    "models/sparsebev_sampling.py": [
        ("    N = 6\n", "    N = lidar2img.shape[1] // T\n", 1),
        ("i_view[..., None].float() / 5", "i_view[..., None].float() / (N - 1)", 1),
        ("scale_weights = scale_weights.permute(0, 2, 3, 1, 4, 5)",
         "scale_weights = scale_weights.permute(0, 3, 2, 1, 4, 5)", 1)],
    "models/csrc/wrapper.py": [
        ("from ._msmv_sampling_cuda import _ms_deform_attn_cuda_c2345_forward, _ms_deform_attn_cuda_c2345_backward\nfrom ._msmv_sampling_cuda import _ms_deform_attn_cuda_c23456_forward, _ms_deform_attn_cuda_c23456_backward",
         "try:\n    from ._msmv_sampling_cuda import _ms_deform_attn_cuda_c2345_forward, _ms_deform_attn_cuda_c2345_backward\n    from ._msmv_sampling_cuda import _ms_deform_attn_cuda_c23456_forward, _ms_deform_attn_cuda_c23456_backward\n    HAS_NATIVE_SAMPLER = True\nexcept ImportError:\n    HAS_NATIVE_SAMPLER = False", 1),
        ("def msmv_sampling(mlvl_feats, sampling_locations, scale_weights):\n",
         "def msmv_sampling(mlvl_feats, sampling_locations, scale_weights):\n    if not HAS_NATIVE_SAMPLER:\n        return msmv_sampling_pytorch(mlvl_feats, sampling_locations, scale_weights)\n", 1)],
}


class Adapter:
    history = tuple(range(-3_500_000, 1, 500_000))

    def __init__(self, root, source, device):
        from mmcv import Config
        from mmdet3d.models import build_detector
        root = prepare(root, Path(os.environ["OCC_NATIVE_WORKDIR"]) / "sparseocc", PATCHES)
        sys.path.insert(0, str(root))
        importlib.import_module("models")
        self.device = device
        self.config = adapt_geometry(Config.fromfile(str(root / source["config"])).model)
        self.config.data_aug.img_color_aug = False
        head = self.config.pts_bbox_head
        head.class_names = list(CLASSES[1:]) + ["free"]
        head.transformer.num_classes = 17
        for loss in head.loss_cfgs.values():
            loss.num_classes = 17
        self.model = build_detector(self.config)
        self.model.init_weights()
        self.model.to(device)
        self.model.pts_bbox_head.class_weights = self.model.pts_bbox_head.class_weights[1:]

    def inputs(self, sensor):
        import torch
        order = list(reversed(range(len(sensor["images"]))))
        images = sensor["images"][order, :, ::-1].copy()
        metadata = current_metadata(sensor)
        metadata[0].update(lidar2img=sensor["ego2img"][order].reshape(-1, 4, 4),
                           filename=[f for t in order for f in sensor["filenames"][t]],
                           img_timestamp=np.repeat(sensor["timestamps"][order], 4))
        return torch.from_numpy(images).unsqueeze(0).to(self.device), metadata

    def loss(self, sensor, target):
        import torch
        labels = free_last(target)
        instances = np.full(labels.shape, 255, dtype=np.int64)
        classes = [c for c in range(16) if (labels == c).any()]
        for instance, label in enumerate(classes):
            instances[labels == label] = instance
        image, metadata = self.inputs(sensor)
        features = self.model.extract_feat(img=image, img_metas=metadata)
        predictions = self.model.pts_bbox_head(features, metadata)
        semantics = torch.from_numpy(labels)[None].to(self.device)
        return self.model.pts_bbox_head.loss(
            semantics, torch.from_numpy(instances)[None].to(self.device),
            [torch.tensor(classes, device=self.device)], predictions,
            mask_camera=semantics != 255)

    def predict(self, sensor):
        image, metadata = self.inputs(sensor)
        result = self.model.simple_test_offline(img=image, img_metas=metadata)
        dense = np.full(GridSpec().shape, 16, dtype=np.int64)
        indices = result["occ_loc"][0].long().cpu().numpy()
        dense[tuple(indices.T)] = result["sem_pred"][0].long().cpu().numpy()
        return canonical_labels(dense)
