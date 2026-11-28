import importlib
import os
from pathlib import Path

from ..common.compat import prepare
from ..common.grid import sparse_target
from ..common.runtime import adapt_geometry, current_metadata, namespace, normalized_image


class Adapter:
    history = (0,)

    def __init__(self, root, source, device):
        from mmcv import Config
        from mmdet3d.models import build_detector
        root = prepare(root, Path(os.environ["OCC_NATIVE_WORKDIR"]) / "surroundocc", {
            "projects/mmdet3d_plugin/surroundocc/detectors/surroundocc.py": [
                ("from tkinter.messagebox import NO\n", "", 1)],
            "projects/mmdet3d_plugin/datasets/evaluation_metrics.py": [
                ("import chamfer\n", "", 1),
                ("def eval_3d(verts_pred, verts_trgt, threshold=.5):\n",
                 "def eval_3d(verts_pred, verts_trgt, threshold=.5):\n    import chamfer\n", 1)]})
        self.device = device
        for name, suffix in (("projects", "projects"), ("projects.mmdet3d_plugin", "projects/mmdet3d_plugin"),
                             ("projects.mmdet3d_plugin.models", "projects/mmdet3d_plugin/models"),
                             ("projects.mmdet3d_plugin.models.utils", "projects/mmdet3d_plugin/models/utils"),
                             ("projects.mmdet3d_plugin.datasets", "projects/mmdet3d_plugin/datasets"),
                             ("projects.mmdet3d_plugin.surroundocc", "projects/mmdet3d_plugin/surroundocc")):
            namespace(name, root / suffix)
        for name in ("modules", "dense_heads", "detectors"):
            importlib.import_module("projects.mmdet3d_plugin.surroundocc." + name)
        self.config = adapt_geometry(Config.fromfile(str(root / source["config"])).model)
        template = self.config.pts_bbox_head.transformer_template
        template.num_cams = 4
        template.encoder.transformerlayers.attn_cfgs[0].num_cams = 4
        self.config.img_backbone.with_cp = True
        self.config.use_grid_mask = False
        self.model = build_detector(self.config)
        self.model.init_weights()
        self.model.to(device)

    def loss(self, sensor, target):
        import torch
        sparse = torch.from_numpy(sparse_target(target)).unsqueeze(0).to(self.device).float()
        return self.model.forward_train(img=normalized_image(sensor, self.device),
                                        img_metas=current_metadata(sensor), gt_occ=sparse)

    def predict(self, sensor):
        image, metadata = normalized_image(sensor, self.device), current_metadata(sensor)
        features = self.model.extract_img_feat(img=image, img_metas=metadata)
        result = self.model.pts_bbox_head(features, metadata)["occ_preds"][-1]
        return result.argmax(1)[0].cpu().numpy()
