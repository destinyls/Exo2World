"""Load official BEVFormer V1 without unrelated V2/DD3D dependencies."""

import importlib
import sys
import types
from pathlib import Path


def register():
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "mmdetection3d"))
    # Namespace packages avoid importing unrelated V2/DD3D dependencies.
    packages = [
        "projects", "projects.mmdet3d_plugin", "projects.mmdet3d_plugin.core",
        "projects.mmdet3d_plugin.core.bbox",
        "projects.mmdet3d_plugin.core.bbox.assigners",
        "projects.mmdet3d_plugin.core.bbox.coders",
        "projects.mmdet3d_plugin.core.bbox.match_costs",
        "projects.mmdet3d_plugin.models", "projects.mmdet3d_plugin.models.utils",
        "projects.mmdet3d_plugin.bevformer",
        "projects.mmdet3d_plugin.bevformer.modules",
        "projects.mmdet3d_plugin.bevformer.dense_heads",
        "projects.mmdet3d_plugin.bevformer.detectors",
        "projects.mmdet3d_plugin.datasets",
        "projects.mmdet3d_plugin.datasets.pipelines",
    ]
    for name in packages:
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(root / "upstream" / name.replace(".", "/"))]
            sys.modules[name] = package
    for name in [
        "core.bbox.assigners.hungarian_assigner_3d",
        "core.bbox.coders.nms_free_coder",
        "core.bbox.match_costs.match_cost",
        "bevformer.modules.transformer", "bevformer.modules.encoder",
        "bevformer.modules.decoder", "bevformer.dense_heads.bevformer_head",
        "bevformer.detectors.bevformer", "datasets.pipelines.transform_3d",
    ]:
        importlib.import_module("projects.mmdet3d_plugin." + name)


def model_config(pretrained=None, image_scale=.625):
    from mmcv import Config

    path = Path(__file__).parent / "upstream/projects/configs/bevformer/bevformer_tiny.py"
    cfg = Config.fromfile(str(path))
    cfg.model.pretrained = dict(img=str(pretrained)) if pretrained else None
    transformer = cfg.model.pts_bbox_head.transformer
    transformer.num_cams = 4
    transformer.rotate_center = [25, 25]
    transformer.encoder.transformerlayers.attn_cfgs[1].num_cams = 4
    # Uniform resize preserves the stored calibration. Padding is bottom/right.
    for pipeline in (cfg.train_pipeline, cfg.test_pipeline):
        for transform in pipeline:
            for item in transform.get("transforms", [transform]):
                if item["type"] == "RandomScaleImageMultiViewImage":
                    item["scales"] = [image_scale]
    cfg.test_pipeline[-1].img_scale = (1280, 704)
    return cfg
