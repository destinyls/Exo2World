"""Original HeightNet/DID/BEVHeightHead, not the ++ height-only switch."""

import ast
import importlib
import json

from ..common.image_geometry import ImageGeometry
from ..common.model_profiles import profile
from ..common.schema import CLASSES


def register():
    from ..common.upstream_runtime import namespace

    root = profile("bevheight").root()
    for name in ("layers", "layers.backbones", "layers.heads", "models", "ops"):
        namespace(name, root / name.replace(".", "/"))
    importlib.import_module("models.bev_height")


def configuration(geometry=None):
    """Evaluate only reviewed upstream configuration assignments, not Lightning."""
    geometry = geometry or ImageGeometry()
    spec = profile("bevheight")
    tree = ast.parse((spec.root() / spec.config).read_text())
    config_names = {"final_dim", "backbone_conf", "bev_backbone", "bev_neck", "TASKS", "common_heads",
                    "bbox_coder", "train_cfg", "test_cfg", "head_conf"}
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in config_names]
    values = {"dict": dict}
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(spec.root() / spec.config), "exec"), values)
    backbone, head = values["backbone_conf"], values["head_conf"]
    backbone.update(x_bound=[-51.2, 51.2, .8], d_bound=[-4., 2., 90], final_dim=geometry.pad_wh[::-1])
    backbone["img_backbone_conf"]["init_cfg"] = None
    pc = [-51.2, -51.2, -5., 51.2, 51.2, 3.]
    head["train_cfg"]["point_cloud_range"] = pc
    head["bbox_coder"].update(pc_range=pc, post_center_range=[-61.2, -61.2, -10., 61.2, 61.2, 10.])
    head["test_cfg"]["post_center_limit_range"] = [-61.2, -61.2, -10., 61.2, 61.2, 10.]
    contract = spec.contract()
    contract.update(height_reference="current model-LiDAR z=0; signed camera offset, not road height",
                    resize_wh=list(geometry.resize_wh), padded_wh=list(geometry.pad_wh),
                    height_discretization="DID alpha=1.5, 90 bins over [-4,2)",
                    temporal="native single frame", formal_ready=False)
    return json.loads(json.dumps(dict(model=dict(backbone_conf=backbone, head_conf=head),
                optimizer=dict(type="AdamW", lr=2.5e-5, weight_decay=1e-7),
                class_names=list(CLASSES), profile=contract, cbgs=False, ema=False)))


def build(pretrained, device, geometry=None):
    import torch

    register()
    from .model import HeightDetector

    cfg = configuration(geometry)
    model = HeightDetector(cfg["model"]).to(device)
    state = torch.load(pretrained, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    missing, unexpected = model.detector.backbone.img_backbone.load_state_dict(state, strict=False)
    if missing or set(unexpected) - {"fc.weight", "fc.bias"}:
        raise ValueError(f"ImageNet initialization mismatch: {missing}, {unexpected}")
    for task in model.detector.head.task_heads:
        task.init_weights()
    return model, torch.optim.AdamW(model.parameters(), lr=2.5e-5, weight_decay=1e-7)
