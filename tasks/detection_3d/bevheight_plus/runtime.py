"""Two-stage BEVHeight++ vehicle recipe, kept separate from BEVDet4D."""

import copy
import importlib
import json
import runpy
import sys
from pathlib import Path

from ..common.image_geometry import ImageGeometry
from ..common.model_profiles import profile
from ..common.schema import CLASSES


def register():
    root = profile("bevheight_plus").root() / "nuscense_bevheight_plus"
    loaded = sys.modules.get("mmdet3d")
    if loaded and not Path(getattr(loaded, "__file__", "")).resolve().is_relative_to(root):
        raise RuntimeError("BEVHeight++ needs its own MMDetection3D fork in a fresh process")
    sys.path.insert(0, str(root))
    importlib.import_module("mmdet3d.models")
    importlib.import_module("tasks.detection_3d.bevheight_plus.native")


def configuration(geometry=None, stage="fusion"):
    if stage not in ("depth", "fusion"):
        raise ValueError("Expected depth or fusion stage")
    geometry = geometry or ImageGeometry()
    spec = profile("bevheight_plus")
    original = runpy.run_path(str(spec.root() / spec.config))
    model = copy.deepcopy(original["model"])
    mode = 0 if stage == "depth" else 2
    channels = 80 if stage == "depth" else 160
    frames = len(spec.offsets_us)
    model.update(use_height=mode, num_adj=frames - 1, with_prev=True, pretrained=None)
    model["img_backbone"].update(pretrained=None, init_cfg=None, with_cp=False)
    model["img_view_transformer"].update(type="GenieDriveHeightViewTransformer", input_size=geometry.pad_wh[::-1])
    model["img_view_transformer"]["depthnet_cfg"]["use_height"] = mode
    model["img_bev_encoder_backbone"].update(numC_input=channels * frames,
                                            num_channels=[channels * 2, channels * 4, channels * 8])
    model["img_bev_encoder_neck"]["in_channels"] = channels * 10
    model["pre_process"].update(numC_input=channels, num_channels=[channels])
    contract = spec.contract()
    contract.update(stage=stage, height_reference="current model-LiDAR z=0; signed camera offset, not road height",
                    resize_wh=list(geometry.resize_wh), padded_wh=list(geometry.pad_wh),
                    height_targets="nearest visible current point; explicit validity; unshifted bins",
                    historical_gradients=False, temporal_activation="all configured history in qualification",
                    formal_ready=False)
    return json.loads(json.dumps(dict(model=model, optimizer=dict(type="AdamW", lr=2e-4, weight_decay=.01),
                class_names=list(CLASSES), profile=contract, load_from=None, resume_from=None, cbgs=False, ema=False)))


def initialize_fusion(detector, state):
    """Match official first-stage transfer allowlist; reject incomplete transfers."""
    prefixes = ("img_backbone.", "img_neck.", "img_view_transformer.depth_net.")
    expected = {k for k in detector.state_dict() if k.startswith(prefixes) and ".height_layer." not in k}
    transferred = {k: v for k, v in state.items() if k.startswith(prefixes)}
    if set(transferred) != expected:
        raise ValueError(f"Stage1 transfer mismatch: missing={sorted(expected - transferred.keys())[:5]}, "
                         f"extra={sorted(transferred.keys() - expected)[:5]}")
    own = detector.state_dict()
    if any(own[k].shape != value.shape for k, value in transferred.items()):
        raise ValueError("Stage1 tensor shape differs")
    detector.load_state_dict(transferred, strict=False)
    for name, parameter in detector.named_parameters():
        if name in transferred:
            parameter.requires_grad_(False)
    return sorted(transferred)


def initialize_task_heads(detector):
    # MMCV BaseModule does not recurse through native torch.nn.ModuleList.
    for head in detector.pts_bbox_head.task_heads:
        if not getattr(head, "_is_init", False):
            head.init_weights()


def build(pretrained, device, geometry=None, *, stage="fusion", parent=None, parent_ema=False):
    import torch
    from mmcv import Config

    register()
    from mmdet3d.models import build_model

    from .model import HeightPlusDetector

    cfg = configuration(geometry, stage)
    detector = build_model(Config(cfg).model)
    detector.init_weights()
    initialize_task_heads(detector)
    state = torch.load(pretrained, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    missing, unexpected = detector.img_backbone.load_state_dict(state, strict=False)
    if missing or set(unexpected) - {"fc.weight", "fc.bias"}:
        raise ValueError(f"ImageNet initialization mismatch: {missing}, {unexpected}")
    if stage == "fusion":
        if parent is None:
            raise ValueError("Fusion stage requires an explicit completed depth-stage full state")
        saved = torch.load(parent, map_location="cpu", weights_only=False)
        if saved["protocol"].get("height_stage") != "depth":
            raise ValueError("Parent is not a depth-stage checkpoint")
        weights = saved["height_training"]["ema"] if parent_ema else saved["model"]
        source = {k.removeprefix("detector."): v for k, v in weights.items()}
        initialize_fusion(detector, source)
    model = HeightPlusDetector(detector, stage).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4, weight_decay=.01)
    return model, optimizer
