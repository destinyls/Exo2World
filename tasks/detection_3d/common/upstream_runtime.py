"""Model-local upstream registration and explicit R50 recipe adaptations.

Run one detector per process/environment: upstream MMDetection registries reuse
names, and BEVDet carries its own MMDetection3D fork.
"""

import copy
import importlib
import json
import runpy
import sys
import types
from pathlib import Path

from .model_profiles import profile
from .schema import CAMERAS, CLASSES

_REGISTERED = None


def namespace(name: str, directory: Path) -> None:
    if name in sys.modules:
        actual = [Path(p).resolve() for p in getattr(sys.modules[name], "__path__", [])]
        if directory.resolve() not in actual:
            raise RuntimeError(f"Conflicting upstream namespace {name}; start a fresh process")
        return
    package = types.ModuleType(name)
    package.__path__ = [str(directory)]
    package.__package__ = name
    sys.modules[name] = package


def register(name: str) -> None:
    global _REGISTERED
    if _REGISTERED is not None:
        if _REGISTERED != name:
            raise RuntimeError("Different detector families require separate processes")
        return
    root = profile(name).root()
    if name in ("bevheight_plus", "bevheight"):
        importlib.import_module(f"tasks.detection_3d.{name}.runtime").register()
    elif name == "bevdet4d":
        loaded = sys.modules.get("mmdet3d")
        if loaded is not None and root not in Path(loaded.__file__).resolve().parents:
            raise RuntimeError("BEVDet4D requires its own MMDetection3D fork in a fresh process")
        sys.path.insert(0, str(root))
        importlib.import_module("mmdet3d.models")
    elif name == "bevformer_v2":
        from tasks.detection_3d.bevformer.bootstrap import register as register_v1

        namespace("projects", root / "projects")
        register_v1()
        namespace("projects.mmdet3d_plugin.dd3d", root / "projects/mmdet3d_plugin/dd3d")
        for module in ("bevformer.modules.group_attention", "bevformer.modules.transformerV2", "dd3d.modeling.nuscenes_dd3d",
                       "bevformer.detectors.bevformerV2"):
            importlib.import_module("projects.mmdet3d_plugin." + module)
    else:
        # Avoid importing unrelated datasets, backbones, or optional CUDA plugins.
        if name == "sparsebev":
            prefix, base = "geniedrive_sparsebev", root / "models"
            packages = ("", "bbox", "bbox.assigners", "bbox.coders", "bbox.match_costs")
            modules = ("bbox.assigners.hungarian_assigner_3d", "bbox.coders.nms_free_coder",
                       "bbox.match_costs.match_cost", "sparsebev", "sparsebev_head", "sparsebev_transformer")
        else:
            namespace("projects", root / "projects")
            prefix, base = "projects.mmdet3d_plugin", root / "projects/mmdet3d_plugin"
            packages = ("", "core", "core.bbox", "core.bbox.assigners", "core.bbox.coders",
                        "core.bbox.match_costs", "core.bbox.samplers", "models", "models.utils",
                        "models.necks", "models.dense_heads", "models.detectors")
            modules = ["core.bbox.assigners.hungarian_assigner_3d", "core.bbox.coders.nms_free_coder",
                       "core.bbox.match_costs.match_cost"]
            if name == "polarformer":
                modules += ["core.bbox.samplers.pseudo_sampler", "models.utils.polar_transformer", "models.utils.positional_encoding",
                            "models.necks.fpn_trans", "models.dense_heads.polarformer_head",
                            "models.detectors.polarformer"]
            else:
                modules += ["core.bbox.assigners.hungarian_assigner_2d", "models.utils.petr_transformer",
                            "models.necks.cp_fpn", "models.dense_heads.focal_head",
                            "models.dense_heads.streampetr_head", "models.detectors.petr3d"]
        for package in packages:
            namespace(prefix + ("." + package if package else ""), base / package.replace(".", "/"))
        for module in modules:
            importlib.import_module(prefix + "." + module)
    _REGISTERED = name


def configuration(name: str, geometry=None) -> dict:
    """Read the complete upstream model literal without legacy dataset _base_ paths."""
    if name in ("bevheight_plus", "bevheight"):
        return importlib.import_module(f"tasks.detection_3d.{name}.runtime").configuration(geometry)
    spec = profile(name)
    from .image_geometry import ImageGeometry

    geometry = geometry or ImageGeometry()
    original = runpy.run_path(str(spec.root() / spec.config))
    model = copy.deepcopy(original["model"])
    backbone = model["img_backbone"]
    backbone.update(depth=50, style="pytorch", pretrained=None, init_cfg=None)
    # Explicit ImageNet weights are strictly loaded after native initialization.
    model["pretrained"] = None
    optimizer = dict(type="AdamW", lr=2e-4, weight_decay=.01,
                     paramwise_cfg=dict(custom_keys={"img_backbone": dict(lr_mult=.1)}))
    if name == "polarformer":
        backbone.pop("dcn", None)
        backbone.pop("stage_with_dcn", None)
        backbone.update(norm_cfg=dict(type="BN2d", requires_grad=True), norm_eval=True)
        model["img_neck"].update(cam_types=[c.removeprefix("CAM_") for c in CAMERAS],
                                 calibrated_visibility=True, use_bev_aug=False)
    elif name == "sparsebev":
        # MMDetection's legacy reentrant checkpoint conflicts with DDP's unused-parameter traversal.
        backbone["with_cp"] = False
        model.update(num_cams=4, stop_prev_grad=1,
                     data_aug=dict(img_color_aug=False, img_pad_cfg=dict(size_divisor=32)))
        model["pts_bbox_head"]["transformer"]["num_frames"] = len(spec.offsets_us)
        optimizer["paramwise_cfg"]["custom_keys"] = {
            "img_backbone": dict(lr_mult=.4), "sampling_offset": dict(lr_mult=.1)}
    elif name == "streampetr":
        backbone["with_cp"] = False
        model.update(num_frame_head_grads=1, num_frame_backbone_grads=1, num_frame_losses=1)
        attention = model["pts_bbox_head"]["transformer"]["decoder"]["transformerlayers"]["attn_cfgs"]
        for item in attention:
            item.update(type="PETRMultiheadAttention", fp16=False)
        optimizer["paramwise_cfg"]["custom_keys"]["img_backbone"]["lr_mult"] = .25
    elif name == "bevdet4d":
        backbone["with_cp"] = False
        model.update(num_adj=len(spec.offsets_us) - 1, align_after_view_transfromation=False, with_prev=True)
        model["img_view_transformer"]["input_size"] = geometry.pad_wh[::-1]
        model["img_bev_encoder_backbone"]["numC_input"] = 80 * len(spec.offsets_us)
        optimizer.pop("paramwise_cfg")
    else:
        frames = tuple(range(1 - len(spec.offsets_us), 1))
        model["frames"] = frames
        backbone.update(norm_eval=True, norm_cfg=dict(type="BN2d", requires_grad=True))
        transformer = model["pts_bbox_head"]["transformer"]
        transformer.update(frames=frames, num_cams=4)
        transformer["encoder"]["transformerlayers"]["attn_cfgs"][1]["num_cams"] = 4
        mono = model["fcos3d_bbox_head"]
        # Published DD3D class priors are reordered, not paired with the wrong labels.
        sizes = mono["fcos3d_loss_cfg"]["canon_box_sizes"]
        by_name = dict(zip(original["class_names"], sizes))
        mono["fcos3d_loss_cfg"]["canon_box_sizes"] = [by_name[c] for c in CLASSES]
        mono["nusc_loss_weight"]["attr_loss_weight"] = 0.0
        optimizer.update(lr=4e-4)
        optimizer["paramwise_cfg"]["custom_keys"]["img_backbone"]["lr_mult"] = .5
    contract = spec.contract()
    contract.update(resize_wh=list(geometry.resize_wh), padded_wh=list(geometry.pad_wh))
    return json.loads(json.dumps(dict(model=model, optimizer=optimizer, class_names=list(CLASSES),
                                     profile=contract, load_from=None, resume_from=None, cbgs=False, ema=False)))


def build(name: str, pretrained, device, geometry=None):
    if name in ("bevheight_plus", "bevheight"):
        return importlib.import_module(f"tasks.detection_3d.{name}.runtime").build(pretrained, device, geometry)
    import torch
    from mmcv import Config
    from mmcv.runner import build_optimizer

    register(name)
    import mmdet3d
    from mmdet3d.models import build_model

    from .model_runtime import NativeDetector

    expected = "1.0.0rc4" if name == "bevdet4d" else "1.0.0rc6"
    if mmdet3d.__version__ != expected:
        raise RuntimeError(f"Expected MMDetection3D {expected}; do not mix box-coordinate conventions")
    cfg = configuration(name, geometry)
    detector = build_model(Config(cfg).model)
    detector.init_weights()
    if not pretrained:
        raise ValueError("An explicit ImageNet ResNet50 state file is required")
    state = torch.load(pretrained, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    missing, unexpected = detector.img_backbone.load_state_dict(state, strict=False)
    if missing or set(unexpected) - {"fc.weight", "fc.bias"}:
        raise ValueError(f"ImageNet backbone initialization mismatch: {missing}, {unexpected}")
    model = NativeDetector(name, detector).to(device)
    optimizer = build_optimizer(model, cfg["optimizer"])
    return model, optimizer
