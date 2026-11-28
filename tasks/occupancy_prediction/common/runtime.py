"""One upstream family per process, with explicit model-specific adapters."""

import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np

from .grid import GridSpec


def namespace(name, path):
    path = str(Path(path).resolve())
    if name in sys.modules:
        if path not in list(getattr(sys.modules[name], "__path__", [])):
            raise RuntimeError(f"Upstream namespace collision: {name}; use a fresh process")
        return
    module = types.ModuleType(name)
    module.__path__ = [path]
    sys.modules[name] = module


def adapt_geometry(value, grid=GridSpec()):
    """Adapt explicit geometry fields, retaining unrelated native configuration."""
    if isinstance(value, dict):
        if value.get("type") in {"BEVFormer", "OA_SpatialCrossAttention", "DA_SpatialCrossAttention"}:
            value["num_cams"] = 4
        for key, item in value.items():
            if key in {"pc_range", "point_cloud_range"}:
                value[key] = grid.pc_range
            elif key in {"num_cams", "Ncams"}:
                value[key] = 4
            elif key in {"x", "y", "z"} and isinstance(item, list) and len(item) == 3:
                axis = {"x": 0, "y": 1, "z": 2}[key]
                value[key] = [grid.lower[axis], grid.upper[axis], item[2]]
            else:
                adapt_geometry(item, grid)
    elif isinstance(value, (tuple, list)):
        for item in value:
            adapt_geometry(item, grid)
    return value


def model_source(upstream, name):
    entries = json.loads((Path(__file__).parents[1] / "sources.json").read_text())
    if name not in entries:
        raise ValueError(f"Unknown occupancy model: {name}")
    root = (Path(upstream) / name).resolve()
    sys.path.insert(0, str(root))
    return root, entries[name]


def build_adapter(name, upstream, device="cuda"):
    root, source = model_source(upstream, name)
    module = importlib.import_module(f"tasks.occupancy_prediction.{name}.adapter")
    return module.Adapter(root, source, device)


def normalized_image(sensor, device, *, caffe=True):
    import torch
    image = sensor["images"][-1].copy()
    if caffe:
        image = image[:, ::-1].copy()
        image -= np.asarray([103.53, 116.28, 123.675], dtype=np.float32)[None, :, None, None]
    else:
        image -= np.asarray([123.675, 116.28, 103.53], dtype=np.float32)[None, :, None, None]
        image /= np.asarray([58.395, 57.12, 57.375], dtype=np.float32)[None, :, None, None]
    return torch.from_numpy(image).unsqueeze(0).to(device)


def current_metadata(sensor):
    shapes = [(704, 1280, 3)] * 4
    return [dict(sample_idx=sensor["frame_id"], scene_token=sensor["scene_token"],
                 img_shape=shapes, ori_shape=shapes, pad_shape=shapes,
                 filename=sensor["filenames"][-1], lidar2img=sensor["ego2img"][-1],
                 ego2lidar=np.eye(4), timestamp=sensor["timestamp"],
                 occ_size=list(GridSpec().shape), pc_range=GridSpec().pc_range)]
