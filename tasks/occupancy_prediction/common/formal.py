"""Paired occupancy experiment protocols and coverage checks."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from .metrics import OccupancyMetrics


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(temporary, path)


def validate_config(config):
    required = {"model", "arm", "seed", "world_size", "batch_per_rank", "total_steps",
                "val_interval", "sampling", "pretrained", "pretrained_sha256", "infos",
                "upstream", "output", "campaign_root", "lr", "backbone_lr_mult",
                "weight_decay", "warmup_steps", "warmup_lr", "min_lr", "clip_norm"}
    if required - config.keys():
        raise ValueError(f"Missing config: {sorted(required - config.keys())}")
    if (config["model"] not in {"tpvformer", "surroundocc", "stcocc", "fbocc", "gaussianformer", "sparseocc",
                                "occformer", "panoocc", "opus", "cotr"}
            or config["arm"] not in {"gt_only", "gt_virtual"}
            or config["world_size"] != 8 or config["batch_per_rank"] != 1
            or config["seed"] != 0 or config["total_steps"] != 100000
            or config["val_interval"] != 2000 or config["sampling"] != "balanced"):
        raise ValueError("Only the authorized paired occupancy 100K balanced protocol is supported")
    if (not isinstance(config.get("prepared_inputs", False), bool)
            or (config.get("prepared_inputs") and config["model"] != "panoocc")):
        raise ValueError("Formal prepared inputs are qualified only for PanoOcc")
    if config["model"] in {"occformer", "cotr"} and config["backbone_lr_mult"] != 1:
        raise ValueError("OccFormer and COTR require a uniform learning rate")
    if not (0 < config["min_lr"] <= config["lr"] and 0 < config["warmup_lr"] <= config["lr"]):
        raise ValueError("Invalid learning-rate bounds")
    if (not 0 < config["warmup_steps"] < config["total_steps"]
            or not 0 < config["backbone_lr_mult"] <= 1 or config["clip_norm"] <= 0
            or config["weight_decay"] < 0):
        raise ValueError("Invalid optimization settings")
    if len(config["pretrained_sha256"]) != 64:
        raise ValueError("A frozen pretrained SHA256 is required")
    for key in ("pretrained", "infos", "upstream", "output", "campaign_root"):
        if not Path(config[key]).is_absolute():
            raise ValueError(f"Absolute path required: {key}")
    return config


def runtime_script(family):
    return "gaussian_runtime.sh" if family == "gaussianformer" else "runtime.sh"


def optimizer_groups(model, family):
    if family == "occformer":
        import torch
        norm_types = (torch.nn.modules.batchnorm._NormBase, torch.nn.LayerNorm,
                      torch.nn.GroupNorm, torch.nn.modules.instancenorm._InstanceNorm)
        norm_ids = {id(p) for module in model.modules() if isinstance(module, norm_types)
                    for p in module.parameters(recurse=False)}
        no_decay_keys = ("query_embed", "query_feat", "level_embed", "absolute_pos_embed",
                         "relative_position_bias_table")
        decay, no_decay = [], []
        for name, param in model.named_parameters():
            if param.requires_grad:
                group = no_decay if id(param) in norm_ids or any(k in name for k in no_decay_keys) else decay
                group.append(param)
        # Both scheduler groups have the same LR; only native weight decay differs.
        return [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}]
    slow, other = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        reduced = name.startswith(("img_backbone.", "forward_projection.img_backbone."))
        if family in {"sparseocc", "opus"} and "sampling_offset" in name:
            reduced = True
        (slow if reduced else other).append(param)
    return [{"params": slow}, {"params": other}]


def training_loss(losses):
    """Preserve native loss names and list-valued auxiliary head reductions."""
    import torch
    values = []
    for name, value in losses.items():
        if "loss" not in name:
            continue
        if torch.is_tensor(value):
            values.append(value.mean())
        elif isinstance(value, (tuple, list)) and value and all(torch.is_tensor(v) for v in value):
            values.append(sum(v.mean() for v in value))
        else:
            raise TypeError(f"Unsupported native loss value: {name}")
    if not values:
        raise ValueError("Native model returned no training loss")
    return sum(values)


def learning_rates(config, consumed_steps):
    """LR for the next update; native cosine spans the entire declared budget."""
    if not 0 <= consumed_steps <= config["total_steps"]:
        raise ValueError("Scheduler position is outside the experiment")
    rates = []
    for peak in (config["lr"] * config["backbone_lr_mult"], config["lr"]):
        if consumed_steps < config["warmup_steps"]:
            lr = config["warmup_lr"] + (peak - config["warmup_lr"]) * consumed_steps / config["warmup_steps"]
        else:
            lr = config["min_lr"] + (peak - config["min_lr"]) * (
                1 + math.cos(math.pi * consumed_steps / config["total_steps"])) / 2
        rates.append(lr)
    return rates


def stc_depth_bin_mismatch(key, source, target, source_bins, target_bins):
    """Allow only known depth-bin axes to differ from the detection initializer."""
    prefix = "forward_projection.img_view_transformer.depth_net."
    if not key.startswith(prefix) or source_bins == target_bins:
        return False
    suffix = key.removeprefix(prefix)
    source, target = tuple(source), tuple(target)
    if suffix.startswith("cost_volumn_net."):
        if len(source) == 1:
            return source == (source_bins,) and target == (target_bins,)
        return source == (source_bins, source_bins, 3, 3) and target == (target_bins, target_bins, 3, 3)
    if suffix in {"depth_conv.0.conv1.weight", "depth_conv.0.downsample.weight"}:
        return (len(source) == len(target) == 4 and source[0] == target[0]
                and source[2:] == target[2:] and source[1] - source_bins == target[1] - target_bins > 0)
    if suffix in {"depth_conv.4.weight", "depth_conv.4.bias"}:
        return (source[0] == source_bins and target[0] == target_bins and source[1:] == target[1:])
    return False


def load_initialization(model, path, family="tpvformer"):
    """Load compatible upstream image/depth weights, never a task-trained OCC head."""
    import torch
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    state = loaded.get("state_dict", loaded)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    own = model.state_dict()
    if family in {"occformer", "panoocc"}:
        # R50 uses ImageNet keys; PanoOcc uses the FCOS3D R101-DCN image tower.
        if family == "occformer":
            state = {("img_backbone." + key if "img_backbone." + key in own else key): value
                     for key, value in state.items()}
        required = {k for k in own if k.startswith("img_backbone.")
                    and not k.endswith("num_batches_tracked")}
        selected = {k: v for k, v in state.items() if k.startswith("img_backbone.") and k in own}
        if not required or required - selected.keys():
            raise ValueError(f"Incomplete {family} image backbone: {sorted(required - selected.keys())[:10]}")
        for key, value in selected.items():
            if value.shape != own[key].shape:
                raise ValueError(f"{family} pretrained shape mismatch: {key}")
        model.load_state_dict(selected, strict=False)
        return dict(loaded_keys=len(selected), loaded_numel=sum(v.numel() for v in selected.values()),
                    scope=("FCOS3D R101-DCN image backbone; remaining layers seed0" if family == "panoocc"
                           else "ImageNet R50 image backbone; remaining layers seed0"))
    if family in {"gaussianformer", "sparseocc", "opus"}:
        # SparseOcc's nuImages checkpoint names the detector tower `backbone`.
        # Both native necks differ from the initializer; never load an OCC head.
        if family in {"sparseocc", "opus"}:
            state = {("img_backbone." + k.removeprefix("backbone.")
                      if k.startswith("backbone.") else k): v for k, v in state.items()}
        required = {k for k in own if k.startswith("img_backbone.")
                    and not k.endswith("num_batches_tracked")}
        selected = {k: v for k, v in state.items() if k.startswith("img_backbone.") and k in own}
        if not required or required - selected.keys():
            raise ValueError(f"Incomplete {family} image backbone: {sorted(required - selected.keys())[:10]}")
        for key, value in selected.items():
            if value.shape != own[key].shape:
                raise ValueError(f"{family} pretrained shape mismatch: {key}")
        model.load_state_dict(selected, strict=False)
        return dict(loaded_keys=len(selected), loaded_numel=sum(v.numel() for v in selected.values()),
                    scope=("FCOS3D R101-DCN image backbone; Gaussian neck/lifter/encoder/head seed0"
                           if family == "gaussianformer" else
                           f"nuImages R50 image backbone; {family} neck/decoder/head seed0"))
    if family == "cotr":
        # The verified BEVDet mirror may carry STCOcc's prefix; tensor values
        # are unchanged. Its 2-D BEV encoder and detection head are not reused.
        state = {k.removeprefix("forward_projection."): v for k, v in state.items()}
        towers = ("img_backbone.", "img_neck.", "img_view_transformer.")
        required = {k for k in own if k.startswith(towers) and not k.endswith("num_batches_tracked")}
        selected = {k: v for k, v in state.items()
                    if k.startswith(towers) and k in own and own[k].shape == v.shape}
        output = "img_view_transformer.depth_net.depth_conv.4.weight"
        bins = (state[output].shape[0], own[output].shape[0]) if output in state and output in own else (0, 0)
        new_depth = {k for k in required - selected.keys() if k in state
                     and stc_depth_bin_mismatch("forward_projection." + k, state[k].shape, own[k].shape, *bins)}
        # BEVDet projects to 80 context channels; native COTR uses 32. Keep
        # this task-specific projection seeded, not sliced from the initializer.
        context_shapes = {"weight": ((80, 256, 1, 1), (32, 256, 1, 1)), "bias": ((80,), (32,))}
        new_context = set()
        for suffix, (before, after) in context_shapes.items():
            key = "img_view_transformer.depth_net.context_conv." + suffix
            if key in state and key in own and tuple(state[key].shape) == before and tuple(own[key].shape) == after:
                new_context.add(key)
        if not required or required - selected.keys() - new_depth - new_context:
            missing = sorted(required - selected.keys() - new_depth - new_context)
            raise ValueError(f"Incomplete COTR image/stereo initializer: {missing[:10]}")
        model.load_state_dict(selected, strict=False)
        return dict(loaded_keys=len(selected), loaded_numel=sum(v.numel() for v in selected.values()),
                    depth_bins=dict(source=bins[0], target=bins[1]), seed_initialized_depth_keys=sorted(new_depth),
                    seed_initialized_context_keys=sorted(new_context),
                    scope="BEVDet R50 image/neck/stereo tower; changed depth-bin/context, 3-D BEV and OCC layers seed0")
    if family == "fbocc":
        prefixes = ("img_backbone.", "img_neck.", "depth_net.")
        required = {k for k in own if k.startswith(prefixes)
                    and not k.endswith("num_batches_tracked")}
        selected = {k: v for k, v in state.items() if k.startswith(prefixes) and k in own}
        if not required or required - selected.keys():
            raise ValueError(f"Incomplete FB-OCC image/depth initializer: {sorted(required - selected.keys())[:10]}")
        for key, value in selected.items():
            if value.shape != own[key].shape:
                raise ValueError(f"FB-OCC pretrained shape mismatch: {key}")
        model.load_state_dict(selected, strict=False)
        # The disabled native branch still uses its empty camera allocation in forward.
        inactive = []
        with torch.no_grad():
            for name, module in model.named_modules():
                if getattr(module, "use_cams_embeds", None) is False and hasattr(module, "cams_embeds"):
                    module.cams_embeds.zero_()
                    inactive.append(name + ".cams_embeds")
        return dict(loaded_keys=len(selected), loaded_numel=sum(v.numel() for v in selected.values()),
                    inactive_camera_embeddings=inactive,
                    scope="official FB-OCC image backbone, neck and depth net; OCC/fusion layers seed0")
    if family == "stcocc":
        prefix = "forward_projection."
        # BEVDet's 2-D BEV encoder differs from STCOcc's 3-D encoder. Require
        # the complete camera/stereo tower and record other incompatible tensors.
        towers = tuple(prefix + s for s in ("img_backbone.", "img_neck.", "img_view_transformer."))
        selected = {k: v for k, v in state.items()
                    if k.startswith(prefix) and k in own and own[k].shape == v.shape}
        required = {k for k in own if k.startswith(towers) and not k.endswith("num_batches_tracked")}
        output = prefix + "img_view_transformer.depth_net.depth_conv.4.weight"
        bins = (state[output].shape[0], own[output].shape[0]) if output in state and output in own else (0, 0)
        new_depth = {k for k in required - selected.keys() if k in state
                     and stc_depth_bin_mismatch(k, state[k].shape, own[k].shape, *bins)}
        if required - selected.keys() - new_depth:
            raise ValueError(f"Incomplete STCOcc forward projection: {sorted(required - selected.keys() - new_depth)[:10]}")
        if not required or not selected:
            raise ValueError("Incompatible STCOcc forward-projection initializer")
        model.load_state_dict(selected, strict=False)
        return dict(loaded_keys=len(selected), loaded_numel=sum(v.numel() for v in selected.values()),
                    depth_bins=dict(source=bins[0], target=bins[1]), seed_initialized_depth_keys=sorted(new_depth),
                    shape_mismatches={k: dict(source=list(v.shape), target=list(own[k].shape))
                                      for k, v in state.items() if k.startswith(prefix) and k in own and k not in selected},
                    uninitialized_forward_keys=sorted(k for k in own if k.startswith(prefix) and k not in selected),
                    scope="upstream BEVDet image tower and compatible depth/forward layers; changed depth-bin and OCC layers seed0")
    if family not in {"tpvformer", "surroundocc"}:
        raise ValueError(f"Unsupported formal initializer: {family}")
    prefixes = ("img_backbone.", "img_neck.") if family == "tpvformer" else ("img_backbone.",)
    selected = {}
    for key, value in state.items():
        if key.startswith(prefixes) and key in own:
            if value.shape != own[key].shape:
                raise ValueError(f"Pretrained shape mismatch: {key}")
            selected[key] = value
    required = {k for k in own if k.startswith(prefixes)
                and not k.endswith("num_batches_tracked")}
    if required - selected.keys():
        raise ValueError(f"Incomplete pretrained image tower: {sorted(required - selected.keys())[:10]}")
    if not selected:
        raise ValueError("Empty pretrained image tower")
    model.load_state_dict(selected, strict=False)
    return dict(loaded_keys=len(selected), loaded_numel=sum(v.numel() for v in selected.values()),
                scope=("FCOS3D R101-DCN image backbone and FPN only; OCC head seed0 initialization"
                       if family == "tpvformer" else
                       "FCOS3D R101-DCN image backbone only; 512-channel FPN and OCC head seed0"))


def merge_evaluation(expected_ids, shards):
    expected_ids = list(expected_ids)
    if len(shards) != 8 or {s["rank"] for s in shards} != set(range(8)):
        raise ValueError("Evaluation requires eight unique ranks")
    metric = OccupancyMetrics(expected_ids)
    indices = []
    for shard in shards:
        ids, own_indices = shard["frame_ids"], shard["indices"]
        if (shard["status"] != "complete" or shard["world_size"] != 8
                or len(ids) != len(own_indices) or len(ids) != len(set(ids))
                or metric.seen.intersection(ids) or not set(ids) <= metric.expected):
            raise ValueError("Invalid or duplicate evaluation coverage")
        if any(not 0 <= i < len(expected_ids) for i in own_indices):
            raise ValueError("Evaluation index out of bounds")
        if set(ids) != {expected_ids[i] for i in own_indices}:
            raise ValueError("Evaluation index/identity mismatch")
        matrix = np.asarray(shard["confusion_matrix"], dtype=np.int64)
        if (matrix.shape != metric.matrix.shape or (matrix < 0).any()
                or int(matrix.sum()) != shard["valid_voxels"]):
            raise ValueError("Malformed evaluation confusion matrix")
        metric.matrix += matrix
        metric.valid_voxels += shard["valid_voxels"]
        metric.seen.update(ids)
        indices.extend(own_indices)
    if sorted(indices) != list(range(len(expected_ids))):
        raise ValueError("Missing or repeated evaluation indices")
    return dict(metric.result(), world_size=8, indices=sorted(indices), duplicates=0, missing=0)


def select_best(rows):
    if not rows or len({r["step"] for r in rows}) != len(rows):
        raise ValueError("Empty or repeated validation candidates")
    target_counts = np.asarray(rows[0]["confusion_matrix"]).sum(axis=1)
    for row in rows:
        if (row["status"] != "complete" or row["samples"] != 1620 or row["world_size"] != 8
                or not np.array_equal(np.asarray(row["confusion_matrix"]).sum(axis=1), target_counts)
                or row["semantic_miou"] is None
                or not math.isfinite(row["semantic_miou"])):
            raise ValueError("Incomplete or inconsistent validation candidate")
    return max(rows, key=lambda r: (r["semantic_miou"], -r["step"]))


def check_full_state(manifest, identity, directory):
    if (manifest.get("status") != "complete" or manifest.get("contract_sha256") != identity
            or manifest.get("world_size") != 8 or len(manifest.get("ranks", [])) != 8
            or {r["rank"] for r in manifest["ranks"]} != set(range(8))):
        raise ValueError("Incomplete or incompatible full-state checkpoint")
    for rank in manifest["ranks"]:
        path = Path(directory) / f"rank_{rank['rank']}.pth"
        if rank["bytes"] <= 0 or not path.is_file() or path.stat().st_size != rank["bytes"]:
            raise ValueError("Missing or truncated rank checkpoint")
