"""Modified from https://github.com/huggingface/diffusers/blob/main/examples/text_to_image/train_text_to_image.py
"""
#!/usr/bin/env python
# coding=utf-8
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and

import argparse
import contextlib
import gc
import hashlib
import json
import logging
import math
import os
import pickle
import random
import shutil
import sys
from collections import deque
from typing import Any

import accelerate
import diffusers
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import torchvision.transforms.functional as TF
import transformers
from accelerate import (Accelerator, DistributedDataParallelKwargs,
                        FullyShardedDataParallelPlugin)
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import DDIMScheduler, FlowMatchEulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (EMAModel,
                                      compute_density_for_timestep_sampling,
                                      compute_loss_weighting_for_sd3)
from diffusers.utils import check_min_version, deprecate, is_wandb_available
from diffusers.utils.torch_utils import is_compiled_module
from einops import rearrange
from omegaconf import OmegaConf
from packaging import version
from PIL import Image
from torch.utils.data import RandomSampler
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from torchvision.utils import make_grid, save_image
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from transformers.utils import ContextManagers

import datasets

current_file_path = os.path.abspath(__file__)
project_roots = [os.path.dirname(current_file_path), os.path.dirname(os.path.dirname(current_file_path)), os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))]
for project_root in project_roots:
    sys.path.insert(0, project_root) if project_root not in sys.path else None

from videox_fun.data.bucket_sampler import (ASPECT_RATIO_512,
                                            ASPECT_RATIO_RANDOM_CROP_512,
                                            ASPECT_RATIO_RANDOM_CROP_PROB,
                                            AspectRatioBatchImageVideoSampler,
                                            RandomSampler, get_closest_ratio)
from videox_fun.data.dataset_image_video import (ImageVideoControlDataset,
                                                 ImageVideoDataset,
                                                 ImageVideoSampler,
                                                 get_random_mask,
                                                 process_pose_file,
                                                 process_pose_params)
from videox_fun.models import (AutoencoderKLWan3_8, CLIPModel,
                               Wan2_2Transformer3DModel, WanT5EncoderModel,
                               )
from videox_fun.pipeline import WanFunControlPipeline
from videox_fun.utils.detail_refinement import (
    SigmaGateConfig,
    low_sigma_flow_loss_weights,
    reconstruct_clean_latents,
    scalar_sigma_gate_from_batch,
    spatial_gradient_l1_loss,
    spatial_laplacian_l1_loss,
)
from videox_fun.utils.discrete_sampler import (
    DiscreteSampling,
    LowSigmaMixtureSampling,
    StratifiedSigmaSampling,
)
from videox_fun.utils.lora_utils import (create_network, merge_lora,
                                         unmerge_lora)
from videox_fun.utils.utils import (get_image_to_video_latent,
                                    get_video_to_video_latent,
                                    save_videos_grid)

if is_wandb_available():
    import wandb


def filter_kwargs(cls, kwargs):
    import inspect
    sig = inspect.signature(cls.__init__)
    valid_params = set(sig.parameters.keys()) - {"self", "cls"}
    return {k: v for k, v in kwargs.items() if k in valid_params}


TRANSFORMER_CLASSES = {"Wan2_2Transformer3DModel": Wan2_2Transformer3DModel}

VAE_CLASSES = {"AutoencoderKLWan3_8": AutoencoderKLWan3_8}


def get_transformer_class(name):
    if name not in TRANSFORMER_CLASSES:
        raise ValueError(f"Unsupported transformer_class={name}. Choices: {sorted(TRANSFORMER_CLASSES)}")
    return TRANSFORMER_CLASSES[name]


def get_vae_class(name):
    if name not in VAE_CLASSES:
        raise ValueError(f"Unsupported vae_class={name}. Choices: {sorted(VAE_CLASSES)}")
    return VAE_CLASSES[name]


def parse_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"0", "false", "no", "off"}


def sanitize_tracker_config(config):
    sanitized = {}
    for key, value in config.items():
        if value is None:
            sanitized[key] = "None"
        elif isinstance(value, (list, tuple, dict, set)):
            sanitized[key] = json.dumps(value, sort_keys=True)
        else:
            sanitized[key] = value
    return sanitized


LORA_PARAMETER_GROUPS = (
    "self_attn",
    "cross_attn",
    "ffn",
    "register_cross_view",
)
FULL_FINETUNE_CONTROL_MODULES = (
    "occ_side_adapter",
    "occ_side_gates",
    "box_side_adapter",
    "box_side_gates",
    "register_cross_view",
    "cross_view_attn",
    "learnable_full_ref",
    "view_embedding",
    "ref_conv",
)
FORBIDDEN_DETAIL_LORA_PATHS = (
    "side_adapter",
    "side_gates",
    "cross_view_attn",
    "learnable_full_ref",
    "view_embedding",
    "ref_conv",
)


def classify_lora_parameter(name):
    if "register_cross_view" in name:
        return "register_cross_view"
    matches = tuple(
        group_name
        for group_name in ("self_attn", "cross_attn", "ffn")
        if group_name in name
    )
    if len(matches) > 1:
        raise ValueError(f"LoRA parameter name matches multiple groups: name={name}, matches={matches}")
    return matches[0] if matches else "other"


def build_lora_optimizer_groups(
    lora_network,
    default_learning_rate,
    self_attn_learning_rate=None,
    cross_attn_learning_rate=None,
    ffn_learning_rate=None,
    register_cross_view_learning_rate=None,
    weight_decay=0.0,
    strict_groups=False,
):
    learning_rates = {
        "self_attn": self_attn_learning_rate,
        "cross_attn": cross_attn_learning_rate,
        "ffn": ffn_learning_rate,
        "register_cross_view": register_cross_view_learning_rate,
        "other": default_learning_rate,
    }
    grouped_parameters = {group_name: [] for group_name in (*LORA_PARAMETER_GROUPS, "other")}
    grouped_names = {group_name: [] for group_name in grouped_parameters}

    for name, parameter in lora_network.named_parameters():
        if not parameter.requires_grad:
            continue
        group_name = classify_lora_parameter(name)
        grouped_parameters[group_name].append(parameter)
        grouped_names[group_name].append(name)

    if strict_groups and grouped_names["other"]:
        raise RuntimeError(
            "Strict LoRA grouping found unclassified parameters: "
            f"{grouped_names['other'][:12]}"
        )

    optimizer_groups = []
    group_summary = {}
    for group_name, parameters in grouped_parameters.items():
        if not parameters:
            continue
        learning_rate = learning_rates[group_name]
        if learning_rate is None:
            learning_rate = default_learning_rate
        optimizer_groups.append(
            {
                "params": parameters,
                "lr": learning_rate,
                "weight_decay": weight_decay,
                "group_name": f"lora_{group_name}",
            }
        )
        group_summary[group_name] = {
            "tensors": len(parameters),
            "parameters": sum(parameter.numel() for parameter in parameters),
            "learning_rate": float(learning_rate),
            "sample_names": grouped_names[group_name][:4],
        }
    return optimizer_groups, group_summary


def compute_lora_group_gradient_norms(lora_network) -> dict[str, float]:
    """Compute pre-clip L2 gradient norms for each trainable LoRA group."""

    squared_norms = {group_name: 0.0 for group_name in LORA_PARAMETER_GROUPS}
    for name, parameter in lora_network.named_parameters():
        if not parameter.requires_grad or parameter.grad is None:
            continue
        group_name = classify_lora_parameter(name)
        if group_name not in squared_norms:
            continue
        gradient = parameter.grad.detach().float()
        squared_norms[group_name] += float(torch.sum(gradient * gradient).item())
    return {
        group_name: math.sqrt(squared_norm)
        for group_name, squared_norm in squared_norms.items()
    }


def snapshot_lora_group_parameters(
    lora_network,
    max_elements_per_group: int,
) -> dict[str, list[tuple[str, torch.Tensor]]]:
    """Snapshot a bounded, group-wide parameter sample for update auditing."""

    if max_elements_per_group <= 0:
        return {group_name: [] for group_name in LORA_PARAMETER_GROUPS}
    grouped_parameters: dict[str, list[tuple[str, torch.nn.Parameter]]] = {
        group_name: [] for group_name in LORA_PARAMETER_GROUPS
    }
    for name, parameter in lora_network.named_parameters():
        if not parameter.requires_grad:
            continue
        group_name = classify_lora_parameter(name)
        if group_name not in grouped_parameters:
            continue
        grouped_parameters[group_name].append((name, parameter))

    snapshots: dict[str, list[tuple[str, torch.Tensor]]] = {
        group_name: [] for group_name in LORA_PARAMETER_GROUPS
    }
    for group_name, group_parameters in grouped_parameters.items():
        if not group_parameters:
            continue
        base_count, remainder = divmod(
            max_elements_per_group,
            len(group_parameters),
        )
        for parameter_index, (name, parameter) in enumerate(group_parameters):
            count = base_count + int(parameter_index < remainder)
            count = min(count, parameter.numel())
            if count <= 0:
                continue
            sample = parameter.detach().reshape(-1)[:count].float().cpu().clone()
            snapshots[group_name].append((name, sample))
    return snapshots


def compute_lora_group_sampled_update_norms(
    lora_network,
    snapshots: dict[str, list[tuple[str, torch.Tensor]]],
) -> dict[str, float]:
    """Measure post-step deltas over the bounded parameter audit samples."""

    parameters = dict(lora_network.named_parameters())
    update_norms: dict[str, float] = {}
    for group_name, group_snapshots in snapshots.items():
        squared_norm = 0.0
        for name, before in group_snapshots:
            parameter = parameters[name]
            after = parameter.detach().reshape(-1)[: before.numel()].float().cpu()
            delta = after - before
            squared_norm += float(torch.sum(delta * delta).item())
        update_norms[group_name] = math.sqrt(squared_norm)
    return update_norms


def build_full_finetune_optimizer_groups(
    transformer: torch.nn.Module,
    backbone_learning_rate: float,
    control_learning_rate: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped_parameters = {"backbone": [], "control": []}
    grouped_names = {"backbone": [], "control": []}

    for name, parameter in transformer.named_parameters():
        if not parameter.requires_grad:
            continue
        group_name = (
            "control"
            if any(module_name in name for module_name in FULL_FINETUNE_CONTROL_MODULES)
            else "backbone"
        )
        grouped_parameters[group_name].append(parameter)
        grouped_names[group_name].append(name)

    optimizer_groups = []
    summary = {}
    learning_rates = {
        "backbone": backbone_learning_rate,
        "control": control_learning_rate,
    }
    for group_name, parameters in grouped_parameters.items():
        if not parameters:
            continue
        optimizer_groups.append(
            {
                "params": parameters,
                "lr": learning_rates[group_name],
                "group_name": f"full_{group_name}",
            }
        )
        summary[group_name] = {
            "tensors": len(parameters),
            "parameters": sum(parameter.numel() for parameter in parameters),
            "learning_rate": float(learning_rates[group_name]),
            "sample_names": grouped_names[group_name][:8],
        }

    if not grouped_parameters["backbone"]:
        raise RuntimeError("Full fine-tuning found no trainable Wan Transformer backbone parameters.")
    return optimizer_groups, summary


def inspect_lora_checkpoint(path):
    if not path.endswith(".safetensors"):
        raise ValueError(
            "Strict Stage Detail initialization requires a .safetensors LoRA checkpoint."
        )
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        metadata = checkpoint.metadata() or {}
    return keys, metadata


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_expanded_lora_checkpoint(lora_network, path, load_info):
    checkpoint_keys, metadata = inspect_lora_checkpoint(path)
    network_keys = set(lora_network.state_dict())
    loaded_keys = checkpoint_keys & network_keys
    checkpoint_self_attn_keys = {
        key for key in checkpoint_keys if "self_attn" in key
    }
    missing_self_attn_keys = {
        key for key in load_info.missing_keys if "self_attn" in key
    }
    disallowed_missing_keys = {
        key
        for key in load_info.missing_keys
        if "cross_attn" not in key and "ffn" not in key
    }

    if not checkpoint_self_attn_keys:
        raise RuntimeError(
            f"Stage Detail LoRA checkpoint has no self-attention tensors: {path}"
        )
    if missing_self_attn_keys:
        raise RuntimeError(
            "Stage Detail failed to inherit all self-attention LoRA tensors. "
            f"Missing examples: {sorted(missing_self_attn_keys)[:12]}"
        )
    if disallowed_missing_keys:
        raise RuntimeError(
            "Stage Detail expanded LoRA has missing keys outside new cross-attention/FFN modules. "
            f"Examples: {sorted(disallowed_missing_keys)[:12]}"
        )
    if load_info.unexpected_keys:
        raise RuntimeError(
            "Stage Detail LoRA checkpoint contains unexpected keys. "
            f"Examples: {load_info.unexpected_keys[:12]}"
        )
    if not checkpoint_self_attn_keys.issubset(loaded_keys):
        unloaded_self_attn_keys = checkpoint_self_attn_keys - loaded_keys
        raise RuntimeError(
            "Stage Detail did not map all checkpoint self-attention tensors into the expanded network. "
            f"Examples: {sorted(unloaded_self_attn_keys)[:12]}"
        )

    return {
        "checkpoint_tensor_count": len(checkpoint_keys),
        "loaded_tensor_count": len(loaded_keys),
        "loaded_self_attn_tensor_count": len(checkpoint_self_attn_keys),
        "new_cross_attn_ffn_tensor_count": len(load_info.missing_keys),
        "metadata": metadata,
    }


def validate_stage_transformer_checkpoint_load(missing_keys, unexpected_keys):
    """Reject structural checkpoint drift while allowing separately loaded LoRA keys."""

    disallowed_unexpected = [
        key for key in unexpected_keys if not key.startswith("lora_network.")
    ]
    if missing_keys or disallowed_unexpected:
        raise RuntimeError(
            "Stage transformer checkpoint is incompatible with the configured model. "
            f"missing={list(missing_keys)[:12]}, "
            f"unexpected={disallowed_unexpected[:12]}"
        )
    return {
        "missing_key_count": 0,
        "separate_lora_key_count": len(unexpected_keys) - len(disallowed_unexpected),
        "disallowed_unexpected_key_count": len(disallowed_unexpected),
    }


def audit_lora_only_trainables(transformer, required_lora_groups):
    native_trainable_names = []
    lora_trainable_names = []
    for name, parameter in transformer.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("lora_network."):
            lora_trainable_names.append(name)
        else:
            native_trainable_names.append(name)

    if native_trainable_names:
        raise RuntimeError(
            "Strict LoRA-only training found native trainable parameters: "
            f"{native_trainable_names[:12]}"
        )

    forbidden_lora_names = [
        name
        for name in lora_trainable_names
        if any(forbidden_path in name for forbidden_path in FORBIDDEN_DETAIL_LORA_PATHS)
    ]
    if forbidden_lora_names:
        raise RuntimeError(
            "Strict LoRA-only training found forbidden structure/control LoRA parameters: "
            f"{forbidden_lora_names[:12]}"
        )

    observed_groups = {
        classify_lora_parameter(name)
        for name in lora_trainable_names
    }
    missing_groups = set(required_lora_groups) - observed_groups
    if missing_groups:
        raise RuntimeError(
            f"Strict LoRA-only training is missing required groups: {sorted(missing_groups)}. "
            f"Observed groups: {sorted(observed_groups)}"
        )
    unexpected_groups = observed_groups - set(required_lora_groups)
    if unexpected_groups:
        raise RuntimeError(
            f"Strict LoRA-only training found unexpected groups: {sorted(unexpected_groups)}. "
            f"Required groups: {sorted(required_lora_groups)}"
        )
    if "other" in observed_groups:
        raise RuntimeError(
            "Strict LoRA-only training found unclassified LoRA parameters. "
            f"Examples: {[name for name in lora_trainable_names if classify_lora_parameter(name) == 'other'][:12]}"
        )
    return {
        "trainable_tensors": len(lora_trainable_names),
        "trainable_parameters": sum(
            parameter.numel()
            for name, parameter in transformer.named_parameters()
            if parameter.requires_grad and name.startswith("lora_network.")
        ),
        "groups": sorted(observed_groups),
        "sample_names": lora_trainable_names[:12],
    }


def linear_decay(initial_value, final_value, total_steps, current_step):
    if current_step >= total_steps:
        return final_value
    current_step = max(0, current_step)
    step_size = (final_value - initial_value) / total_steps
    current_value = initial_value + step_size * current_step
    return current_value


def summarize_batch_value(value, max_items=8):
    if value is None:
        return "NA"
    if torch.is_tensor(value):
        flat = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, np.ndarray):
        flat = value.reshape(-1).tolist()
    elif isinstance(value, (list, tuple)):
        flat = list(value)
    else:
        return str(value)
    items = [
        str(int(item))
        if isinstance(item, (int, np.integer, float, np.floating)) and float(item).is_integer()
        else str(item)
        for item in flat[:max_items]
    ]
    suffix = "" if len(flat) <= max_items else f",...(+{len(flat) - max_items})"
    return "[" + ",".join(items) + suffix + "]"


def summarize_prompt_batch(value, max_chars=120):
    if value is None:
        return {"empty_ratio": float("nan"), "values": "NA"}
    if isinstance(value, str):
        texts = [value]
    elif isinstance(value, (list, tuple)):
        texts = [str(item) for item in value]
    else:
        texts = [str(value)]

    if len(texts) == 0:
        return {"empty_ratio": float("nan"), "values": "[]"}

    empty_count = sum(1 for item in texts if item.strip() == "")
    preview_items = []
    for item in texts[:2]:
        compact = " ".join(item.split())
        if len(compact) > max_chars:
            compact = compact[:max_chars] + "..."
        preview_items.append(compact if compact else "<empty>")
    suffix = "" if len(texts) <= 2 else f",...(+{len(texts) - 2})"
    return {
        "empty_ratio": empty_count / len(texts),
        "values": "[" + " | ".join(preview_items) + suffix + "]",
    }


def summarize_tensor_stats(value, max_items=4):
    if value is None:
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan"), "values": "NA"}
    tensor = value.detach().float().cpu().reshape(-1)
    if tensor.numel() == 0:
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan"), "values": "[]"}
    values = tensor[:max_items].tolist()
    values_text = "[" + ",".join(f"{item:.4g}" for item in values)
    if tensor.numel() > max_items:
        values_text += f",...(+{tensor.numel() - max_items})"
    values_text += "]"
    return {
        "mean": float(tensor.mean().item()),
        "min": float(tensor.min().item()),
        "max": float(tensor.max().item()),
        "values": values_text,
    }


def summarize_sigma_loss_bins(sigmas, losses, bins=((0.0, 0.3), (0.3, 0.7), (0.7, 1.01))):
    sigma_tensor = sigmas.detach().float().cpu().reshape(-1)
    loss_tensor = losses.detach().float().cpu().reshape(-1)
    if sigma_tensor.numel() != loss_tensor.numel():
        raise ValueError(
            f"sigma/loss size mismatch: {sigma_tensor.numel()} sigmas vs {loss_tensor.numel()} losses"
        )

    stats = {}
    for lower, upper in bins:
        name = f"{lower:g}_{upper:g}"
        mask = (sigma_tensor >= lower) & (sigma_tensor < upper)
        count = int(mask.sum().item())
        stats[name] = {
            "count": count,
            "loss_sum": float(loss_tensor[mask].sum().item()) if count > 0 else 0.0,
        }
    return stats


def format_sigma_bin_losses(bin_sums, bin_counts):
    parts = []
    for name in sorted(bin_counts.keys()):
        count = int(bin_counts[name])
        if count <= 0:
            parts.append(f"{name}:nan/0")
        else:
            parts.append(f"{name}:{bin_sums[name] / count:.6g}/{count}")
    return "[" + ",".join(parts) + "]"


def load_checkpoint_state_dict(path):
    if os.path.isdir(path):
        index_path = os.path.join(path, "diffusion_pytorch_model.safetensors.index.json")
        if os.path.exists(index_path):
            from safetensors.torch import load_file

            with open(index_path, "r", encoding="utf-8") as file:
                index = json.load(file)
            weight_map = index.get("weight_map", {})
            shard_names = sorted(set(weight_map.values()))
            state_dict = {}
            for shard_name in shard_names:
                shard_path = os.path.join(path, shard_name)
                if not os.path.exists(shard_path):
                    raise FileNotFoundError(f"Missing checkpoint shard: {shard_path}")
                state_dict.update(load_file(shard_path))
            return state_dict
        candidate_paths = [
            os.path.join(path, "diffusion_pytorch_model.safetensors"),
            os.path.join(path, "pytorch_model.bin"),
            os.path.join(path, "model.safetensors"),
        ]
        for candidate_path in candidate_paths:
            if os.path.exists(candidate_path):
                path = candidate_path
                break
        else:
            raise FileNotFoundError(f"No supported checkpoint file found in {path}")

    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    return torch.load(path, map_location="cpu")


def uses_ref_image_condition(args) -> bool:
    return args.train_mode != "control"


def should_use_ref_clip_context(args) -> bool:
    return uses_ref_image_condition(args) and not args.disable_ref_clip_context


def apply_full_ref_source_policy(args) -> None:
    if args.train_mode == "control":
        args.add_learnable_full_ref_in_self_attention = True
        args.add_full_ref_image_in_self_attention = False
    elif args.train_mode == "normal":
        args.add_learnable_full_ref_in_self_attention = False
        args.add_full_ref_image_in_self_attention = True
    elif args.add_learnable_full_ref_in_self_attention:
        raise ValueError("--add_learnable_full_ref_in_self_attention is only valid when --train_mode=control.")


def make_ref_keep_mask(num_sequences, num_views, dropout, device, rng=None):
    if num_sequences <= 0:
        return torch.ones(0, dtype=torch.bool, device=device)
    if dropout <= 0:
        keep_sequence = np.ones(num_sequences, dtype=bool)
    elif dropout >= 1:
        keep_sequence = np.zeros(num_sequences, dtype=bool)
    elif rng is None:
        keep_sequence = np.random.choice(
            [False, True],
            size=num_sequences,
            p=[dropout, 1 - dropout],
        )
    else:
        keep_sequence = rng.choice(
            [False, True],
            size=num_sequences,
            p=[dropout, 1 - dropout],
        )
    keep = torch.as_tensor(keep_sequence, dtype=torch.bool, device=device)
    return keep.repeat_interleave(max(1, int(num_views)))


def draw_dropout(dropout, rng=None) -> bool:
    if dropout <= 0:
        return False
    if dropout >= 1:
        return True
    if rng is None:
        return bool(np.random.choice([True, False], p=[dropout, 1 - dropout]))
    return bool(rng.choice([True, False], p=[dropout, 1 - dropout]))


def configure_occ_semantic_branches(config, args):
    apply_full_ref_source_policy(args)
    if not 0 <= args.occ_full_ref_dropout <= 1:
        raise ValueError("--occ_full_ref_dropout must be in [0, 1].")
    for name in ("ref_image_dropout", "ref_latent_dropout", "ref_full_dropout", "ref_clip_dropout"):
        value = getattr(args, name)
        if not 0 <= value <= 1:
            raise ValueError(f"--{name} must be in [0, 1].")
    if not 0 <= args.box_condition_dropout <= 1:
        raise ValueError("--box_condition_dropout must be in [0, 1].")
    if args.control_occ_side_adapter and (args.control_occ_full_ref or args.control_occ_clip_context):
        raise ValueError("--control_occ_side_adapter should not be combined with old occ_full_ref/occ_clip_context branches.")
    if args.control_occ_side_adapter and args.train_mode == "control_camera_ref":
        raise ValueError("--control_occ_side_adapter expects semantic OCC control videos, not control_camera_ref mode.")
    if args.control_box_side_adapter and not args.control_occ_side_adapter:
        raise ValueError("--control_box_side_adapter currently expects --control_occ_side_adapter.")
    if args.cross_view_attn_mode == "register" and not args.enable_cross_view_attn:
        raise ValueError("--cross_view_attn_mode=register requires --enable_cross_view_attn.")
    if args.cross_view_attn_mode == "register" and not (
        args.add_learnable_full_ref_in_self_attention or args.add_full_ref_image_in_self_attention
    ):
        raise ValueError("--cross_view_attn_mode=register requires learnable or real full_ref tokens.")
    transformer_kwargs = config["transformer_additional_kwargs"]
    side_adapter_in_channels = args.side_adapter_in_channels
    transformer_kwargs["enable_cross_view_attn"] = bool(args.enable_cross_view_attn and args.cross_view_attn_mode != "none")
    transformer_kwargs["cross_view_attn_mode"] = args.cross_view_attn_mode
    transformer_kwargs["cross_view_attn_every_n"] = int(args.cross_view_attn_every_n)
    transformer_kwargs["register_cross_view_use_gate"] = bool(args.register_cross_view_use_gate)
    transformer_kwargs["register_cross_view_gate_init"] = float(args.register_cross_view_gate_init)
    transformer_kwargs["register_cross_view_with_ffn"] = bool(args.register_cross_view_with_ffn)
    enable_view_embedding = bool(args.enable_cross_view_attn and args.enable_view_embedding)
    transformer_kwargs["enable_view_embedding"] = enable_view_embedding
    transformer_kwargs["view_embedding_scale"] = float(args.view_embedding_scale)
    transformer_kwargs["num_camera_views"] = int(args.num_camera_views)
    if args.control_occ_full_ref:
        transformer_kwargs["add_occ_full_ref"] = True
        transformer_kwargs["add_ref_conv"] = True
        transformer_kwargs["in_dim_ref_conv"] = side_adapter_in_channels
    if args.control_occ_clip_context:
        transformer_kwargs["add_occ_context_adapter"] = True
        transformer_kwargs["occ_context_tokens"] = args.occ_context_tokens
        transformer_kwargs["occ_context_hidden_dim"] = args.occ_context_hidden_dim
        transformer_kwargs["occ_context_dropout"] = args.occ_context_dropout
        transformer_kwargs["in_dim_ref_conv"] = side_adapter_in_channels
    if args.add_learnable_full_ref_in_self_attention:
        transformer_kwargs["add_learnable_full_ref"] = True
        transformer_kwargs["learnable_full_ref_base_height"] = args.learnable_full_ref_base_height
        transformer_kwargs["learnable_full_ref_base_width"] = args.learnable_full_ref_base_width
        transformer_kwargs["learnable_full_ref_init_std"] = args.learnable_full_ref_init_std
        transformer_kwargs["learnable_full_ref_scale"] = args.learnable_full_ref_scale
    if uses_ref_image_condition(args):
        if args.add_full_ref_image_in_self_attention:
            transformer_kwargs["add_ref_conv"] = True
            transformer_kwargs["in_dim_ref_conv"] = side_adapter_in_channels
        if should_use_ref_clip_context(args):
            transformer_kwargs["add_ref_clip_context"] = True
    if args.control_occ_side_adapter:
        transformer_kwargs["add_occ_side_adapter"] = True
        if not (uses_ref_image_condition(args) and args.add_full_ref_image_in_self_attention):
            transformer_kwargs["add_ref_conv"] = False
        transformer_kwargs["in_dim"] = side_adapter_in_channels
        transformer_kwargs["in_channels"] = side_adapter_in_channels
        transformer_kwargs["occ_side_width"] = args.occ_side_width
        transformer_kwargs["occ_side_num_blocks"] = args.occ_side_num_blocks
        transformer_kwargs["occ_side_layers"] = args.occ_side_layers
        transformer_kwargs["occ_condition_scale"] = args.occ_condition_scale
        transformer_kwargs["occ_side_sanitize_grad"] = args.occ_side_sanitize_grad
        transformer_kwargs["occ_side_grad_clip_value"] = args.occ_side_grad_clip_value
        transformer_kwargs["occ_side_checkpointing"] = args.side_adapter_checkpointing
        transformer_kwargs["in_dim_ref_conv"] = side_adapter_in_channels
    if args.control_box_side_adapter:
        transformer_kwargs["add_box_side_adapter"] = True
        transformer_kwargs["box_side_width"] = args.box_side_width
        transformer_kwargs["box_side_num_blocks"] = args.box_side_num_blocks
        transformer_kwargs["box_side_layers"] = args.box_side_layers
        transformer_kwargs["box_condition_scale"] = args.box_condition_scale
        transformer_kwargs["box_side_sanitize_grad"] = args.box_side_sanitize_grad
        transformer_kwargs["box_side_grad_clip_value"] = args.box_side_grad_clip_value
        transformer_kwargs["box_side_checkpointing"] = args.side_adapter_checkpointing
        transformer_kwargs["in_dim_ref_conv"] = side_adapter_in_channels

    if args.trainable_modules is None:
        args.trainable_modules = []
    if args.control_occ_full_ref and "ref_conv" not in args.trainable_modules:
        args.trainable_modules.append("ref_conv")
    if args.control_occ_clip_context:
        for module_name in ("occ_context_adapter", "img_emb"):
            if module_name not in args.trainable_modules:
                args.trainable_modules.append(module_name)
    if (
        args.add_learnable_full_ref_in_self_attention
        and args.train_learnable_full_ref
        and "learnable_full_ref" not in args.trainable_modules
    ):
        args.trainable_modules.append("learnable_full_ref")
    if args.control_occ_side_adapter and not args.freeze_side_adapters:
        for module_name in ("occ_side_adapter", "occ_side_gates"):
            if module_name not in args.trainable_modules:
                args.trainable_modules.append(module_name)
    if args.control_box_side_adapter and not args.freeze_side_adapters:
        for module_name in ("box_side_adapter", "box_side_gates"):
            if module_name not in args.trainable_modules:
                args.trainable_modules.append(module_name)
    if args.enable_cross_view_attn and args.train_cross_view_native and args.cross_view_attn_mode == "row":
        for module_name in ("cross_view_attn", "norm4"):
            if module_name not in args.trainable_modules:
                args.trainable_modules.append(module_name)
    if args.enable_cross_view_attn and args.train_cross_view_native and args.cross_view_attn_mode == "register":
        if "register_cross_view" not in args.trainable_modules:
            args.trainable_modules.append("register_cross_view")
    if enable_view_embedding and "view_embedding" not in args.trainable_modules:
        args.trainable_modules.append("view_embedding")


def generate_timestep_with_lognorm(low, high, shape, device="cpu", generator=None):
    u = torch.normal(mean=0.0, std=1.0, size=shape, device=device, generator=generator)
    t = 1 / (1 + torch.exp(-u)) * (high - low) + low
    return torch.clip(t.to(torch.int32), low, high - 1)

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.18.0.dev0")

logger = get_logger(__name__, log_level="INFO")


def compact_old_resume_checkpoints(
    output_dir: str,
    resume_checkpoints_total_limit: int | None,
) -> list[str]:
    """Keep inference weights for every checkpoint but prune old DeepSpeed states."""
    if resume_checkpoints_total_limit is None:
        return []
    if resume_checkpoints_total_limit < 1:
        raise ValueError("resume_checkpoints_total_limit must be at least 1.")

    checkpoint_names = [
        name
        for name in os.listdir(output_dir)
        if name.startswith("checkpoint-") and name.split("-", 1)[1].isdigit()
    ]
    checkpoint_names.sort(key=lambda name: int(name.split("-", 1)[1]))
    compact_names = checkpoint_names[:-resume_checkpoints_total_limit]
    compacted_paths = []
    for checkpoint_name in compact_names:
        resume_state_path = os.path.join(
            output_dir,
            checkpoint_name,
            "pytorch_model",
        )
        if not os.path.isdir(resume_state_path):
            continue
        shutil.rmtree(resume_state_path)
        compacted_paths.append(resume_state_path)
    return compacted_paths
def view_order_check_enabled(args):
    env_disabled = os.environ.get("WAN22_DISABLE_VIEW_ORDER_CHECK", "").strip().lower()
    return not args.disable_view_order_check and env_disabled not in {"1", "true", "yes", "on"}


def _shape_view_count(value):
    if value is None:
        return None
    shape = tuple(value.shape) if hasattr(value, "shape") else np.shape(value)
    if len(shape) < 2:
        return None
    return int(shape[1] if len(shape) >= 6 else shape[0])


def _normalize_cam_name_batches(cam_names):
    if cam_names is None:
        return []
    if isinstance(cam_names, tuple) and all(isinstance(item, str) for item in cam_names):
        return [cam_names]
    if isinstance(cam_names, list):
        if all(isinstance(item, str) for item in cam_names):
            return [tuple(cam_names)]
        return [tuple(item) for item in cam_names if isinstance(item, (list, tuple))]
    return [tuple(cam_names)]


def repeat_prompt_embeds_per_view(prompt_embeds, num_camera_views):
    if num_camera_views <= 0:
        raise ValueError("num_camera_views must be positive.")
    if torch.is_tensor(prompt_embeds):
        return prompt_embeds.repeat_interleave(num_camera_views, dim=0)
    return [
        prompt_embed
        for prompt_embed in prompt_embeds
        for _ in range(num_camera_views)
    ]


def assert_surround_view_order(batch, context, expected_camera_names):
    expected_camera_names = tuple(expected_camera_names)
    cam_name_batches = _normalize_cam_name_batches(batch.get("cam_names"))
    for sample_idx, cam_names in enumerate(cam_name_batches):
        if cam_names != expected_camera_names:
            raise ValueError(
                f"{context}: sample {sample_idx} camera order mismatch. "
                f"expected={expected_camera_names}, got={cam_names}"
            )

    for key in ("pixel_values", "control_pixel_values", "box_control_pixel_values"):
        if key not in batch:
            continue
        view_count = _shape_view_count(batch[key])
        if view_count is not None and view_count != len(expected_camera_names):
            raise ValueError(
                f"{context}: {key} view count mismatch. "
                f"expected={len(expected_camera_names)}, got={view_count}, shape={tuple(batch[key].shape)}"
            )


def _normalize_debug_images(images):
    images = images.detach().float().cpu()
    if images.numel() == 0:
        return images
    if float(images.min().item()) < 0.0:
        images = (images + 1.0) / 2.0
    return images.clamp(0.0, 1.0)


def _first_frame_surround_grid(video_batch):
    if video_batch is None:
        return None
    if video_batch.dim() != 6:
        raise ValueError(f"Expected [B,V,F,C,H,W] debug tensor, got shape={tuple(video_batch.shape)}")
    first_frame = _normalize_debug_images(video_batch[0, :, 0])
    return make_grid(first_frame, nrow=3, padding=2)


def save_first_batch_debug_inputs(batch, output_dir):
    rows = []
    for key in ("pixel_values", "control_pixel_values", "box_control_pixel_values"):
        if key not in batch:
            continue
        grid = _first_frame_surround_grid(batch[key])
        if grid is not None:
            rows.append(grid)
    if not rows:
        return None
    debug_dir = os.path.join(output_dir, "debug_inputs")
    os.makedirs(debug_dir, exist_ok=True)
    debug_path = os.path.join(debug_dir, "train_first_batch_rgb_occ_box.png")
    save_image(torch.cat(rows, dim=1), debug_path)
    return debug_path


def count_cross_view_missing_keys(keys):
    return sum(1 for key in keys if "cross_view" in key)


def count_lora_modules(lora_network):
    if lora_network is None:
        return 0
    return sum(1 for module in lora_network.modules() if module.__class__.__name__ == "LoRAModule")


def rebase_resume_lr_scheduler(lr_scheduler: Any, accelerator: Accelerator) -> dict[str, Any]:
    """Keep the resumed LR continuous when extending a LambdaLR horizon."""
    scheduler = getattr(lr_scheduler, "scheduler", lr_scheduler)
    lr_lambdas = getattr(scheduler, "lr_lambdas", None)
    if not lr_lambdas or not all(callable(lr_lambda) for lr_lambda in lr_lambdas):
        raise ValueError(
            "--resume_rebase_lr_scheduler requires a LambdaLR-compatible scheduler."
        )

    current_lrs = [float(value) for value in scheduler.get_last_lr()]
    if len(current_lrs) != len(lr_lambdas):
        raise ValueError(
            "Scheduler LR-group mismatch while rebasing a resumed training run: "
            f"lrs={len(current_lrs)} lambdas={len(lr_lambdas)}."
        )

    is_accelerated_scheduler = hasattr(lr_scheduler, "scheduler")
    split_batches = bool(getattr(lr_scheduler, "split_batches", True))
    scheduler_steps_per_update = (
        accelerator.num_processes
        if is_accelerated_scheduler and not split_batches
        else 1
    )
    next_scheduler_step = int(scheduler.last_epoch) + scheduler_steps_per_update
    next_factors = [float(lr_lambda(next_scheduler_step)) for lr_lambda in lr_lambdas]
    if any(not math.isfinite(factor) or factor <= 0.0 for factor in next_factors):
        raise ValueError(
            "Cannot rebase the resumed scheduler because its next LR factor is "
            f"non-positive or non-finite: {next_factors}."
        )

    old_base_lrs = [float(value) for value in scheduler.base_lrs]
    rebased_base_lrs = [
        current_lr / next_factor
        for current_lr, next_factor in zip(current_lrs, next_factors)
    ]
    scheduler.base_lrs = rebased_base_lrs
    scheduler._last_lr = current_lrs
    for param_group, current_lr, base_lr in zip(
        scheduler.optimizer.param_groups,
        current_lrs,
        rebased_base_lrs,
    ):
        param_group["lr"] = current_lr
        param_group["initial_lr"] = base_lr

    return {
        "last_epoch": int(scheduler.last_epoch),
        "next_scheduler_step": next_scheduler_step,
        "scheduler_steps_per_update": scheduler_steps_per_update,
        "current_lrs": current_lrs,
        "old_base_lrs": old_base_lrs,
        "rebased_base_lrs": rebased_base_lrs,
        "next_factors": next_factors,
    }


def log_validation(vae, text_encoder, tokenizer, clip_image_encoder, transformer3d, args, config, accelerator, weight_dtype, global_step):
    try:
        logger.info("Running validation... ")

        transformer_cls = get_transformer_class(args.transformer_class)
        transformer3d_val = transformer_cls.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config['transformer_additional_kwargs'].get('transformer_subpath', 'transformer')),
            transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
        ).to(weight_dtype)
        transformer3d_val.load_state_dict(accelerator.unwrap_model(transformer3d).state_dict())
        scheduler = FlowMatchEulerDiscreteScheduler(
            **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(config['scheduler_kwargs']))
        )

        pipeline = WanFunControlPipeline(
            vae=accelerator.unwrap_model(vae).to(weight_dtype), 
            text_encoder=accelerator.unwrap_model(text_encoder),
            tokenizer=tokenizer,
            transformer=transformer3d_val,
            scheduler=scheduler,
            clip_image_encoder=clip_image_encoder,
        )
        pipeline = pipeline.to(accelerator.device)

        if args.seed is None:
            generator = None
        else:
            generator = torch.Generator(device=accelerator.device).manual_seed(args.seed)

        images = []
        for i in range(len(args.validation_prompts)):
            with torch.no_grad():
                with torch.autocast("cuda", dtype=weight_dtype):
                    video_length = int(args.video_sample_n_frames // vae.config.temporal_compression_ratio * vae.config.temporal_compression_ratio) + 1 if args.video_sample_n_frames != 1 else 1
                    input_video, input_video_mask, ref_image, clip_image = get_video_to_video_latent(args.validation_paths[i], video_length=video_length, sample_size=[args.video_sample_size, args.video_sample_size])
                    sample = pipeline(
                        args.validation_prompts[i], 
                        num_frames = video_length,
                        negative_prompt = "bad detailed",
                        height      = args.video_sample_size,
                        width       = args.video_sample_size,
                        generator   = generator, 

                        control_video = input_video,
                    ).videos
                    os.makedirs(os.path.join(args.output_dir, "sample"), exist_ok=True)
                    save_videos_grid(sample, os.path.join(args.output_dir, f"sample/sample-{global_step}-{i}.gif"))

        del pipeline
        del transformer3d_val
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

        return images
    except Exception as e:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        print(f"Eval error with info {e}")
        return None

def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--input_perturbation", type=float, default=0, help="The scale of input perturbation. Recommended 0.1."
    )
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default=None,
        help=(
            "A folder containing the training data. "
        ),
    )
    parser.add_argument(
        "--train_data_meta",
        type=str,
        default=None,
        help=(
            "A csv containing the training data. "
        ),
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help=(
            "For debugging purposes or quicker training, truncate the number of training examples to this "
            "value if set."
        ),
    )
    parser.add_argument(
        "--train_sample_indices",
        type=str,
        default=None,
        help=(
            "Comma-separated original dataset indices used for fixed-sample overfit/debug runs. "
            "Takes precedence over --max_train_samples when set."
        ),
    )
    parser.add_argument(
        "--validation_prompts",
        type=str,
        default=None,
        nargs="+",
        help=("A set of prompts evaluated every `--validation_epochs` and logged to `--report_to`."),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="sd-model-finetuned",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--random_flip",
        action="store_true",
        help="whether to randomly flip images horizontally",
    )
    parser.add_argument(
        "--use_came",
        action="store_true",
        help="whether to use came",
    )
    parser.add_argument(
        "--multi_stream",
        action="store_true",
        help="whether to use cuda multi-stream",
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=16, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--vae_mini_batch", type=int, default=32, help="mini batch size for vae."
    )
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--use_8bit_adam", action="store_true", help="Whether or not to use 8-bit Adam from bitsandbytes."
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument("--use_ema", action="store_true", help="Whether to use EMA model.")
    parser.add_argument(
        "--non_ema_revision",
        type=str,
        default=None,
        required=False,
        help=(
            "Revision of pretrained non-ema model identifier. Must be a branch, tag or git identifier of the local or"
            " remote repository specified with --pretrained_model_name_or_path."
        ),
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument(
        "--dataloader_prefetch_factor",
        type=int,
        default=None,
        help="Number of batches loaded in advance by each worker. Only used when dataloader_num_workers > 0.",
    )
    parser.add_argument(
        "--dataloader_pin_memory",
        action="store_true",
        help="Pin host memory in the training dataloader.",
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--prediction_type",
        type=str,
        default=None,
        help="The prediction_type that shall be used for training. Choose between 'epsilon' or 'v_prediction' or leave `None`. If left to `None` the default prediction type of the scheduler: `noise_scheduler.config.prediciton_type` is chosen.",
    )
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--report_model_info", action="store_true", help="Whether or not to report more info about model (such as norm, grad)."
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints are only suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_checkpoints_total_limit",
        type=int,
        default=None,
        help=(
            "Keep full DeepSpeed resume state for only the newest N checkpoints. "
            "Older checkpoint transformer weights remain available for inference."
        ),
    )
    parser.add_argument(
        "--skip_final_checkpoint",
        action="store_true",
        help="Skip the unconditional final checkpoint save; useful for short logging/profiling runs.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--resume_model_only",
        action="store_true",
        help=(
            "When resuming, load transformer/LoRA weights and sampler position only, "
            "but rebuild optimizer and scheduler states. This is useful when optimizer "
            "parameter groups changed between runs."
        ),
    )
    parser.add_argument(
        "--resume_rebase_lr_scheduler",
        action="store_true",
        help=(
            "After a full-state resume, rebase a LambdaLR scheduler so the first "
            "update under an extended max_train_steps horizon keeps the checkpoint LR."
        ),
    )
    parser.add_argument("--noise_offset", type=float, default=0, help="The scale of noise offset.")
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=5,
        help="Run validation every X epochs.",
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=2000,
        help="Run validation every X steps.",
    )
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="semantic-control-fine-tune",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
    )
    
    parser.add_argument(
        "--snr_loss", action="store_true", help="Whether or not to use snr_loss."
    )
    parser.add_argument(
        "--uniform_sampling", action="store_true", help="Whether or not to use uniform_sampling."
    )
    parser.add_argument(
        "--sigma_stratified_sampling",
        action="store_true",
        help=(
            "Sample scheduler indices from low/mid/high sigma strata. "
            "This takes precedence over --uniform_sampling."
        ),
    )
    parser.add_argument(
        "--sigma_stratified_ratios",
        type=float,
        nargs=3,
        default=(0.5, 0.25, 0.25),
        metavar=("LOW", "MID", "HIGH"),
        help="Sampling ratios for low, middle, and high sigma strata.",
    )
    parser.add_argument(
        "--sigma_stratified_low_max",
        type=float,
        default=0.3,
        help="Upper sigma boundary of the low-noise detail stratum.",
    )
    parser.add_argument(
        "--sigma_stratified_mid_max",
        type=float,
        default=0.7,
        help="Upper sigma boundary of the middle-noise stratum.",
    )
    parser.add_argument(
        "--low_sigma_mixture_sampling",
        action="store_true",
        help=(
            "Draw a configured fraction of scheduler indices from the low-sigma "
            "region and the remainder from the original uniform schedule."
        ),
    )
    parser.add_argument(
        "--low_sigma_mixture_ratio",
        type=float,
        default=0.7,
        help="Probability assigned to the focused low-sigma component.",
    )
    parser.add_argument(
        "--low_sigma_mixture_max",
        type=float,
        default=0.3,
        help="Largest sigma included in the focused low-sigma component.",
    )
    parser.add_argument(
        "--low_sigma_flow_loss_weight",
        type=float,
        default=1.0,
        help="Flow-matching loss multiplier for samples at or below the low-sigma boundary.",
    )
    parser.add_argument(
        "--detail_lora_sigma_gate",
        action="store_true",
        help=(
            "Scale transformer LoRA by sigma: full strength at low noise, "
            "smoothly decay in the transition range, and disable at high noise."
        ),
    )
    parser.add_argument(
        "--detail_lora_full_max_sigma",
        type=float,
        default=0.3,
        help="Largest sigma that receives full detail LoRA strength.",
    )
    parser.add_argument(
        "--detail_lora_zero_min_sigma",
        type=float,
        default=0.6,
        help="Smallest sigma at which detail LoRA is fully disabled.",
    )
    parser.add_argument(
        "--detail_lora_gate_type",
        choices=("cosine", "linear"),
        default="cosine",
        help="Transition function used between full and zero detail LoRA strength.",
    )
    parser.add_argument(
        "--detail_gradient_loss_weight",
        type=float,
        default=0.0,
        help="Low-sigma FP32 latent spatial-gradient loss weight.",
    )
    parser.add_argument(
        "--detail_laplacian_loss_weight",
        type=float,
        default=0.0,
        help="Low-sigma FP32 latent Laplacian loss weight.",
    )
    parser.add_argument(
        "--detail_observability",
        action="store_true",
        help="Log per-group LoRA gradient norms and sampled optimizer update norms.",
    )
    parser.add_argument(
        "--detail_update_sample_elements",
        type=int,
        default=4096,
        help="Maximum sampled LoRA elements per group used for update-norm auditing.",
    )
    parser.add_argument(
        "--enable_text_encoder_in_dataloader", action="store_true", help="Whether or not to use text encoder in dataloader."
    )
    parser.add_argument(
        "--text_drop_ratio",
        type=float,
        default=0.1,
        help="Probability of replacing a training prompt with an empty prompt.",
    )
    parser.add_argument(
        "--log_prompt_max_chars",
        type=int,
        default=120,
        help="Max characters shown for prompt previews in training logs.",
    )
    parser.add_argument(
        "--enable_bucket", action="store_true", help="Whether enable bucket sample in datasets."
    )
    parser.add_argument(
        "--random_ratio_crop", action="store_true", help="Whether enable random ratio crop sample in datasets."
    )
    parser.add_argument(
        "--random_frame_crop", action="store_true", help="Whether enable random frame crop sample in datasets."
    )
    parser.add_argument(
        "--random_hw_adapt", action="store_true", help="Whether enable random adapt height and width in datasets."
    )
    parser.add_argument(
        "--training_with_video_token_length", action="store_true", help="The training stage of the model in training.",
    )
    parser.add_argument(
        "--auto_tile_batch_size", action="store_true", help="Whether to auto tile batch size.",
    )
    parser.add_argument(
        "--motion_sub_loss", action="store_true", help="Whether enable motion sub loss."
    )
    parser.add_argument(
        "--motion_sub_loss_ratio", type=float, default=0.25, help="The ratio of motion sub loss."
    )
    parser.add_argument(
        "--train_sampling_steps",
        type=int,
        default=1000,
        help="Run train_sampling_steps.",
    )
    parser.add_argument(
        "--train_sampling_start_index",
        type=int,
        default=0,
        help="Start index for discrete timestep sampling. Use with --train_sampling_steps to define a sampling window.",
    )
    parser.add_argument(
        "--keep_all_node_same_token_length",
        action="store_true", 
        help="Reference of the length token.",
    )
    parser.add_argument(
        "--token_sample_size",
        type=int,
        default=512,
        help="Sample size of the token.",
    )
    parser.add_argument(
        "--video_sample_size",
        type=int,
        default=512,
        help="Sample size of the video.",
    )
    parser.add_argument(
        "--image_sample_size",
        type=int,
        default=512,
        help="Sample size of the image.",
    )
    parser.add_argument(
        "--fix_sample_size", 
        nargs=2, type=int, default=None,
        help="Fix Sample size [height, width] when using bucket and collate_fn."
    )
    parser.add_argument(
        "--video_sample_stride",
        type=int,
        default=4,
        help="Sample stride of the video.",
    )
    parser.add_argument(
        "--video_sample_n_frames",
        type=int,
        default=17,
        help="Num frame of video.",
    )
    parser.add_argument(
        "--video_repeat",
        type=int,
        default=0,
        help="Num of repeat video.",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default=None,
        help=(
            "The config of the model in training."
        ),
    )
    parser.add_argument(
        "--transformer_class",
        type=str,
        default="Wan2_2Transformer3DModel",
        choices=sorted(TRANSFORMER_CLASSES),
        help="Transformer class to instantiate. This entrypoint only supports Wan2.2 TI2V.",
    )
    parser.add_argument(
        "--vae_class",
        type=str,
        default="AutoencoderKLWan3_8",
        choices=sorted(VAE_CLASSES),
        help="VAE class to instantiate. This entrypoint only supports Wan2.2 TI2V.",
    )
    parser.add_argument(
        "--side_adapter_in_channels",
        type=int,
        default=48,
        help="Latent channel count consumed by OCC/Box side adapters.",
    )
    parser.add_argument(
        "--side_adapter_dtype",
        type=str,
        default="weight_dtype",
        choices=("weight_dtype", "fp32"),
        help="Parameter dtype for OCC/Box side adapters. Wan2.2 720P should use weight_dtype to avoid OOM.",
    )
    parser.add_argument(
        "--side_adapter_checkpointing",
        action="store_true",
        help="Checkpoint 3D residual blocks inside OCC/Box side adapters to reduce 720P activation memory.",
    )
    parser.add_argument(
        "--freeze_side_adapters",
        action="store_true",
        help=(
            "Keep OCC/Box side adapters and side gates frozen while preserving the control branches. "
            "Use this for cross-view or appearance refinement stages that resume from a trained adapter checkpoint."
        ),
    )
    parser.add_argument(
        "--enable_cross_view_attn",
        action="store_true",
        help="Enable cross-view camera attention in selected Wan Transformer blocks.",
    )
    parser.add_argument(
        "--train_cross_view_native",
        type=parse_bool,
        default=True,
        help=(
            "Whether original cross-view attention parameters are trainable. "
            "Set to 0 for long-sequence LoRA-only refinement while keeping cross-view forward enabled."
        ),
    )
    parser.add_argument(
        "--cross_view_attn_mode",
        choices=("none", "row", "register"),
        default="row",
        help="Cross-view attention mode: none, old row-wise token mixing, or VGGT-Omega-style register-only mixing.",
    )
    parser.add_argument(
        "--cross_view_attn_every_n",
        type=int,
        default=1,
        help=(
            "Enable cross-view attention every N DiT blocks plus the last block. "
            "Use 1 to enable it in all blocks; use 3 to reproduce the earlier sparse setting."
        ),
    )
    parser.add_argument(
        "--register_cross_view_use_gate",
        action="store_true",
        help="Wrap register cross-view block with a learnable residual gate.",
    )
    parser.add_argument(
        "--register_cross_view_gate_init",
        type=float,
        default=1e-3,
        help="Initial scalar value for gated register cross-view residual.",
    )
    parser.add_argument(
        "--register_cross_view_with_ffn",
        type=lambda x: str(x).lower() not in ("0", "false", "no"),
        default=True,
        help="Whether RegisterCrossViewBlock includes its FFN sublayer.",
    )
    view_embedding_group = parser.add_mutually_exclusive_group()
    view_embedding_group.add_argument(
        "--enable_view_embedding",
        dest="enable_view_embedding",
        action="store_true",
        help="Add a learnable camera-view embedding before cross-view attention tokens. Disabled by default.",
    )
    view_embedding_group.add_argument(
        "--disable_view_embedding",
        dest="enable_view_embedding",
        action="store_false",
        help="Disable the learnable camera-view embedding.",
    )
    parser.set_defaults(enable_view_embedding=False)
    parser.add_argument(
        "--view_embedding_scale",
        type=float,
        default=1.0,
        help="Scale applied to the learnable view embedding before cross-view attention.",
    )
    parser.add_argument(
        "--add_learnable_full_ref_in_self_attention",
        action="store_true",
        help=(
            "Create trainable per-view full_ref tokens inside the transformer and prepend them "
            "to the DiT self-attention token stream, even when train_mode=control."
        ),
    )
    parser.add_argument(
        "--train_learnable_full_ref",
        type=parse_bool,
        default=True,
        help=(
            "Whether the learnable full_ref/register tokens are trainable. "
            "Set to 0 in Stage 2 to reuse the learned tokens from a Stage 1 checkpoint."
        ),
    )
    parser.add_argument(
        "--learnable_full_ref_base_height",
        type=int,
        default=22,
        help="Base latent-patch height for trainable full_ref token maps before interpolation.",
    )
    parser.add_argument(
        "--learnable_full_ref_base_width",
        type=int,
        default=40,
        help="Base latent-patch width for trainable full_ref token maps before interpolation.",
    )
    parser.add_argument(
        "--learnable_full_ref_init_std",
        type=float,
        default=1e-3,
        help="Normal initialization std for trainable full_ref tokens.",
    )
    parser.add_argument(
        "--learnable_full_ref_scale",
        type=float,
        default=1.0,
        help="Scale applied to trainable full_ref tokens before they enter the token stream.",
    )
    parser.add_argument(
        "--num_camera_views",
        type=int,
        default=6,
        help="Number of camera views grouped by cross-view attention.",
    )
    parser.add_argument(
        "--camera_names",
        type=str,
        default=None,
        help=(
            "Optional comma-separated camera order. When omitted, the order is "
            "read from each dataset record's camera_names field."
        ),
    )
    parser.add_argument(
        "--transformer_path",
        type=str,
        default=None,
        help=("If you want to load the weight from other transformers, input its path."),
    )
    parser.add_argument(
        "--vae_path",
        type=str,
        default=None,
        help=("If you want to load the weight from other vaes, input its path."),
    )

    parser.add_argument(
        '--trainable_modules', 
        nargs='+', 
        help='Enter a list of trainable modules'
    )
    parser.add_argument(
        '--trainable_modules_low_learning_rate', 
        nargs='+', 
        default=[],
        help='Enter a list of trainable modules with lower learning rate'
    )
    parser.add_argument(
        '--tokenizer_max_length', 
        type=int,
        default=512,
        help='Max length of tokenizer'
    )
    parser.add_argument(
        "--use_deepspeed", action="store_true", help="Whether or not to use deepspeed."
    )
    parser.add_argument(
        "--ddp_find_unused_parameters",
        action="store_true",
        help="Enable find_unused_parameters for native DDP training.",
    )
    parser.add_argument(
        "--use_fsdp", action="store_true", help="Whether or not to use fsdp."
    )
    parser.add_argument(
        "--low_vram", action="store_true", help="Whether enable low_vram mode."
    )
    parser.add_argument(
        "--abnormal_norm_clip_start",
        type=int,
        default=1000,
        help=(
            'When do we start doing additional processing on abnormal gradients. '
        ),
    )
    parser.add_argument(
        "--initial_grad_norm_ratio",
        type=int,
        default=5,
        help=(
            'The initial gradient is relative to the multiple of the max_grad_norm. '
        ),
    )
    parser.add_argument(
        "--train_mode",
        type=str,
        default="control",
        help=(
            'The format of training data. Support `"control"`'
            ' (default), `"control_ref"`, `"control_camera_ref"`.'
        ),
    )
    parser.add_argument(
        "--control_ref_image",
        type=str,
        default="first_frame",
        help=(
            'The format of training data. Support `"first_frame"`'
            ' (default), `"random"`.'
        ),
    )
    parser.add_argument(
        "--add_full_ref_image_in_self_attention",
        action="store_true",
        help=(
            'Whether enable add full ref image in self attention.'
        ),
    )
    parser.add_argument(
        "--disable_ref_clip_context",
        action="store_true",
        help="Disable CLIP image context when train_mode uses reference images.",
    )
    parser.add_argument(
        "--ref_image_dropout",
        type=float,
        default=0.0,
        help=(
            "Sequence-level probability of dropping all Ref Img conditioning paths. "
            "The same keep/drop decision is shared by all camera views of a sample."
        ),
    )
    parser.add_argument(
        "--ref_latent_dropout",
        type=float,
        default=0.1,
        help="Per-view dropout probability for the Ref Img latent conv-in branch.",
    )
    parser.add_argument(
        "--ref_full_dropout",
        type=float,
        default=0.1,
        help="Per-view dropout probability for Ref Img full_ref tokens.",
    )
    parser.add_argument(
        "--ref_clip_dropout",
        type=float,
        default=0.1,
        help="Per-view dropout probability for Ref Img CLIP image context.",
    )
    parser.add_argument(
        "--control_occ_full_ref",
        action="store_true",
        help="Use semantic OCC VAE latents as full_ref tokens in self attention.",
    )
    parser.add_argument(
        "--control_occ_clip_context",
        action="store_true",
        help="Use semantic OCC VAE latents to produce CLIP-like context tokens.",
    )
    parser.add_argument(
        "--occ_context_tokens",
        type=int,
        default=64,
        help="Number of semantic OCC context tokens for the CLIP-like context branch.",
    )
    parser.add_argument(
        "--occ_context_hidden_dim",
        type=int,
        default=1024,
        help="Hidden dimension of the semantic OCC context adapter.",
    )
    parser.add_argument(
        "--occ_context_dropout",
        type=float,
        default=0.0,
        help="Dropout inside the semantic OCC context adapter.",
    )
    parser.add_argument(
        "--occ_full_ref_dropout",
        type=float,
        default=0.1,
        help="Per-view dropout probability for semantic OCC full_ref tokens.",
    )
    parser.add_argument(
        "--control_occ_side_adapter",
        action="store_true",
        help="Use semantic OCC latents through a ControlNet/T2I-Adapter-style zero residual side branch.",
    )
    parser.add_argument(
        "--finetune_type",
        type=str,
        default="adapter",
        choices=["adapter", "lora", "full"],
        help=(
            "Fine-tuning mode. `adapter` trains selected native modules, `lora` adds "
            "Transformer LoRA modules, and `full` trains the complete Wan Transformer "
            "while keeping the VAE and text encoder frozen."
        ),
    )
    parser.add_argument(
        "--full_backbone_learning_rate",
        type=float,
        default=5e-7,
        help=(
            "Learning rate for pretrained Wan Transformer parameters in full fine-tuning. "
            "New OCC/Box/cross-view control modules use --learning_rate."
        ),
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=32,
        help="Rank of transformer LoRA modules when --finetune_type=lora.",
    )
    parser.add_argument(
        "--lora_alpha",
        type=float,
        default=64,
        help="Alpha of transformer LoRA modules when --finetune_type=lora.",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
        help="Dropout probability of transformer LoRA modules when --finetune_type=lora.",
    )
    parser.add_argument(
        "--lora_learning_rate",
        type=float,
        default=1e-4,
        help="Learning rate for transformer LoRA parameters.",
    )
    parser.add_argument(
        "--lora_self_attn_learning_rate",
        type=float,
        default=None,
        help="Optional learning rate override for self-attention LoRA parameters.",
    )
    parser.add_argument(
        "--lora_cross_attn_learning_rate",
        type=float,
        default=None,
        help="Optional learning rate override for text cross-attention LoRA parameters.",
    )
    parser.add_argument(
        "--lora_ffn_learning_rate",
        type=float,
        default=None,
        help="Optional learning rate override for FFN LoRA parameters.",
    )
    parser.add_argument(
        "--lora_register_cross_view_learning_rate",
        type=float,
        default=None,
        help="Optional learning rate override for register cross-view attention LoRA parameters.",
    )
    parser.add_argument(
        "--lora_weight_decay",
        type=float,
        default=0.0,
        help="Weight decay for transformer LoRA parameters.",
    )
    parser.add_argument(
        "--lora_target_name",
        type=str,
        default=None,
        help="Comma-separated module-name substrings to include when creating transformer LoRA modules.",
    )
    parser.add_argument(
        "--lora_skip_name",
        type=str,
        default="side_adapter",
        help="Skip module names containing this substring when creating transformer LoRA.",
    )
    parser.add_argument(
        "--lora_trainable_name",
        type=str,
        default=None,
        help=(
            "Optional comma-separated LoRA parameter-name substrings to keep trainable after loading. "
            "When omitted, all created LoRA parameters remain trainable."
        ),
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default=None,
        help="Optional LoRA checkpoint path used to initialize transformer LoRA modules.",
    )
    parser.add_argument(
        "--strict_lora_only_trainables",
        action="store_true",
        help=(
            "Abort unless every trainable transformer parameter is a LoRA tensor in "
            "the explicitly required LoRA groups."
        ),
    )
    parser.add_argument(
        "--required_lora_groups",
        type=str,
        default="self_attn,cross_attn,ffn",
        help=(
            "Comma-separated LoRA groups required by --strict_lora_only_trainables. "
            f"Supported groups: {LORA_PARAMETER_GROUPS}."
        ),
    )
    parser.add_argument(
        "--occ_side_width",
        type=int,
        default=320,
        help="Hidden channel width of the semantic OCC side adapter.",
    )
    parser.add_argument(
        "--occ_side_num_blocks",
        type=int,
        default=4,
        help="Number of 3D residual blocks in the semantic OCC side adapter.",
    )
    parser.add_argument(
        "--occ_side_layers",
        type=str,
        default="0,3,6,9,12,15,18,21,24,27,30,31",
        help="Comma-separated transformer layer indices that receive OCC side residuals.",
    )
    parser.add_argument(
        "--occ_condition_scale",
        type=float,
        default=1.0,
        help="Global scale for semantic OCC side residuals.",
    )
    parser.add_argument(
        "--occ_side_sanitize_grad",
        action="store_true",
        help="Sanitize NaN/Inf gradients entering the semantic OCC side residual branch.",
    )
    parser.add_argument(
        "--occ_side_grad_clip_value",
        type=float,
        default=1.0,
        help="Elementwise clamp value for sanitized semantic OCC side residual gradients. Set <= 0 to disable clamping.",
    )
    parser.add_argument(
        "--occ_side_vae_fp32",
        action="store_true",
        help="Encode semantic OCC condition latents with the VAE temporarily cast to FP32.",
    )
    parser.add_argument(
        "--occ_latent_clip_value",
        type=float,
        default=10.0,
        help="Clamp value applied to semantic OCC side latents before the transformer.",
    )
    parser.add_argument(
        "--control_box_side_adapter",
        action="store_true",
        help="Use box Gaussian condition latents through a second zero residual side branch.",
    )
    parser.add_argument(
        "--box_control_prefix",
        type=str,
        default="BOX_GAUSSIAN_OCC005",
        help="Filename prefix used to infer box Gaussian control videos when meta has no explicit box paths.",
    )
    parser.add_argument(
        "--box_side_width",
        type=int,
        default=320,
        help="Hidden channel width of the box Gaussian side adapter.",
    )
    parser.add_argument(
        "--box_side_num_blocks",
        type=int,
        default=4,
        help="Number of 3D residual blocks in the box Gaussian side adapter.",
    )
    parser.add_argument(
        "--box_side_layers",
        type=str,
        default="0,3,6,9,12,15,18,21,24,27,30,31",
        help="Comma-separated transformer layer indices that receive box Gaussian side residuals.",
    )
    parser.add_argument(
        "--box_condition_scale",
        type=float,
        default=1.0,
        help="Global scale for box Gaussian side residuals.",
    )
    parser.add_argument(
        "--box_condition_dropout",
        type=float,
        default=0.0,
        help="Per-view probability of zeroing box Gaussian side latents during training.",
    )
    parser.add_argument(
        "--box_side_sanitize_grad",
        action="store_true",
        help="Sanitize NaN/Inf gradients entering the box Gaussian side residual branch.",
    )
    parser.add_argument(
        "--box_side_grad_clip_value",
        type=float,
        default=1.0,
        help="Elementwise clamp value for sanitized box Gaussian side residual gradients. Set <= 0 to disable clamping.",
    )
    parser.add_argument(
        "--box_side_vae_fp32",
        action="store_true",
        help="Encode box Gaussian condition latents with the VAE temporarily cast to FP32.",
    )
    parser.add_argument(
        "--box_latent_clip_value",
        type=float,
        default=10.0,
        help="Clamp value applied to box Gaussian side latents before the transformer.",
    )
    parser.add_argument(
        "--debug_nonfinite",
        action="store_true",
        help="Print tensor/parameter statistics and abort when NaN/Inf appears.",
    )
    parser.add_argument(
        "--disable_view_order_check",
        action="store_true",
        help="Disable the default 6-view surround camera order assertion.",
    )
    parser.add_argument(
        "--weighting_scheme",
        type=str,
        default="none",
        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"],
        help=('We default to the "none" weighting scheme for uniform sampling and uniform loss'),
    )
    parser.add_argument(
        "--logit_mean", type=float, default=0.0, help="mean to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--logit_std", type=float, default=1.0, help="std to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--mode_scale",
        type=float,
        default=1.29,
        help="Scale of mode weighting scheme. Only effective when using the `'mode'` as the `weighting_scheme`.",
    )

    args = parser.parse_args()
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    # default to using the same revision for the non-ema model if not specified
    if args.non_ema_revision is None:
        args.non_ema_revision = args.revision

    return args


def main():
    args = parse_args()

    detail_gate_config = SigmaGateConfig(
        full_max_sigma=args.detail_lora_full_max_sigma,
        zero_min_sigma=args.detail_lora_zero_min_sigma,
        gate_type=args.detail_lora_gate_type,
    )
    if args.detail_gradient_loss_weight < 0 or args.detail_laplacian_loss_weight < 0:
        raise ValueError("Detail loss weights must be non-negative.")
    if args.sigma_stratified_sampling and args.low_sigma_mixture_sampling:
        raise ValueError(
            "--sigma_stratified_sampling and --low_sigma_mixture_sampling are mutually exclusive."
        )
    if not 0.0 <= args.low_sigma_mixture_ratio <= 1.0:
        raise ValueError("--low_sigma_mixture_ratio must be in [0, 1].")
    if not 0.0 < args.low_sigma_mixture_max <= 1.0:
        raise ValueError("--low_sigma_mixture_max must be in (0, 1].")
    if args.low_sigma_flow_loss_weight <= 0.0:
        raise ValueError("--low_sigma_flow_loss_weight must be positive.")
    if args.detail_update_sample_elements < 0:
        raise ValueError("--detail_update_sample_elements must be non-negative.")
    if args.detail_observability and args.finetune_type != "lora":
        raise ValueError("--detail_observability requires --finetune_type=lora.")
    if args.detail_lora_sigma_gate:
        if args.finetune_type != "lora":
            raise ValueError("--detail_lora_sigma_gate requires --finetune_type=lora.")
        if args.train_batch_size != 1:
            raise ValueError(
                "--detail_lora_sigma_gate currently requires --train_batch_size=1 "
                "because LoRA uses one scalar multiplier per rank."
            )
    if args.resume_rebase_lr_scheduler:
        if not args.resume_from_checkpoint:
            raise ValueError(
                "--resume_rebase_lr_scheduler requires --resume_from_checkpoint."
            )
        if args.resume_model_only:
            raise ValueError(
                "--resume_rebase_lr_scheduler is incompatible with --resume_model_only."
            )

    if args.report_to == "wandb" and args.hub_token is not None:
        raise ValueError(
            "You cannot use both --report_to=wandb and --hub_token due to a security risk of exposing your token."
            " Please use `huggingface-cli login` to authenticate with the Hub."
        )

    if args.non_ema_revision is not None:
        deprecate(
            "non_ema_revision!=None",
            "0.15.0",
            message=(
                "Downloading 'non_ema' weights from revision branches of the Hub is deprecated. Please make sure to"
                " use `--variant=non_ema` instead."
            ),
        )
    logging_dir = os.path.join(args.output_dir, args.logging_dir)

    config = OmegaConf.load(args.config_path)
    configure_occ_semantic_branches(config, args)
    transformer_cls = get_transformer_class(args.transformer_class)
    vae_cls = get_vae_class(args.vae_class)
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)

    kwargs_handlers = []
    if args.ddp_find_unused_parameters:
        kwargs_handlers.append(DistributedDataParallelKwargs(find_unused_parameters=True))

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=kwargs_handlers,
    )

    deepspeed_plugin = accelerator.state.deepspeed_plugin if hasattr(accelerator.state, "deepspeed_plugin") else None
    fsdp_plugin = accelerator.state.fsdp_plugin if hasattr(accelerator.state, "fsdp_plugin") else None
    if deepspeed_plugin is not None:
        zero_stage = int(deepspeed_plugin.zero_stage)
        fsdp_stage = 0
        print(f"Using DeepSpeed Zero stage: {zero_stage}")

        args.use_deepspeed = True
        if zero_stage == 3:
            print(f"Auto set save_state to True because zero_stage == 3")
            args.save_state = True
    elif fsdp_plugin is not None:
        from torch.distributed.fsdp import ShardingStrategy
        zero_stage = 0
        if fsdp_plugin.sharding_strategy is ShardingStrategy.FULL_SHARD:
            fsdp_stage = 3
        elif fsdp_plugin.sharding_strategy is None: # The fsdp_plugin.sharding_strategy is None in FSDP 2.
            fsdp_stage = 3
        elif fsdp_plugin.sharding_strategy is ShardingStrategy.SHARD_GRAD_OP:
            fsdp_stage = 2
        else:
            fsdp_stage = 0
        print(f"Using FSDP stage: {fsdp_stage}")

        args.use_fsdp = True
        if fsdp_stage == 3:
            print(f"Auto set save_state to True because fsdp_stage == 3")
            args.save_state = True
    else:
        zero_stage = 0
        fsdp_stage = 0
        print("DeepSpeed is not enabled.")

    if accelerator.is_main_process:
        writer = SummaryWriter(log_dir=logging_dir)

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)
        rng = np.random.default_rng(np.random.PCG64(args.seed + accelerator.process_index))
        torch_rng = torch.Generator(accelerator.device).manual_seed(args.seed + accelerator.process_index)
    else:
        rng = None
        torch_rng = None
    index_rng = np.random.default_rng(np.random.PCG64(43))
    print(f"Init rng with seed {args.seed + accelerator.process_index}. Process_index is {accelerator.process_index}")

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

    # For mixed precision training we cast all non-trainable weigths (vae, non-lora text_encoder and non-lora transformer3d) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
        args.mixed_precision = accelerator.mixed_precision
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        args.mixed_precision = accelerator.mixed_precision

    # Load scheduler, tokenizer and models.
    noise_scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(config['scheduler_kwargs']))
    )

    # Get Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(args.pretrained_model_name_or_path, config['text_encoder_kwargs'].get('tokenizer_subpath', 'tokenizer')),
    )

    def deepspeed_zero_init_disabled_context_manager():
        """
        returns either a context list that includes one that will disable zero.Init or an empty context list
        """
        deepspeed_plugin = AcceleratorState().deepspeed_plugin if accelerate.state.is_initialized() else None
        if deepspeed_plugin is None:
            return []

        return [deepspeed_plugin.zero3_init_context_manager(enable=False)]

    # Currently Accelerate doesn't know how to handle multiple models under Deepspeed ZeRO stage 3.
    # For this to work properly all models must be run through `accelerate.prepare`. But accelerate
    # will try to assign the same optimizer with the same weights to all models during
    # `deepspeed.initialize`, which of course doesn't work.
    #
    # For now the following workaround will partially support Deepspeed ZeRO-3, by excluding the 2
    # frozen models from being partitioned during `zero.Init` which gets called during
    # `from_pretrained` So CLIPTextModel and AutoencoderKL will not enjoy the parameter sharding
    # across multiple gpus and only UNet2DConditionModel will get ZeRO sharded.
    with ContextManagers(deepspeed_zero_init_disabled_context_manager()):
        # Get Text encoder
        text_encoder = WanT5EncoderModel.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config['text_encoder_kwargs'].get('text_encoder_subpath', 'text_encoder')),
            additional_kwargs=OmegaConf.to_container(config['text_encoder_kwargs']),
            low_cpu_mem_usage=True,
            torch_dtype=weight_dtype,
        )
        text_encoder = text_encoder.eval()
        # Get Vae
        vae = vae_cls.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config['vae_kwargs'].get('vae_subpath', 'vae')),
            additional_kwargs=OmegaConf.to_container(config['vae_kwargs']),
        )
        vae.eval()
        # Get Clip Image Encoder
        clip_image_encoder = None
        if should_use_ref_clip_context(args):
            clip_image_encoder = CLIPModel.from_pretrained(
                os.path.join(args.pretrained_model_name_or_path, config['image_encoder_kwargs'].get('image_encoder_subpath', 'image_encoder')),
            )
            clip_image_encoder = clip_image_encoder.eval()
            
    # Get Transformer
    transformer3d = transformer_cls.from_pretrained(
        os.path.join(args.pretrained_model_name_or_path, config['transformer_additional_kwargs'].get('transformer_subpath', 'transformer')),
        transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
    ).to(weight_dtype)
    side_adapter_dtype = torch.float32 if args.side_adapter_dtype == "fp32" else weight_dtype
    if args.control_occ_side_adapter:
        transformer3d.occ_side_adapter.to(dtype=side_adapter_dtype)
        transformer3d.occ_side_gates.data = transformer3d.occ_side_gates.data.to(side_adapter_dtype)
    if args.control_box_side_adapter:
        transformer3d.box_side_adapter.to(dtype=side_adapter_dtype)
        transformer3d.box_side_gates.data = transformer3d.box_side_gates.data.to(side_adapter_dtype)

    # Freeze vae and text_encoder and set transformer3d to trainable
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    transformer3d.requires_grad_(False)
    if should_use_ref_clip_context(args):
        clip_image_encoder.requires_grad_(False)

    lora_network = None
    lora_load_info = None
    transformer_missing_keys = []

    if args.transformer_path is not None:
        print(f"From checkpoint: {args.transformer_path}")
        state_dict = load_checkpoint_state_dict(args.transformer_path)
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict

        m, u = transformer3d.load_state_dict(state_dict, strict=False)
        transformer_missing_keys = list(m)
        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")
        print(f"cross_view missing keys: {count_cross_view_missing_keys(transformer_missing_keys)}")
        if args.strict_lora_only_trainables:
            transformer_init_audit = validate_stage_transformer_checkpoint_load(m, u)
            if accelerator.is_main_process:
                transformer_init_audit["path"] = os.path.abspath(args.transformer_path)
                accelerator.print(
                    "[TRANSFORMER_INIT_AUDIT] "
                    f"{json.dumps(transformer_init_audit, sort_keys=True)}"
                )

    if args.vae_path is not None:
        print(f"From checkpoint: {args.vae_path}")
        if args.vae_path.endswith("safetensors"):
            from safetensors.torch import load_file, safe_open
            state_dict = load_file(args.vae_path)
        else:
            state_dict = torch.load(args.vae_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict

        m, u = vae.load_state_dict(state_dict, strict=False)
        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")
    
    # A good trainable modules is showed below now.
    # For 3D Patch: trainable_modules = ['ff.net', 'pos_embed', 'attn2', 'proj_out', 'timepositionalencoding', 'h_position', 'w_position']
    # For 2D Patch: trainable_modules = ['ff.net', 'attn2', 'timepositionalencoding', 'h_position', 'w_position']
    transformer3d.train()
    if accelerator.is_main_process:
        accelerator.print(
            f"Trainable modules '{args.trainable_modules}'."
        )
    if args.finetune_type == "full":
        transformer3d.requires_grad_(True)
    else:
        for name, param in transformer3d.named_parameters():
            for trainable_module_name in args.trainable_modules + args.trainable_modules_low_learning_rate:
                if trainable_module_name in name:
                    param.requires_grad = True
                    break

    if args.finetune_type == "lora":
        lora_network = create_network(
            multiplier=1.0,
            network_dim=args.lora_rank,
            network_alpha=args.lora_alpha,
            text_encoder=None,
            transformer=transformer3d,
            neuron_dropout=args.lora_dropout,
            target_name=args.lora_target_name,
            skip_name=args.lora_skip_name,
        )
        lora_network.apply_to(
            text_encoder=None,
            unet=transformer3d,
            apply_text_encoder=False,
            apply_unet=True,
        )
        if args.lora_path:
            lora_load_info = lora_network.load_weights(args.lora_path)
            if accelerator.is_main_process:
                accelerator.print(
                    f"Initialized transformer LoRA from {args.lora_path}: {lora_load_info}"
                )
            if args.strict_lora_only_trainables:
                lora_init_audit = validate_expanded_lora_checkpoint(
                    lora_network=lora_network,
                    path=args.lora_path,
                    load_info=lora_load_info,
                )
                if accelerator.is_main_process:
                    lora_init_audit["sha256"] = sha256_file(args.lora_path)
                    lora_init_audit["path"] = os.path.abspath(args.lora_path)
                    accelerator.print(
                        "[LORA_INIT_AUDIT] "
                        f"{json.dumps(lora_init_audit, sort_keys=True)}"
                    )
        lora_network.requires_grad_(True)
        lora_trainable_names = tuple(
            item.strip()
            for item in str(args.lora_trainable_name or "").split(",")
            if item.strip()
        )
        if lora_trainable_names:
            matched_lora_tensors = 0
            frozen_lora_tensors = 0
            for name, param in lora_network.named_parameters():
                if any(item in name for item in lora_trainable_names):
                    param.requires_grad = True
                    matched_lora_tensors += 1
                else:
                    param.requires_grad = False
                    frozen_lora_tensors += 1
            if accelerator.is_main_process:
                accelerator.print(
                    "Filtered trainable LoRA parameters: "
                    f"keep={lora_trainable_names}, "
                    f"trainable_tensors={matched_lora_tensors}, "
                    f"frozen_tensors={frozen_lora_tensors}"
                )
        transformer3d.add_module("lora_network", lora_network)
        if accelerator.is_main_process:
            trainable_lora_params = sum(p.numel() for p in lora_network.parameters() if p.requires_grad)
            accelerator.print(
            "Enabled transformer LoRA for control training: "
                f"rank={args.lora_rank}, alpha={args.lora_alpha}, "
                f"dropout={args.lora_dropout}, trainable_params={trainable_lora_params}"
            )
    if args.detail_lora_sigma_gate and lora_network is None:
        raise RuntimeError("Detail LoRA sigma gating was enabled, but no LoRA network was created.")
    if accelerator.is_main_process:
        accelerator.print(
            "[DETAIL_REFINEMENT_CONFIG] "
            f"lora_sigma_gate={args.detail_lora_sigma_gate}, "
            f"gate_type={detail_gate_config.gate_type}, "
            f"full_max_sigma={detail_gate_config.full_max_sigma}, "
            f"zero_min_sigma={detail_gate_config.zero_min_sigma}, "
            f"low_sigma_mixture_sampling={args.low_sigma_mixture_sampling}, "
            f"low_sigma_mixture_ratio={args.low_sigma_mixture_ratio}, "
            f"low_sigma_mixture_max={args.low_sigma_mixture_max}, "
            f"low_sigma_flow_loss_weight={args.low_sigma_flow_loss_weight}, "
            f"gradient_loss_weight={args.detail_gradient_loss_weight}, "
            f"laplacian_loss_weight={args.detail_laplacian_loss_weight}, "
            f"observability={args.detail_observability}, "
            f"update_sample_elements={args.detail_update_sample_elements}"
        )
    full_ref_source = "learnable" if args.add_learnable_full_ref_in_self_attention else (
        "real_ref" if args.add_full_ref_image_in_self_attention else "none"
    )
    if accelerator.is_main_process:
        transformer_kwargs = config["transformer_additional_kwargs"]
        accelerator.print(
            "Cross-view diagnostics: "
            f"enable_cross_view_attn={bool(transformer_kwargs.get('enable_cross_view_attn', False))}, "
            f"cross_view_attn_mode={transformer_kwargs.get('cross_view_attn_mode', 'row')}, "
            f"cross_view_attn_every_n={int(transformer_kwargs.get('cross_view_attn_every_n', 1))}, "
            f"register_cross_view_use_gate={bool(transformer_kwargs.get('register_cross_view_use_gate', False))}, "
            f"register_cross_view_gate_init={float(transformer_kwargs.get('register_cross_view_gate_init', 0.0))}, "
            f"register_cross_view_with_ffn={bool(transformer_kwargs.get('register_cross_view_with_ffn', True))}, "
            f"enable_view_embedding={bool(transformer_kwargs.get('enable_view_embedding', False))}, "
            f"full_ref_source={full_ref_source}, "
            f"add_learnable_full_ref={bool(transformer_kwargs.get('add_learnable_full_ref', False))}, "
            f"train_learnable_full_ref={bool(args.train_learnable_full_ref)}, "
            f"train_cross_view_native={bool(args.train_cross_view_native)}, "
            f"learnable_full_ref_base="
            f"{transformer_kwargs.get('learnable_full_ref_base_height', 0)}x"
            f"{transformer_kwargs.get('learnable_full_ref_base_width', 0)}, "
            f"ref_image_dropout={float(args.ref_image_dropout)}, "
            f"use_ref_clip_context={bool(should_use_ref_clip_context(args))}, "
            f"freeze_side_adapters={bool(args.freeze_side_adapters)}, "
            f"trainable_modules={args.trainable_modules}, "
            f"lora_module_count={count_lora_modules(lora_network)}, "
            f"cross_view_missing_keys={count_cross_view_missing_keys(transformer_missing_keys)}"
        )

    if args.strict_lora_only_trainables:
        if lora_network is None:
            raise RuntimeError("--strict_lora_only_trainables requires --finetune_type=lora.")
        required_lora_groups = tuple(
            group_name.strip()
            for group_name in args.required_lora_groups.split(",")
            if group_name.strip()
        )
        unknown_required_groups = set(required_lora_groups) - set(LORA_PARAMETER_GROUPS)
        if unknown_required_groups:
            raise ValueError(
                f"Unknown required LoRA groups: {sorted(unknown_required_groups)}. "
                f"Supported groups: {LORA_PARAMETER_GROUPS}"
            )
        trainable_audit = audit_lora_only_trainables(transformer3d, required_lora_groups)
        if accelerator.is_main_process:
            accelerator.print(f"[TRAINABLE_AUDIT] {json.dumps(trainable_audit, sort_keys=True)}")

    # Create EMA for the transformer3d.
    if args.use_ema:
        if zero_stage == 3:
            raise NotImplementedError("FSDP does not support EMA.")

        ema_transformer3d = transformer_cls.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config['transformer_additional_kwargs'].get('transformer_subpath', 'transformer')),
            transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
        ).to(weight_dtype)

        ema_transformer3d = EMAModel(ema_transformer3d.parameters(), model_cls=transformer_cls, model_config=ema_transformer3d.config)

    def get_attached_lora_network(model):
        model = accelerator.unwrap_model(model)
        return getattr(model, "lora_network", None)

    def save_lora_checkpoint(model, output_dir):
        network = get_attached_lora_network(model)
        if network is None:
            return
        metadata = {
            "finetune_type": args.finetune_type,
            "lora_rank": str(args.lora_rank),
            "lora_alpha": str(args.lora_alpha),
            "lora_dropout": str(args.lora_dropout),
            "lora_target_name": str(args.lora_target_name),
            "lora_skip_name": str(args.lora_skip_name),
            "lora_learning_rate": str(args.lora_learning_rate),
            "lora_self_attn_learning_rate": str(args.lora_self_attn_learning_rate),
            "lora_cross_attn_learning_rate": str(args.lora_cross_attn_learning_rate),
            "lora_ffn_learning_rate": str(args.lora_ffn_learning_rate),
            "lora_register_cross_view_learning_rate": str(
                args.lora_register_cross_view_learning_rate
            ),
            "control_branch": "occ_box_side_adapter" if args.control_box_side_adapter else "native_control_video",
            "box_control_prefix": str(args.box_control_prefix),
            "enable_view_embedding": str(bool(transformer_kwargs.get("enable_view_embedding", False))),
            "cross_view_attn_mode": str(args.cross_view_attn_mode),
            "cross_view_attn_every_n": str(args.cross_view_attn_every_n),
            "register_cross_view_use_gate": str(args.register_cross_view_use_gate),
            "register_cross_view_gate_init": str(args.register_cross_view_gate_init),
            "register_cross_view_with_ffn": str(args.register_cross_view_with_ffn),
            "full_ref_source": full_ref_source,
            "add_learnable_full_ref": str(args.add_learnable_full_ref_in_self_attention),
            "train_learnable_full_ref": str(args.train_learnable_full_ref),
            "train_cross_view_native": str(args.train_cross_view_native),
            "learnable_full_ref_base": f"{args.learnable_full_ref_base_height}x{args.learnable_full_ref_base_width}",
            "sigma_stratified_sampling": str(args.sigma_stratified_sampling),
            "sigma_stratified_ratios": ",".join(map(str, args.sigma_stratified_ratios)),
            "sigma_stratified_low_max": str(args.sigma_stratified_low_max),
            "sigma_stratified_mid_max": str(args.sigma_stratified_mid_max),
            "low_sigma_mixture_sampling": str(args.low_sigma_mixture_sampling),
            "low_sigma_mixture_ratio": str(args.low_sigma_mixture_ratio),
            "low_sigma_mixture_max": str(args.low_sigma_mixture_max),
            "low_sigma_flow_loss_weight": str(args.low_sigma_flow_loss_weight),
            "detail_lora_sigma_gate": str(args.detail_lora_sigma_gate),
            **detail_gate_config.metadata(),
            "detail_gradient_loss_weight": str(args.detail_gradient_loss_weight),
            "detail_laplacian_loss_weight": str(args.detail_laplacian_loss_weight),
            "detail_observability": str(args.detail_observability),
            "detail_update_sample_elements": str(args.detail_update_sample_elements),
        }
        network.save_weights(
            os.path.join(output_dir, "lora.safetensors"),
            dtype=torch.float32,
            metadata=metadata,
        )

    def load_lora_checkpoint(model, input_dir):
        network = get_attached_lora_network(model)
        if network is None:
            return
        lora_path = os.path.join(input_dir, "lora.safetensors")
        if os.path.exists(lora_path):
            info = network.load_weights(lora_path)
            print(f"Loaded LoRA checkpoint from {lora_path}: {info}")

    def load_transformer_checkpoint_model_only(model, input_dir):
        transformer_dir = os.path.join(input_dir, "transformer")
        if os.path.isdir(transformer_dir):
            load_model = transformer_cls.from_pretrained(
                input_dir,
                subfolder="transformer",
                transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
            )
            model.register_to_config(**load_model.config)
            model.load_state_dict(load_model.state_dict(), strict=args.finetune_type != "lora")
            del load_model
        else:
            state_dict = load_checkpoint_state_dict(input_dir)
            state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
            model.load_state_dict(state_dict, strict=args.finetune_type != "lora")
        load_lora_checkpoint(model, input_dir)

    # `accelerate` 0.16.0 will have better support for customized saving
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        if fsdp_stage != 0:
            def save_model_hook(models, weights, output_dir):
                accelerate_state_dict = accelerator.get_state_dict(models[-1], unwrap=True)
                if accelerator.is_main_process:
                    from safetensors.torch import save_file

                    safetensor_save_path = os.path.join(output_dir, f"diffusion_pytorch_model.safetensors")
                    accelerate_state_dict = {k: v.to(dtype=weight_dtype) for k, v in accelerate_state_dict.items()}
                    save_file(accelerate_state_dict, safetensor_save_path, metadata={"format": "pt"})
                    save_lora_checkpoint(models[-1], output_dir)

                    with open(os.path.join(output_dir, "sampler_pos_start.pkl"), 'wb') as file:
                        pickle.dump([batch_sampler.sampler._pos_start, first_epoch], file)

            def load_model_hook(models, input_dir):
                pkl_path = os.path.join(input_dir, "sampler_pos_start.pkl")
                if os.path.exists(pkl_path):
                    with open(pkl_path, 'rb') as file:
                        loaded_number, _ = pickle.load(file)
                        batch_sampler.sampler._pos_start = max(loaded_number - args.dataloader_num_workers * accelerator.num_processes * 2, 0)
                    print(f"Load pkl from {pkl_path}. Get loaded_number = {loaded_number}.")

        elif zero_stage == 3:
            # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
            def save_model_hook(models, weights, output_dir):
                if accelerator.is_main_process:
                    save_lora_checkpoint(models[-1], output_dir)
                    with open(os.path.join(output_dir, "sampler_pos_start.pkl"), 'wb') as file:
                        pickle.dump([batch_sampler.sampler._pos_start, first_epoch], file)

            def load_model_hook(models, input_dir):
                pkl_path = os.path.join(input_dir, "sampler_pos_start.pkl")
                if os.path.exists(pkl_path):
                    with open(pkl_path, 'rb') as file:
                        loaded_number, _ = pickle.load(file)
                        batch_sampler.sampler._pos_start = max(loaded_number - args.dataloader_num_workers * accelerator.num_processes * 2, 0)
                    print(f"Load pkl from {pkl_path}. Get loaded_number = {loaded_number}.")
        else:
            # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
            def save_model_hook(models, weights, output_dir):
                if accelerator.is_main_process:
                    if args.use_ema:
                        ema_transformer3d.save_pretrained(os.path.join(output_dir, "transformer_ema"))

                    models[0].save_pretrained(os.path.join(output_dir, "transformer"))
                    save_lora_checkpoint(models[0], output_dir)
                    if not args.use_deepspeed:
                        weights.pop()

                    with open(os.path.join(output_dir, "sampler_pos_start.pkl"), 'wb') as file:
                        pickle.dump([batch_sampler.sampler._pos_start, first_epoch], file)

            def load_model_hook(models, input_dir):
                if args.use_ema:
                    ema_path = os.path.join(input_dir, "transformer_ema")
                    _, ema_kwargs = transformer_cls.load_config(ema_path, return_unused_kwargs=True)
                    load_model = transformer_cls.from_pretrained(
                        input_dir, subfolder="transformer_ema",
                        transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs'])
                    )
                    load_model = EMAModel(load_model.parameters(), model_cls=transformer_cls, model_config=load_model.config)
                    load_model.load_state_dict(ema_kwargs)

                    ema_transformer3d.load_state_dict(load_model.state_dict())
                    ema_transformer3d.to(accelerator.device)
                    del load_model

                for i in range(len(models)):
                    # pop models so that they are not loaded again
                    model = models.pop()

                    # load diffusers style into model
                    load_model = transformer_cls.from_pretrained(
                        input_dir, subfolder="transformer"
                    )
                    model.register_to_config(**load_model.config)

                    model.load_state_dict(load_model.state_dict(), strict=args.finetune_type != "lora")
                    load_lora_checkpoint(model, input_dir)
                    del load_model

                pkl_path = os.path.join(input_dir, "sampler_pos_start.pkl")
                if os.path.exists(pkl_path):
                    with open(pkl_path, 'rb') as file:
                        loaded_number, _ = pickle.load(file)
                        batch_sampler.sampler._pos_start = max(loaded_number - args.dataloader_num_workers * accelerator.num_processes * 2, 0)
                    print(f"Load pkl from {pkl_path}. Get loaded_number = {loaded_number}.")

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

        def save_custom_rng_state_hook(models, weights, output_dir):
            if torch_rng is None or rng is None:
                return
            rng_state_path = os.path.join(
                output_dir,
                f"custom_rng_state_rank{accelerator.process_index}.pkl",
            )
            with open(rng_state_path, "wb") as file:
                pickle.dump(
                    {
                        "torch_rng_state": torch_rng.get_state().cpu(),
                        "numpy_rng_state": rng.bit_generator.state,
                        "index_rng_state": index_rng.bit_generator.state,
                    },
                    file,
                )

        def load_custom_rng_state_hook(models, input_dir):
            if torch_rng is None or rng is None:
                return
            rng_state_path = os.path.join(
                input_dir,
                f"custom_rng_state_rank{accelerator.process_index}.pkl",
            )
            if not os.path.exists(rng_state_path):
                logger.warning(
                    "Custom RNG state is missing at %s; resumed noise/timestep sampling "
                    "will not be bitwise reproducible.",
                    rng_state_path,
                )
                return
            with open(rng_state_path, "rb") as file:
                rng_state = pickle.load(file)
            torch_rng.set_state(rng_state["torch_rng_state"])
            rng.bit_generator.state = rng_state["numpy_rng_state"]
            index_rng.bit_generator.state = rng_state["index_rng_state"]
            logger.info("Restored custom RNG state from %s", rng_state_path)

        accelerator.register_save_state_pre_hook(save_custom_rng_state_hook)
        accelerator.register_load_state_pre_hook(load_custom_rng_state_hook)

    if args.gradient_checkpointing:
        transformer3d.enable_gradient_checkpointing()

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Initialize the optimizer
    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )

        optimizer_cls = bnb.optim.AdamW8bit
    elif args.use_came:
        try:
            from came_pytorch import CAME
        except:
            raise ImportError(
                "Please install came_pytorch to use CAME. You can do so by running `pip install came_pytorch`"
            )

        optimizer_cls = CAME
    else:
        optimizer_cls = torch.optim.AdamW

    if args.finetune_type == "full":
        trainable_params_optim, full_finetune_summary = build_full_finetune_optimizer_groups(
            transformer=transformer3d,
            backbone_learning_rate=args.full_backbone_learning_rate,
            control_learning_rate=args.learning_rate,
        )
        if accelerator.is_main_process:
            accelerator.print(
                "[FULL_FINETUNE_GROUPS] "
                f"{json.dumps(full_finetune_summary, sort_keys=True)}"
            )
    else:
        trainable_params_optim = [
            {'params': [], 'lr': args.learning_rate},
            {'params': [], 'lr': args.learning_rate / 2},
        ]
        in_already = []
        for name, param in transformer3d.named_parameters():
            high_lr_flag = False
            if name in in_already:
                continue
            if args.finetune_type == "lora" and name.startswith("lora_network."):
                continue
            for trainable_module_name in args.trainable_modules:
                if trainable_module_name in name:
                    in_already.append(name)
                    high_lr_flag = True
                    trainable_params_optim[0]['params'].append(param)
                    if accelerator.is_main_process:
                        print(f"Set {name} to lr : {args.learning_rate}")
                    break
            if high_lr_flag:
                continue
            for trainable_module_name in args.trainable_modules_low_learning_rate:
                if trainable_module_name in name:
                    in_already.append(name)
                    trainable_params_optim[1]['params'].append(param)
                    if accelerator.is_main_process:
                        print(f"Set {name} to lr : {args.learning_rate / 2}")
                    break

    if lora_network is not None:
        lora_optimizer_groups, lora_group_summary = build_lora_optimizer_groups(
            lora_network=lora_network,
            default_learning_rate=args.lora_learning_rate,
            self_attn_learning_rate=args.lora_self_attn_learning_rate,
            cross_attn_learning_rate=args.lora_cross_attn_learning_rate,
            ffn_learning_rate=args.lora_ffn_learning_rate,
            register_cross_view_learning_rate=(
                args.lora_register_cross_view_learning_rate
            ),
            weight_decay=args.lora_weight_decay,
            strict_groups=args.strict_lora_only_trainables,
        )
        trainable_params_optim.extend(lora_optimizer_groups)
        if accelerator.is_main_process:
            accelerator.print(
                "[LORA_OPTIMIZER_GROUPS] "
                f"{json.dumps(lora_group_summary, sort_keys=True)}"
            )

    trainable_params_optim = [
        parameter_group
        for parameter_group in trainable_params_optim
        if parameter_group["params"]
    ]
    if not trainable_params_optim:
        raise RuntimeError("No trainable optimizer parameters were configured.")
    trainable_params = [
        parameter
        for parameter in transformer3d.parameters()
        if parameter.requires_grad
    ]

    if args.use_came:
        optimizer = optimizer_cls(
            trainable_params_optim,
            lr=args.learning_rate,
            # weight_decay=args.adam_weight_decay,
            betas=(0.9, 0.999, 0.9999), 
            eps=(1e-30, 1e-16)
        )
    else:
        optimizer = optimizer_cls(
            trainable_params_optim,
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
        )

    # Get the training dataset
    sample_n_frames_bucket_interval = vae.config.temporal_compression_ratio
    
    if args.fix_sample_size is not None and args.enable_bucket:
        args.video_sample_size = max(max(args.fix_sample_size), args.video_sample_size)
        args.image_sample_size = max(max(args.fix_sample_size), args.image_sample_size)
        args.training_with_video_token_length = False
        args.random_hw_adapt = False

    configured_camera_names = None
    if args.camera_names:
        configured_camera_names = [
            name.strip() for name in args.camera_names.split(",") if name.strip()
        ]
        if not configured_camera_names:
            raise ValueError("--camera_names was provided but no camera names were parsed.")

    # Get the dataset
    train_dataset = ImageVideoControlDataset(
        args.train_data_meta, args.train_data_dir,
        video_sample_size=args.video_sample_size, video_sample_stride=args.video_sample_stride, video_sample_n_frames=args.video_sample_n_frames, 
        video_repeat=args.video_repeat, 
        image_sample_size=args.image_sample_size,
        text_drop_ratio=args.text_drop_ratio,
        enable_bucket=args.enable_bucket, 
        enable_camera_info=args.train_mode == "control_camera_ref",
        enable_box_control=args.control_box_side_adapter,
        box_control_prefix=args.box_control_prefix,
        camera_names=configured_camera_names,
    )
    expected_camera_names = tuple(train_dataset.cam_names)
    if len(expected_camera_names) != int(args.num_camera_views):
        raise ValueError(
            "Dataset camera contract does not match --num_camera_views: "
            f"camera_names={expected_camera_names}, num_camera_views={args.num_camera_views}."
        )
    if accelerator.is_main_process:
        print(
            f"[CAMERA_CONTRACT] num_views={args.num_camera_views} "
            f"camera_names={expected_camera_names}",
            flush=True,
        )
    if args.train_sample_indices:
        selected_indices = []
        for raw_index in args.train_sample_indices.split(","):
            raw_index = raw_index.strip()
            if not raw_index:
                continue
            selected_indices.append(int(raw_index))
        if not selected_indices:
            raise ValueError("--train_sample_indices was provided but no valid indices were parsed.")
    elif args.max_train_samples is not None:
        if args.max_train_samples <= 0:
            raise ValueError("--max_train_samples must be positive when set.")
        selected_indices = list(range(min(args.max_train_samples, len(train_dataset.dataset))))
    else:
        selected_indices = None

    if selected_indices is not None:
        original_length = len(train_dataset.dataset)
        subset = []
        for original_index in selected_indices:
            if original_index < 0 or original_index >= original_length:
                raise IndexError(
                    f"Selected train sample index {original_index} is out of range for dataset length {original_length}."
                )
            item = dict(train_dataset.dataset[original_index])
            item["_original_idx"] = int(original_index)
            subset.append(item)
        train_dataset.dataset = subset
        train_dataset.length = len(subset)
        print(
            f"data scale after debug subset: {train_dataset.length} "
            f"(from {original_length}; original_indices={selected_indices[:20]}"
            f"{'...' if len(selected_indices) > 20 else ''})"
        )

    def worker_init_fn(_seed):
        _seed = _seed * 256
        def _worker_init_fn(worker_id):
            if os.environ.get("LOG_WORKER_INIT", "0") == "1":
                print(f"worker_init_fn with {_seed + worker_id}")
            np.random.seed(_seed + worker_id)
            random.seed(_seed + worker_id)
        return _worker_init_fn
    
    if args.enable_bucket:
        aspect_ratio_sample_size = {key : [x / 512 * args.video_sample_size for x in ASPECT_RATIO_512[key]] for key in ASPECT_RATIO_512.keys()}
        batch_sampler_generator = torch.Generator().manual_seed(args.seed)
        batch_sampler = AspectRatioBatchImageVideoSampler(
            sampler=RandomSampler(train_dataset, generator=batch_sampler_generator), dataset=train_dataset.dataset, 
            batch_size=args.train_batch_size, train_folder = args.train_data_dir, drop_last=True,
            aspect_ratios=aspect_ratio_sample_size,
        )

        def collate_fn(examples):
            if view_order_check_enabled(args):
                for sample_idx, example in enumerate(examples):
                    assert_surround_view_order(
                        example,
                        f"collate sample {sample_idx}",
                        expected_camera_names,
                    )

            def get_length_to_frame_num(token_length):
                if args.image_sample_size > args.video_sample_size:
                    sample_sizes = list(range(args.video_sample_size, args.image_sample_size + 1, 128))

                    if sample_sizes[-1] != args.image_sample_size:
                        sample_sizes.append(args.image_sample_size)
                else:
                    sample_sizes = [args.image_sample_size]
                
                length_to_frame_num = {
                    sample_size: min(token_length / sample_size / sample_size, args.video_sample_n_frames) // sample_n_frames_bucket_interval * sample_n_frames_bucket_interval + 1 for sample_size in sample_sizes
                }

                return length_to_frame_num

            def get_random_downsample_ratio(sample_size, image_ratio=[],
                                            all_choices=False, rng=None):
                def _create_special_list(length):
                    if length == 1:
                        return [1.0]
                    if length >= 2:
                        first_element = 0.90
                        remaining_sum = 1.0 - first_element
                        other_elements_value = remaining_sum / (length - 1)
                        special_list = [first_element] + [other_elements_value] * (length - 1)
                        return special_list
                        
                if sample_size >= 1536:
                    number_list = [1, 1.25, 1.5, 2, 2.5, 3] + image_ratio 
                elif sample_size >= 1024:
                    number_list = [1, 1.25, 1.5, 2] + image_ratio
                elif sample_size >= 768:
                    number_list = [1, 1.25, 1.5] + image_ratio
                elif sample_size >= 512:
                    number_list = [1] + image_ratio
                else:
                    number_list = [1]

                if all_choices:
                    return number_list

                number_list_prob = np.array(_create_special_list(len(number_list)))
                if rng is None:
                    return np.random.choice(number_list, p = number_list_prob)
                else:
                    return rng.choice(number_list, p = number_list_prob)

            # Get token length
            target_token_length = args.video_sample_n_frames * args.token_sample_size * args.token_sample_size
            length_to_frame_num = get_length_to_frame_num(target_token_length)

            # Create new output
            new_examples                 = {}
            new_examples["target_token_length"] = target_token_length
            new_examples["pixel_values"] = []
            new_examples["text"]         = []
            new_examples["idx"]          = []
            new_examples["cam_names"]    = []
            # Used in Control Mode
            new_examples["control_pixel_values"] = []
            if args.control_box_side_adapter:
                new_examples["box_control_pixel_values"] = []
            # Used in Control Ref Mode
            if args.train_mode != "control":
                new_examples["ref_pixel_values"] = []
                new_examples["clip_pixel_values"] = []
                new_examples["clip_idx"] = []
            # Used in Control Camera Ref Mode
            if args.train_mode == "control_camera_ref":
                new_examples["control_camera_values"] = []

            # Get downsample ratio in image and videos
            pixel_value     = examples[0]["pixel_values"]
            data_type       = examples[0]["data_type"]
            v, f, h, w, c      = np.shape(pixel_value)
            if data_type == 'image':
                random_downsample_ratio = 1 if not args.random_hw_adapt else get_random_downsample_ratio(args.image_sample_size, image_ratio=[args.image_sample_size / args.video_sample_size])

                aspect_ratio_sample_size = {key : [x / 512 * args.image_sample_size / random_downsample_ratio for x in ASPECT_RATIO_512[key]] for key in ASPECT_RATIO_512.keys()}
                aspect_ratio_random_crop_sample_size = {key : [x / 512 * args.image_sample_size / random_downsample_ratio for x in ASPECT_RATIO_RANDOM_CROP_512[key]] for key in ASPECT_RATIO_RANDOM_CROP_512.keys()}
                
                batch_video_length = args.video_sample_n_frames + sample_n_frames_bucket_interval
            else:
                if args.random_hw_adapt:
                    if args.training_with_video_token_length:
                        local_min_size = np.min(np.array([np.mean(np.array([np.shape(example["pixel_values"])[2], np.shape(example["pixel_values"])[3]])) for example in examples]))

                        def get_random_downsample_probability(choice_list, token_sample_size):
                            length = len(choice_list)
                            if length == 1:
                                return [1.0]  # If there's only one element, it gets all the probability
                            
                            # Find the index of the closest value to token_sample_size
                            closest_index = min(range(length), key=lambda i: abs(choice_list[i] - token_sample_size))
                            
                            # Assign 50% to the closest index
                            first_element = 0.50
                            remaining_sum = 1.0 - first_element
                            
                            # Distribute the remaining 50% evenly among the other elements
                            other_elements_value = remaining_sum / (length - 1) if length > 1 else 0.0
                            
                            # Construct the probability distribution
                            probability_list = [other_elements_value] * length
                            probability_list[closest_index] = first_element
                            
                            return probability_list

                        choice_list = [length for length in list(length_to_frame_num.keys()) if length < local_min_size * 1.25]
                        if len(choice_list) == 0:
                            choice_list = list(length_to_frame_num.keys())
                        probabilities = get_random_downsample_probability(choice_list, args.token_sample_size)
                        local_video_sample_size = np.random.choice(choice_list, p=probabilities)

                        random_downsample_ratio = args.video_sample_size / local_video_sample_size
                        batch_video_length = length_to_frame_num[local_video_sample_size]
                    else:
                        random_downsample_ratio = get_random_downsample_ratio(args.video_sample_size)
                        batch_video_length = args.video_sample_n_frames + sample_n_frames_bucket_interval
                else:
                    random_downsample_ratio = 1
                    batch_video_length = args.video_sample_n_frames + sample_n_frames_bucket_interval

                aspect_ratio_sample_size = {key : [x / 512 * args.video_sample_size / random_downsample_ratio for x in ASPECT_RATIO_512[key]] for key in ASPECT_RATIO_512.keys()}
                aspect_ratio_random_crop_sample_size = {key : [x / 512 * args.video_sample_size / random_downsample_ratio for x in ASPECT_RATIO_RANDOM_CROP_512[key]] for key in ASPECT_RATIO_RANDOM_CROP_512.keys()}

            if args.fix_sample_size is not None:
                fix_sample_size = [int(x / 16) * 16 for x in args.fix_sample_size]
            elif args.random_ratio_crop:
                if rng is None:
                    random_sample_size = aspect_ratio_random_crop_sample_size[
                        np.random.choice(list(aspect_ratio_random_crop_sample_size.keys()), p = ASPECT_RATIO_RANDOM_CROP_PROB)
                    ]
                else:
                    random_sample_size = aspect_ratio_random_crop_sample_size[
                        rng.choice(list(aspect_ratio_random_crop_sample_size.keys()), p = ASPECT_RATIO_RANDOM_CROP_PROB)
                    ]
                random_sample_size = [int(x / 16) * 16 for x in random_sample_size]
            else:
                closest_size, closest_ratio = get_closest_ratio(h, w, ratios=aspect_ratio_sample_size)
                closest_size = [int(x / 16) * 16 for x in closest_size]

            for example in examples:
                # To 0~1
                # pixel_values = torch.from_numpy(example["pixel_values"]).permute(0, 3, 1, 2).contiguous() #f h w c --> f c h w
                # pixel_values = pixel_values / 255.

                # control_pixel_values = torch.from_numpy(example["control_pixel_values"]).permute(0, 3, 1, 2).contiguous()
                # control_pixel_values = control_pixel_values / 255.

                # import pdb
                # pdb.set_trace()

                pixel_values = torch.from_numpy(example["pixel_values"]).flatten(0,1).permute(0, 3, 1, 2).contiguous() #v f h w c --> (vf) c h w
                pixel_values = pixel_values / 255.

                control_pixel_values = torch.from_numpy(example["control_pixel_values"]).flatten(0,1).permute(0, 3, 1, 2).contiguous()
                control_pixel_values = control_pixel_values / 255.
                if args.control_box_side_adapter:
                    box_control_pixel_values = torch.from_numpy(example["box_control_pixel_values"]).flatten(0,1).permute(0, 3, 1, 2).contiguous()
                    box_control_pixel_values = box_control_pixel_values / 255.

                if args.fix_sample_size is not None:
                    # Get adapt hw for resize
                    fix_sample_size = list(map(lambda x: int(x), fix_sample_size))
                    transform = transforms.Compose([
                        transforms.Resize(fix_sample_size, interpolation=transforms.InterpolationMode.BILINEAR),  # Image.BICUBIC
                        transforms.CenterCrop(fix_sample_size),
                        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
                    ])

                    transform_no_normalize = transforms.Compose([
                        transforms.Resize(fix_sample_size, interpolation=transforms.InterpolationMode.BILINEAR),  # Image.BICUBIC
                        transforms.CenterCrop(fix_sample_size),
                    ])
                elif args.random_ratio_crop:
                    # Get adapt hw for resize
                    b, c, h, w = pixel_values.size()
                    th, tw = random_sample_size
                    if th / tw > h / w:
                        nh = int(th)
                        nw = int(w / h * nh)
                    else:
                        nw = int(tw)
                        nh = int(h / w * nw)
                    
                    transform = transforms.Compose([
                        transforms.Resize([nh, nw]),
                        transforms.CenterCrop([int(x) for x in random_sample_size]),
                        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
                    ])
    
                    transform_no_normalize = transforms.Compose([
                        transforms.Resize([nh, nw]),
                        transforms.CenterCrop([int(x) for x in random_sample_size]),
                    ])
                else:
                    # Get adapt hw for resize
                    closest_size = list(map(lambda x: int(x), closest_size))
                    if closest_size[0] / h > closest_size[1] / w:
                        resize_size = closest_size[0], int(w * closest_size[0] / h)
                    else:
                        resize_size = int(h * closest_size[1] / w), closest_size[1]
                    
                    transform = transforms.Compose([
                        transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BILINEAR),  # Image.BICUBIC
                        transforms.CenterCrop(closest_size),
                        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
                    ])
    
                    transform_no_normalize = transforms.Compose([
                        transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BILINEAR),  # Image.BICUBIC
                        transforms.CenterCrop(closest_size),
                    ])
    
                new_examples["pixel_values"].append(transform(pixel_values).unflatten(0, (v, -1)))
                new_examples["control_pixel_values"].append(transform(control_pixel_values).unflatten(0, (v, -1)))
                if args.control_box_side_adapter:
                    new_examples["box_control_pixel_values"].append(transform(box_control_pixel_values).unflatten(0, (v, -1)))
            
                if args.train_mode == "control_camera_ref":
                    control_camera_values = example.get("control_camera_values", None)
                    if control_camera_values is None:
                        control_camera_values_size = (
                            new_examples["control_pixel_values"][-1].size()[0], 
                            6, 
                            new_examples["control_pixel_values"][-1].size()[2], 
                            new_examples["control_pixel_values"][-1].size()[3]
                        )
                        local_control_camera_values = torch.zeros(control_camera_values_size)
                        new_examples["control_camera_values"].append(local_control_camera_values)
                    else:
                        local_control_camera_values = process_pose_params(example["control_camera_values"], height=resize_size[0], width=resize_size[1]).permute(0, 3, 1, 2).contiguous()
                        new_examples["control_camera_values"].append(transform_no_normalize(local_control_camera_values))
                
                new_examples["text"].append(example["text"])
                new_examples["idx"].append(int(example.get("idx", -1)))
                new_examples["cam_names"].append(
                    tuple(example.get("cam_names", expected_camera_names))
                )
                # Magvae needs the number of frames to be 4n + 1.
                batch_video_length = int(
                    min(
                        batch_video_length,
                        (len(pixel_values) - 1) // sample_n_frames_bucket_interval * sample_n_frames_bucket_interval + 1, 
                    )
                )
                if batch_video_length == 0:
                    batch_video_length = 1

                if args.train_mode != "control":
                    if args.control_ref_image == "first_frame":
                        clip_index = 0
                    else:
                        def _create_special_list(length):
                            if length == 1:
                                return [1.0]
                            if length >= 2:
                                first_element = 0.40
                                remaining_sum = 1.0 - first_element
                                other_elements_value = remaining_sum / (length - 1)
                                special_list = [first_element] + [other_elements_value] * (length - 1)
                                return special_list
                        number_list_prob = np.array(_create_special_list(len(new_examples["pixel_values"][-1])))
                        clip_index = np.random.choice(list(range(len(new_examples["pixel_values"][-1]))), p = number_list_prob)
                    new_examples["clip_idx"].append(clip_index)

                    # ref_pixel_values = new_examples["pixel_values"][-1][clip_index].unsqueeze(0)
                    ref_pixel_values = new_examples["pixel_values"][-1][:, clip_index:clip_index+1] #unsqueeze a seq dim to match whole video sequence
                    new_examples["ref_pixel_values"].append(ref_pixel_values)

                    # clip_pixel_values = new_examples["pixel_values"][-1][clip_index].permute(1, 2, 0).contiguous()
                    clip_pixel_values = new_examples["pixel_values"][-1][:, clip_index].permute(0, 2, 3, 1).contiguous()
                    clip_pixel_values = (clip_pixel_values * 0.5 + 0.5) * 255
                    new_examples["clip_pixel_values"].append(clip_pixel_values)

            # Limit the number of frames to the same
            new_examples["pixel_values"] = torch.stack([example[:, :batch_video_length] for example in new_examples["pixel_values"]])
            new_examples["control_pixel_values"] = torch.stack([example[:, :batch_video_length] for example in new_examples["control_pixel_values"]])
            if args.control_box_side_adapter:
                new_examples["box_control_pixel_values"] = torch.stack([example[:, :batch_video_length] for example in new_examples["box_control_pixel_values"]])
            new_examples["idx"] = torch.tensor(new_examples["idx"], dtype=torch.long)

            if args.train_mode != "control":
                new_examples["ref_pixel_values"] = torch.stack([example[:, :batch_video_length] for example in new_examples["ref_pixel_values"]])
                new_examples["clip_pixel_values"] = torch.stack([example for example in new_examples["clip_pixel_values"]])
                new_examples["clip_idx"] = torch.tensor(new_examples["clip_idx"])
            if args.train_mode == "control_camera_ref":
                new_examples["control_camera_values"] = torch.stack([example[:batch_video_length] for example in new_examples["control_camera_values"]])

            # Encode prompts when enable_text_encoder_in_dataloader=True
            if args.enable_text_encoder_in_dataloader:
                prompt_ids = tokenizer(
                    new_examples['text'], 
                    max_length=args.tokenizer_max_length, 
                    padding="max_length", 
                    add_special_tokens=True, 
                    truncation=True, 
                    return_tensors="pt"
                )
                encoder_hidden_states = text_encoder(
                    prompt_ids.input_ids
                )[0]
                new_examples['encoder_attention_mask'] = prompt_ids.attention_mask
                new_examples['encoder_hidden_states'] = encoder_hidden_states

            return new_examples
        
        dataloader_kwargs = {
            "persistent_workers": args.dataloader_num_workers != 0,
            "num_workers": args.dataloader_num_workers,
            "pin_memory": args.dataloader_pin_memory,
            "worker_init_fn": worker_init_fn(args.seed + accelerator.process_index),
        }
        if args.dataloader_num_workers != 0 and args.dataloader_prefetch_factor is not None:
            dataloader_kwargs["prefetch_factor"] = args.dataloader_prefetch_factor

        # DataLoaders creation:
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=collate_fn,
            **dataloader_kwargs,
        )
    else:
        # DataLoaders creation:
        batch_sampler_generator = torch.Generator().manual_seed(args.seed)
        batch_sampler = ImageVideoSampler(RandomSampler(train_dataset, generator=batch_sampler_generator), train_dataset, args.train_batch_size)
        dataloader_kwargs = {
            "persistent_workers": args.dataloader_num_workers != 0,
            "num_workers": args.dataloader_num_workers,
            "pin_memory": args.dataloader_pin_memory,
            "worker_init_fn": worker_init_fn(args.seed + accelerator.process_index),
        }
        if args.dataloader_num_workers != 0 and args.dataloader_prefetch_factor is not None:
            dataloader_kwargs["prefetch_factor"] = args.dataloader_prefetch_factor
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_sampler=batch_sampler, 
            **dataloader_kwargs,
        )

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    # Prepare everything with our `accelerator`.
    transformer3d, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer3d, optimizer, train_dataloader, lr_scheduler
    )
    if args.control_occ_side_adapter:
        unwrapped_transformer3d = accelerator.unwrap_model(transformer3d)
        unwrapped_transformer3d.occ_side_adapter.to(dtype=side_adapter_dtype)
        unwrapped_transformer3d.occ_side_gates.data = unwrapped_transformer3d.occ_side_gates.data.to(side_adapter_dtype)
        if accelerator.is_main_process:
            accelerator.print(f"Keep OCC side adapter trainable parameters in {side_adapter_dtype} after accelerator.prepare().")
    if args.control_box_side_adapter:
        unwrapped_transformer3d = accelerator.unwrap_model(transformer3d)
        unwrapped_transformer3d.box_side_adapter.to(dtype=side_adapter_dtype)
        unwrapped_transformer3d.box_side_gates.data = unwrapped_transformer3d.box_side_gates.data.to(side_adapter_dtype)
        if accelerator.is_main_process:
            accelerator.print(f"Keep box Gaussian side adapter trainable parameters in {side_adapter_dtype} after accelerator.prepare().")

    if fsdp_stage != 0:
        from functools import partial
        from videox_fun.dist import set_multi_gpus_devices, shard_model
        shard_fn = partial(shard_model, device_id=accelerator.device, param_dtype=weight_dtype)
        text_encoder = shard_fn(text_encoder)

    if args.use_ema:
        ema_transformer3d.to(accelerator.device)

    # Move text_encode and vae to gpu and cast to weight_dtype
    vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    if not args.enable_text_encoder_in_dataloader:
        text_encoder.to(accelerator.device if not args.low_vram else "cpu")
    if should_use_ref_clip_context(args):
        clip_image_encoder.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)

    # Distributed sharding can empty very small debug datasets even when the
    # pre-sharded dataloader contained a batch. Fail with an actionable message
    # instead of dividing by zero below.
    prepared_dataloader_length = len(train_dataloader)
    if prepared_dataloader_length == 0:
        raise ValueError(
            "Training dataloader is empty after distributed sharding. Increase "
            "the selected dataset/subset so every process receives a batch, or "
            "reduce the number of distributed processes."
        )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(prepared_dataloader_length / args.gradient_accumulation_steps)
    # print(len(train_dataloader), args.gradient_accumulation_steps, num_update_steps_per_epoch)
    # exit(-1)

    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        tracker_config.pop("validation_prompts")
        tracker_config.pop("trainable_modules")
        tracker_config.pop("trainable_modules_low_learning_rate")
        tracker_config.pop("fix_sample_size")
        tracker_config = sanitize_tracker_config(tracker_config)
        accelerator.init_trackers(args.tracker_project_name, tracker_config)

    # Function for unwrapping if model was compiled with `torch.compile`.
    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            global_step = int(path.split("-")[1])

            initial_global_step = global_step

            pkl_path = os.path.join(os.path.join(args.output_dir, path), "sampler_pos_start.pkl")
            loaded_number = None
            if os.path.exists(pkl_path):
                with open(pkl_path, 'rb') as file:
                    loaded_number, first_epoch = pickle.load(file)
            else:
                first_epoch = global_step // num_update_steps_per_epoch
            print(f"Load pkl from {pkl_path}. Get first_epoch = {first_epoch}.")

            accelerator.print(f"Resuming from checkpoint {path}")
            checkpoint_dir = os.path.join(args.output_dir, path)
            if args.resume_model_only:
                load_transformer_checkpoint_model_only(accelerator.unwrap_model(transformer3d), checkpoint_dir)
                if loaded_number is not None:
                    batch_sampler.sampler._pos_start = max(
                        loaded_number - args.dataloader_num_workers * accelerator.num_processes * 2,
                        0,
                    )
                    accelerator.print(
                        f"Model-only resume restored sampler position from {loaded_number} "
                        f"to {batch_sampler.sampler._pos_start}."
                    )
                for _ in range(initial_global_step):
                    lr_scheduler.step()
                accelerator.print(
                    f"Model-only resume loaded weights from {path}; "
                    "optimizer and scheduler states were rebuilt."
                )
            else:
                accelerator.load_state(checkpoint_dir)
                if args.resume_rebase_lr_scheduler:
                    rebase_summary = rebase_resume_lr_scheduler(lr_scheduler, accelerator)
                    accelerator.print(
                        "[RESUME_LR_REBASE] "
                        + json.dumps(rebase_summary, sort_keys=True)
                    )
    else:
        initial_global_step = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )
    rolling_global_losses = deque(maxlen=100)

    def gather_optional_scalar(value):
        resolved_value = float("nan") if value is None else float(value)
        scalar = torch.tensor(
            [resolved_value],
            device=accelerator.device,
            dtype=torch.float32,
        )
        gathered = accelerator.gather(scalar)
        finite_values = gathered[torch.isfinite(gathered)]
        if finite_values.numel() == 0:
            return float("nan")
        return float(finite_values.mean().item())

    def mean_or_nan(values):
        return float(sum(values) / len(values)) if values else float("nan")

    if args.multi_stream and args.train_mode != "normal":
        # create extra cuda streams to speedup inpaint vae computation
        vae_stream_1 = torch.cuda.Stream()
        vae_stream_2 = torch.cuda.Stream()
    else:
        vae_stream_1 = None
        vae_stream_2 = None
    if args.control_occ_side_adapter and args.occ_side_vae_fp32:
        vae_stream_1 = None
        vae_stream_2 = None

    if args.train_sampling_start_index < 0:
        raise ValueError("--train_sampling_start_index must be non-negative.")
    max_sampling_steps = noise_scheduler.config.num_train_timesteps - args.train_sampling_start_index
    if max_sampling_steps <= 0:
        raise ValueError(
            f"--train_sampling_start_index={args.train_sampling_start_index} leaves no valid timesteps "
            f"for num_train_timesteps={noise_scheduler.config.num_train_timesteps}."
        )
    effective_train_sampling_steps = min(args.train_sampling_steps, max_sampling_steps)
    if effective_train_sampling_steps != args.train_sampling_steps and accelerator.is_main_process:
        accelerator.print(
            f"Clamp train_sampling_steps from {args.train_sampling_steps} to {effective_train_sampling_steps} "
            f"because train_sampling_start_index={args.train_sampling_start_index}."
        )
    if args.low_sigma_mixture_sampling:
        idx_sampling = LowSigmaMixtureSampling(
            sigmas=noise_scheduler.sigmas,
            num_idx=effective_train_sampling_steps,
            start_num_idx=args.train_sampling_start_index,
            low_sigma_ratio=args.low_sigma_mixture_ratio,
            low_sigma_max=args.low_sigma_mixture_max,
            rank=accelerator.process_index,
            world_size=accelerator.num_processes,
        )
        if accelerator.is_main_process:
            accelerator.print(
                "[LOW_SIGMA_MIXTURE_SAMPLER] "
                f"{json.dumps(idx_sampling.describe(), sort_keys=True)}"
            )
    elif args.sigma_stratified_sampling:
        idx_sampling = StratifiedSigmaSampling(
            sigmas=noise_scheduler.sigmas,
            num_idx=effective_train_sampling_steps,
            start_num_idx=args.train_sampling_start_index,
            ratios=args.sigma_stratified_ratios,
            low_sigma_max=args.sigma_stratified_low_max,
            mid_sigma_max=args.sigma_stratified_mid_max,
            rank=accelerator.process_index,
            world_size=accelerator.num_processes,
        )
        if accelerator.is_main_process:
            accelerator.print(
                "[SIGMA_STRATIFIED_SAMPLER] "
                f"{json.dumps(idx_sampling.describe(), sort_keys=True)}"
            )
    else:
        idx_sampling = DiscreteSampling(
            effective_train_sampling_steps,
            uniform_sampling=args.uniform_sampling,
            start_num_idx=args.train_sampling_start_index,
        )
    if hasattr(idx_sampling, "call_index") and initial_global_step > 0:
        idx_sampling.call_index = (
            initial_global_step * args.gradient_accumulation_steps
        )
        if accelerator.is_main_process:
            accelerator.print(
                "[SIGMA_SAMPLER_RESUME] "
                f"call_index={idx_sampling.call_index} "
                f"global_step={initial_global_step} "
                f"gradient_accumulation_steps={args.gradient_accumulation_steps}"
            )

    def debug_tensor_stats(name, tensor):
        if tensor is None:
            return False
        detached = tensor.detach()
        finite = torch.isfinite(detached)
        all_finite = bool(finite.all().item())
        with torch.no_grad():
            safe = torch.nan_to_num(detached.float(), nan=0.0, posinf=0.0, neginf=0.0)
            finite_count = int(finite.sum().item())
            numel = detached.numel()
            nan_count = int(torch.isnan(detached).sum().item())
            posinf_count = int(torch.isposinf(detached).sum().item())
            neginf_count = int(torch.isneginf(detached).sum().item())
            msg = (
                f"[NONFINITE_DEBUG][rank={accelerator.process_index}][step={global_step}] "
                f"{name}: finite={all_finite} dtype={detached.dtype} shape={tuple(detached.shape)} "
                f"finite_count={finite_count}/{numel} nan={nan_count} "
                f"posinf={posinf_count} neginf={neginf_count} "
                f"min={safe.min().item():.6g} max={safe.max().item():.6g} "
                f"mean={safe.mean().item():.6g} std={safe.std().item():.6g}"
            )
        if not all_finite:
            print(msg, flush=True)
        return not all_finite

    def debug_trainable_param_stats(stage):
        bad = False
        for name, param in accelerator.unwrap_model(transformer3d).named_parameters():
            if not param.requires_grad:
                continue
            if not torch.isfinite(param.detach()).all().item():
                bad = True
                debug_tensor_stats(f"{stage}.param.{name}", param)
        return bad

    def debug_trainable_grad_stats(stage):
        bad = False
        for name, param in accelerator.unwrap_model(transformer3d).named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            if not torch.isfinite(param.grad.detach()).all().item():
                bad = True
                debug_tensor_stats(f"{stage}.grad.{name}", param.grad)
        return bad

    def raise_if_any_rank_nonfinite(local_bad, message):
        bad_flag = torch.tensor(
            [1 if local_bad else 0],
            device=accelerator.device,
            dtype=torch.int32,
        )
        any_bad = bool(accelerator.gather(bad_flag).max().item())
        if any_bad:
            raise RuntimeError(message)

    def collect_register_cross_view_gate_stats(include_grad=True):
        gate_values = []
        gate_grads = []
        for name, param in accelerator.unwrap_model(transformer3d).named_parameters():
            if "register_cross_view_gate" not in name:
                continue
            gate_values.append(param.detach().float().reshape(-1))
            if include_grad and param.grad is not None:
                gate_grads.append(param.grad.detach().float().abs().reshape(-1))
        if gate_values:
            gate_value = float(torch.cat(gate_values).mean().item())
        else:
            gate_value = float("nan")
        if gate_grads:
            gate_grad = float(torch.cat(gate_grads).mean().item())
        else:
            gate_grad = float("nan")
        return gate_value, gate_grad

    def sanitize_trainable_gradients():
        clip_value = float(args.occ_side_grad_clip_value)
        with torch.no_grad():
            for param in accelerator.unwrap_model(transformer3d).parameters():
                if not param.requires_grad or param.grad is None:
                    continue
                if clip_value > 0:
                    param.grad.nan_to_num_(nan=0.0, posinf=clip_value, neginf=-clip_value)
                    param.grad.clamp_(min=-clip_value, max=clip_value)
                else:
                    param.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

    for epoch in range(first_epoch, args.num_train_epochs):
        if global_step >= args.max_train_steps:
            break
        train_loss = 0.0
        accum_sample_ids = []
        accum_timestep_means = []
        accum_sigma_means = []
        accum_sigma_bin_loss_sums = {}
        accum_sigma_bin_counts = {}
        accum_prompt_empty_ratios = []
        accum_prompt_previews = []
        accum_ref_keep_ratios = []
        accum_ref_latent_keep_ratios = []
        accum_ref_full_keep_ratios = []
        accum_ref_clip_keep_ratios = []
        accum_detail_lora_scales = []
        accum_detail_gradient_losses = []
        accum_detail_laplacian_losses = []
        accum_raw_flow_losses = []
        accum_weighted_flow_losses = []
        accum_flow_loss_weights = []
        accum_low_sigma_fractions = []
        accum_low_sigma_component_fractions = []
        last_local_step_loss = float("nan")
        last_global_micro_loss = float("nan")
        last_register_cross_view_gate = float("nan")
        last_register_cross_view_gate_grad = float("nan")
        last_lora_group_grad_norms = {
            group_name: float("nan") for group_name in LORA_PARAMETER_GROUPS
        }
        last_lora_group_update_norms = {
            group_name: float("nan") for group_name in LORA_PARAMETER_GROUPS
        }
        last_total_grad_norm = float("nan")
        last_clip_max_grad_norm = float("nan")
        batch_sampler.sampler.generator = torch.Generator().manual_seed(args.seed + epoch)
        for step, batch in enumerate(train_dataloader):
            if view_order_check_enabled(args):
                assert_surround_view_order(
                    batch,
                    f"train batch epoch={epoch} step={step}",
                    expected_camera_names,
                )

            # print(batch['pixel_values'].shape)
            # import pdb
            # pdb.set_trace()
            # exit(-1)

            # Data batch sanity check
            if epoch == first_epoch and step == 0:
                if accelerator.is_main_process:
                    debug_path = save_first_batch_debug_inputs(batch, args.output_dir)
                    if debug_path is not None:
                        accelerator.print(f"Saved first-batch RGB/OCC/Box debug inputs to {debug_path}")

                pixel_values, texts = batch['pixel_values'].cpu(), batch['text']
                control_pixel_values = batch["control_pixel_values"].cpu()
                box_control_pixel_values = batch["box_control_pixel_values"].cpu() if args.control_box_side_adapter else None

                pixel_values = rearrange(pixel_values[0], "b f c h w -> b c f h w")
                control_pixel_values = rearrange(control_pixel_values[0], "b f c h w -> b c f h w")
                if box_control_pixel_values is not None:
                    box_control_pixel_values = rearrange(box_control_pixel_values[0], "b f c h w -> b c f h w")

                os.makedirs(os.path.join(args.output_dir, "sanity_check"), exist_ok=True)

                gif_name = f'{global_step}-mv'
                save_videos_grid(pixel_values, f"{args.output_dir}/sanity_check/{gif_name[:10]}.gif", rescale=True, n_rows = 3)
                save_videos_grid(control_pixel_values, f"{args.output_dir}/sanity_check/{gif_name[:10]}_control.gif", rescale=True, n_rows = 3)
                if box_control_pixel_values is not None:
                    save_videos_grid(box_control_pixel_values, f"{args.output_dir}/sanity_check/{gif_name[:10]}_box_control.gif", rescale=True, n_rows = 3)
                
                if args.train_mode != "control":
                    ref_pixel_values = batch["ref_pixel_values"].cpu()
                    ref_pixel_values = rearrange(ref_pixel_values[0], "b f c h w -> b c f h w")

                    gif_name = f'{global_step}-mv'
                    save_videos_grid(ref_pixel_values, f"{args.output_dir}/sanity_check/{gif_name[:10]}_ref.gif", rescale=True, n_rows = 3)

            # print("Sanity Check!")
            # exit(-1)

            with accelerator.accumulate(transformer3d):
                # Convert images to latent space
                pixel_values = batch["pixel_values"].to(weight_dtype)
                control_pixel_values = batch["control_pixel_values"].to(weight_dtype)
                box_control_pixel_values = batch["box_control_pixel_values"].to(weight_dtype) if args.control_box_side_adapter else None

                # flatten the batch_size and multi_view_dim
                pixel_values = pixel_values.flatten(0, 1)
                control_pixel_values = control_pixel_values.flatten(0, 1)
                if box_control_pixel_values is not None:
                    box_control_pixel_values = box_control_pixel_values.flatten(0, 1)

                if args.train_mode == "control_camera_ref":
                    control_camera_values = batch["control_camera_values"].to(weight_dtype)

                # Increase the batch size when the length of the latent sequence of the current sample is small
                if args.auto_tile_batch_size and args.training_with_video_token_length and zero_stage != 3:
                    if args.video_sample_n_frames * args.token_sample_size * args.token_sample_size // 16 >= pixel_values.size()[1] * pixel_values.size()[3] * pixel_values.size()[4]:
                        pixel_values = torch.tile(pixel_values, (4, 1, 1, 1, 1))
                        control_pixel_values = torch.tile(control_pixel_values, (4, 1, 1, 1, 1))
                        if box_control_pixel_values is not None:
                            box_control_pixel_values = torch.tile(box_control_pixel_values, (4, 1, 1, 1, 1))
                        if args.train_mode == "control_camera_ref":
                            control_camera_values = torch.tile(control_camera_values, (4, 1, 1, 1, 1))
                        if args.enable_text_encoder_in_dataloader:
                            batch['encoder_hidden_states'] = torch.tile(batch['encoder_hidden_states'], (4, 1, 1))
                            batch['encoder_attention_mask'] = torch.tile(batch['encoder_attention_mask'], (4, 1))
                        else:
                            batch['text'] = batch['text'] * 4
                    elif args.video_sample_n_frames * args.token_sample_size * args.token_sample_size // 4 >= pixel_values.size()[1] * pixel_values.size()[3] * pixel_values.size()[4]:
                        pixel_values = torch.tile(pixel_values, (2, 1, 1, 1, 1))
                        control_pixel_values = torch.tile(control_pixel_values, (2, 1, 1, 1, 1))
                        if box_control_pixel_values is not None:
                            box_control_pixel_values = torch.tile(box_control_pixel_values, (2, 1, 1, 1, 1))
                        if args.train_mode == "control_camera_ref":
                            control_camera_values = torch.tile(control_camera_values, (2, 1, 1, 1, 1))
                        if args.enable_text_encoder_in_dataloader:
                            batch['encoder_hidden_states'] = torch.tile(batch['encoder_hidden_states'], (2, 1, 1))
                            batch['encoder_attention_mask'] = torch.tile(batch['encoder_attention_mask'], (2, 1))
                        else:
                            batch['text'] = batch['text'] * 2
                
                if args.train_mode != "control":
                    ref_pixel_values = batch["ref_pixel_values"].to(weight_dtype).flatten(0, 1)
                    clip_pixel_values = batch["clip_pixel_values"].flatten(0, 1)

                    clip_idx = batch["clip_idx"]
                    # Increase the batch size when the length of the latent sequence of the current sample is small
                    if args.auto_tile_batch_size and args.training_with_video_token_length and zero_stage != 3:
                        if args.video_sample_n_frames * args.token_sample_size * args.token_sample_size // 16 >= pixel_values.size()[1] * pixel_values.size()[3] * pixel_values.size()[4]:
                            clip_pixel_values = torch.tile(clip_pixel_values, (4, 1, 1, 1))
                            ref_pixel_values = torch.tile(ref_pixel_values, (4, 1, 1, 1, 1))
                            clip_idx = torch.tile(clip_idx, (4,))
                        elif args.video_sample_n_frames * args.token_sample_size * args.token_sample_size // 4 >= pixel_values.size()[1] * pixel_values.size()[3] * pixel_values.size()[4]:
                            clip_pixel_values = torch.tile(clip_pixel_values, (2, 1, 1, 1))
                            ref_pixel_values = torch.tile(ref_pixel_values, (2, 1, 1, 1, 1))
                            clip_idx = torch.tile(clip_idx, (2,))

                if args.random_frame_crop:
                    def _create_special_list(length):
                        if length == 1:
                            return [1.0]
                        if length >= 2:
                            last_element = 0.90
                            remaining_sum = 1.0 - last_element
                            other_elements_value = remaining_sum / (length - 1)
                            special_list = [other_elements_value] * (length - 1) + [last_element]
                            return special_list
                    select_frames = [_tmp for _tmp in list(range(sample_n_frames_bucket_interval + 1, args.video_sample_n_frames + sample_n_frames_bucket_interval, sample_n_frames_bucket_interval))]
                    select_frames_prob = np.array(_create_special_list(len(select_frames)))
                    
                    if len(select_frames) != 0:
                        if rng is None:
                            temp_n_frames = np.random.choice(select_frames, p = select_frames_prob)
                        else:
                            temp_n_frames = rng.choice(select_frames, p = select_frames_prob)
                    else:
                        temp_n_frames = 1

                    # Magvae needs the number of frames to be 4n + 1.
                    temp_n_frames = (temp_n_frames - 1) // sample_n_frames_bucket_interval + 1

                    pixel_values = pixel_values[:, :temp_n_frames, :, :]
                    control_pixel_values = control_pixel_values[:, :temp_n_frames, :, :]
                    if box_control_pixel_values is not None:
                        box_control_pixel_values = box_control_pixel_values[:, :temp_n_frames, :, :]
                    
                # Keep all node same token length to accelerate the traning when resolution grows.
                if args.keep_all_node_same_token_length:
                    if args.token_sample_size > 256:
                        numbers_list = list(range(256, args.token_sample_size + 1, 128))

                        if numbers_list[-1] != args.token_sample_size:
                            numbers_list.append(args.token_sample_size)
                    else:
                        numbers_list = [256]
                    numbers_list = [_number * _number * args.video_sample_n_frames for _number in  numbers_list]
            
                    actual_token_length = index_rng.choice(numbers_list)
                    actual_video_length = (min(
                            actual_token_length / pixel_values.size()[-1] / pixel_values.size()[-2], args.video_sample_n_frames
                    ) - 1) // sample_n_frames_bucket_interval * sample_n_frames_bucket_interval + 1
                    actual_video_length = int(max(actual_video_length, 1))

                    # Magvae needs the number of frames to be 4n + 1.
                    actual_video_length = (actual_video_length - 1) // sample_n_frames_bucket_interval + 1

                    pixel_values = pixel_values[:, :actual_video_length, :, :]
                    control_pixel_values = control_pixel_values[:, :actual_video_length, :, :]
                    if box_control_pixel_values is not None:
                        box_control_pixel_values = box_control_pixel_values[:, :actual_video_length, :, :]

                if args.low_vram:
                    torch.cuda.empty_cache()
                    vae.to(accelerator.device)
                    if should_use_ref_clip_context(args):
                        clip_image_encoder.to(accelerator.device)
                    if not args.enable_text_encoder_in_dataloader:
                        text_encoder.to("cpu")

                full_ref = None
                occ_full_ref = None
                clip_context = None
                occ_context_latents = None
                occ_side_latents = None
                box_side_latents = None
                ref_keep_ratio_for_logging = None
                ref_latent_keep_ratio_for_logging = None
                ref_full_keep_ratio_for_logging = None
                ref_clip_keep_ratio_for_logging = None

                with torch.no_grad():
                    # This way is quicker when batch grows up
                    def _batch_encode_vae(pixel_values, force_fp32=False):
                        pixel_values = rearrange(pixel_values, "b f c h w -> b c f h w")
                        bs = args.vae_mini_batch
                        new_pixel_values = []
                        vae_dtype = next(vae.parameters()).dtype
                        if force_fp32 and vae_dtype != torch.float32:
                            vae.to(dtype=torch.float32)
                        try:
                            vae_context = torch.cuda.amp.autocast(enabled=False) if force_fp32 else contextlib.nullcontext()
                            with vae_context:
                                for i in range(0, pixel_values.shape[0], bs):
                                    pixel_values_bs = pixel_values[i : i + bs]
                                    if force_fp32:
                                        pixel_values_bs = pixel_values_bs.float()
                                    pixel_values_bs = vae.encode(pixel_values_bs)[0]
                                    pixel_values_bs = pixel_values_bs.sample()
                                    new_pixel_values.append(pixel_values_bs)
                        finally:
                            if force_fp32 and vae_dtype != torch.float32:
                                vae.to(dtype=vae_dtype)
                        return torch.cat(new_pixel_values, dim = 0)
                    if vae_stream_1 is not None:
                        vae_stream_1.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(vae_stream_1):
                            latents = _batch_encode_vae(pixel_values)
                    else:
                        latents = _batch_encode_vae(pixel_values)

                    if args.train_mode != "control_camera_ref":
                        control_latents = _batch_encode_vae(
                            control_pixel_values,
                            force_fp32=args.control_occ_side_adapter and args.occ_side_vae_fp32,
                        )
                        control_latents = torch.nan_to_num(control_latents)
                        if args.occ_latent_clip_value is not None and args.occ_latent_clip_value > 0:
                            control_latents = control_latents.clamp(
                                -args.occ_latent_clip_value,
                                args.occ_latent_clip_value,
                            )
                        occ_semantic_latents = control_latents[:, :latents.size(1)].clone()
                        if args.control_occ_side_adapter:
                            occ_side_latents = occ_semantic_latents
                            control_latents = None
                        else:
                            # Make control latents to zero
                            for bs_index in range(control_latents.size()[0]):
                                if rng is None:
                                    zero_init_control_latents_conv_in = np.random.choice([0, 1], p = [0.90, 0.10])
                                else:
                                    zero_init_control_latents_conv_in = rng.choice([0, 1], p = [0.90, 0.10])

                                if zero_init_control_latents_conv_in:
                                    control_latents[bs_index] = control_latents[bs_index] * 0
                        if args.control_occ_full_ref:
                            occ_full_ref = occ_semantic_latents.mean(dim=2)
                            for bs_index in range(occ_full_ref.size()[0]):
                                if rng is None:
                                    zero_init_occ_full_ref = np.random.choice(
                                        [True, False],
                                        p=[args.occ_full_ref_dropout, 1 - args.occ_full_ref_dropout],
                                    )
                                else:
                                    zero_init_occ_full_ref = rng.choice(
                                        [True, False],
                                        p=[args.occ_full_ref_dropout, 1 - args.occ_full_ref_dropout],
                                    )
                                if zero_init_occ_full_ref:
                                    occ_full_ref[bs_index] = occ_full_ref[bs_index] * 0
                        if args.control_occ_clip_context:
                            occ_context_latents = occ_semantic_latents
                        if args.control_box_side_adapter:
                            box_latents = _batch_encode_vae(
                                box_control_pixel_values,
                                force_fp32=args.box_side_vae_fp32,
                            )
                            box_latents = torch.nan_to_num(box_latents)
                            if args.box_latent_clip_value is not None and args.box_latent_clip_value > 0:
                                box_latents = box_latents.clamp(
                                    -args.box_latent_clip_value,
                                    args.box_latent_clip_value,
                                )
                            box_side_latents = box_latents[:, :latents.size(1)].clone()
                            if args.box_condition_dropout > 0:
                                for bs_index in range(box_side_latents.size(0)):
                                    if rng is None:
                                        drop_box = np.random.choice(
                                            [True, False],
                                            p=[args.box_condition_dropout, 1 - args.box_condition_dropout],
                                        )
                                    else:
                                        drop_box = rng.choice(
                                            [True, False],
                                            p=[args.box_condition_dropout, 1 - args.box_condition_dropout],
                                        )
                                    if drop_box:
                                        box_side_latents[bs_index] = box_side_latents[bs_index] * 0
                        control_camera_latents = None
                    else:
                        control_latents = None
                        control_camera_latents = rearrange(control_camera_values, "b f c h w -> b c f h w")
                        control_camera_latents = torch.concat(
                            [
                                torch.repeat_interleave(control_camera_latents[:, :, 0:1], repeats=4, dim=2), 
                                control_camera_latents[:, :, 1:]
                            ], dim=2
                        ).transpose(1, 2).contiguous()
                        control_camera_latents = control_camera_latents.view(control_camera_latents.shape[0], control_camera_latents.shape[1] // 4, 4, control_camera_latents.shape[2], control_camera_latents.shape[3], control_camera_latents.shape[4])
                        control_camera_latents = control_camera_latents.transpose(2, 3).contiguous()
                        control_camera_latents = control_camera_latents.view(control_camera_latents.shape[0], control_camera_latents.shape[1], control_camera_latents.shape[2] * 4, control_camera_latents.shape[4], control_camera_latents.shape[5])
                        control_camera_latents = control_camera_latents.transpose(1, 2)
                            
                    if uses_ref_image_condition(args):
                        ref_latents = _batch_encode_vae(ref_pixel_values)
                        num_views = max(1, int(args.num_camera_views))
                        ref_keep_mask = make_ref_keep_mask(
                            int(clip_idx.numel()),
                            num_views,
                            args.ref_image_dropout,
                            ref_latents.device,
                            rng,
                        )
                        if ref_keep_mask.numel() != ref_latents.size(0):
                            repeat_times = math.ceil(ref_latents.size(0) / max(1, ref_keep_mask.numel()))
                            ref_keep_mask = ref_keep_mask.repeat(repeat_times)[: ref_latents.size(0)]
                        ref_keep_ratio_for_logging = float(ref_keep_mask.float().mean().item())
                        clip_idx_device = clip_idx.to(ref_latents.device)
                        if args.add_full_ref_image_in_self_attention:
                            full_ref = ref_latents[:, :, 0].clone()

                        use_ref_latent_conv_in = args.train_mode in ("control_ref", "control_camera_ref")
                        ref_latents_conv_in = None
                        if use_ref_latent_conv_in:
                            ref_latents_conv_in = torch.zeros_like(latents).to(ref_latents.device, ref_latents.dtype)
                            ref_latents_conv_in[:, :, :1] = ref_latents

                        for bs_index in range(ref_latents.size()[0]):
                            seq_index = min(bs_index // num_views, clip_idx_device.numel() - 1)
                            if use_ref_latent_conv_in:
                                zero_ref_latent = (
                                    (not bool(ref_keep_mask[bs_index].item()))
                                    or int(clip_idx_device[seq_index].item()) != 0
                                    or (draw_dropout(args.ref_latent_dropout, rng) and latents.size()[1] != 1)
                                )
                                if zero_ref_latent:
                                    ref_latents_conv_in[bs_index, :, :1] = ref_latents_conv_in[bs_index, :, :1] * 0

                            if args.add_full_ref_image_in_self_attention:
                                zero_full_ref = (
                                    (not bool(ref_keep_mask[bs_index].item()))
                                    or (
                                        args.train_mode != "normal"
                                        and int(clip_idx_device[seq_index].item()) == 0
                                    )
                                    or draw_dropout(args.ref_full_dropout, rng)
                                )
                                if zero_full_ref:
                                    full_ref[bs_index] = full_ref[bs_index] * 0
                        if ref_latents_conv_in is not None:
                            ref_latent_keep_ratio_for_logging = float(
                                (ref_latents_conv_in[:, :, :1].detach().abs().flatten(1).sum(dim=1) > 0)
                                .float()
                                .mean()
                                .item()
                            )
                        if args.add_full_ref_image_in_self_attention and full_ref is not None:
                            ref_full_keep_ratio_for_logging = float(
                                (full_ref.detach().abs().flatten(1).sum(dim=1) > 0)
                                .float()
                                .mean()
                                .item()
                            )
                        if ref_latents_conv_in is not None:
                            if control_latents is None:
                                control_latents = ref_latents_conv_in
                            else:
                                control_latents = torch.cat([control_latents, ref_latents_conv_in], dim = 1)

                        if should_use_ref_clip_context(args):
                            clip_context = []
                            for bs_index, clip_pixel_value in enumerate(clip_pixel_values):
                                clip_image = Image.fromarray(np.uint8(clip_pixel_value.float().cpu().numpy()))
                                clip_image = TF.to_tensor(clip_image).sub_(0.5).div_(0.5).to(clip_image_encoder.device, weight_dtype)
                                _clip_context = clip_image_encoder([clip_image[:, None, :, :]])

                                zero_clip = (
                                    (not bool(ref_keep_mask[bs_index].item()))
                                    or draw_dropout(args.ref_clip_dropout, rng)
                                )
                                clip_context.append(_clip_context if not zero_clip else torch.zeros_like(_clip_context))

                            clip_context = torch.cat(clip_context)
                            ref_clip_keep_ratio_for_logging = float(
                                (clip_context.detach().abs().flatten(1).sum(dim=1) > 0)
                                .float()
                                .mean()
                                .item()
                            )
                    else:
                        if not args.control_occ_side_adapter:
                            mask_latents = torch.tile(
                                torch.zeros_like(latents)[:, :1].to(control_latents.device, control_latents.dtype),
                                [1, 4, 1, 1, 1],
                            )
                            masked_video_latents = torch.zeros_like(latents).to(
                                control_latents.device,
                                control_latents.dtype,
                            )
                            control_latents = torch.cat([control_latents, mask_latents, masked_video_latents], dim=1)
                                                
                # wait for latents = vae.encode(pixel_values) to complete
                if vae_stream_1 is not None:
                    torch.cuda.current_stream().wait_stream(vae_stream_1)

                if args.low_vram:
                    vae.to('cpu')
                    if should_use_ref_clip_context(args):
                        clip_image_encoder.to('cpu')
                    torch.cuda.empty_cache()
                    if not args.enable_text_encoder_in_dataloader:
                        text_encoder.to(accelerator.device)

                if args.enable_text_encoder_in_dataloader:
                    prompt_embeds = batch['encoder_hidden_states'].to(device=latents.device)
                else:
                    with torch.no_grad():
                        prompt_ids = tokenizer(
                            batch['text'], 
                            padding="max_length", 
                            max_length=args.tokenizer_max_length, 
                            truncation=True, 
                            add_special_tokens=True, 
                            return_tensors="pt"
                        )
                        text_input_ids = prompt_ids.input_ids
                        prompt_attention_mask = prompt_ids.attention_mask

                        seq_lens = prompt_attention_mask.gt(0).sum(dim=1).long()
                        prompt_embeds = text_encoder(text_input_ids.to(latents.device), attention_mask=prompt_attention_mask.to(latents.device))[0]
                        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]

                if args.low_vram and not args.enable_text_encoder_in_dataloader:
                    text_encoder.to('cpu')
                    torch.cuda.empty_cache()

                bsz, channel, num_frames, height, width = latents.size()
                noise = torch.randn(latents.size(), device=latents.device, generator=torch_rng, dtype=weight_dtype)

                sampling_component_value = float("nan")
                if args.low_sigma_mixture_sampling or args.sigma_stratified_sampling:
                    indices = idx_sampling(
                        1,
                        generator=torch_rng,
                        device=latents.device,
                    ).repeat(bsz)
                    indices = indices.long().cpu()
                    if args.low_sigma_mixture_sampling:
                        sampling_component_value = float(
                            idx_sampling.last_component == "low"
                        )
                elif not args.uniform_sampling:
                    u = compute_density_for_timestep_sampling(
                        weighting_scheme=args.weighting_scheme,
                        batch_size=bsz,
                        logit_mean=args.logit_mean,
                        logit_std=args.logit_std,
                        mode_scale=args.mode_scale,
                    )
                    indices = (u * noise_scheduler.config.num_train_timesteps).long()
                else:
                    # Sample a random timestep for each image
                    # timesteps = generate_timestep_with_lognorm(0, args.train_sampling_steps, (bsz,), device=latents.device, generator=torch_rng)
                    # timesteps = torch.randint(0, args.train_sampling_steps, (bsz,), device=latents.device, generator=torch_rng)

                    # indices = idx_sampling(bsz, generator=torch_rng, device=latents.device)
                    indices = idx_sampling(1, generator=torch_rng, device=latents.device).repeat(bsz) #@zhenya: we assume effect bsz=1
                    indices = indices.long().cpu()

                timesteps = noise_scheduler.timesteps[indices].to(device=latents.device)

                def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
                    sigmas = noise_scheduler.sigmas.to(device=accelerator.device, dtype=dtype)
                    schedule_timesteps = noise_scheduler.timesteps.to(accelerator.device)
                    timesteps = timesteps.to(accelerator.device)
                    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

                    sigma = sigmas[step_indices].flatten()
                    while len(sigma.shape) < n_dim:
                        sigma = sigma.unsqueeze(-1)
                    return sigma

                # Add noise according to flow matching.
                # zt = (1 - texp) * x + texp * z1
                sigmas = get_sigmas(timesteps, n_dim=latents.ndim, dtype=latents.dtype)
                noisy_latents = (1.0 - sigmas) * latents + sigmas * noise

                detail_schedule_active = (
                    args.detail_lora_sigma_gate
                    or args.detail_gradient_loss_weight > 0
                    or args.detail_laplacian_loss_weight > 0
                )
                detail_lora_scale = (
                    scalar_sigma_gate_from_batch(sigmas, detail_gate_config)
                    if detail_schedule_active
                    else 1.0
                )
                if args.detail_lora_sigma_gate:
                    lora_network.set_multiplier(detail_lora_scale)

                # Add noise
                target = noise - latents
                
                target_shape = (vae.latent_channels, num_frames, width, height)
                seq_len = math.ceil(
                    (target_shape[2] * target_shape[3]) /
                    (accelerator.unwrap_model(transformer3d).config.patch_size[1] * accelerator.unwrap_model(transformer3d).config.patch_size[2]) *
                    target_shape[1]
                )

                # print(noisy_latents.shape)
                # print(control_latents.shape)

                # import pdb
                # pdb.set_trace()

                if args.debug_nonfinite:
                    bad_before_forward = False
                    bad_before_forward |= debug_trainable_param_stats("before_forward")
                    bad_before_forward |= debug_tensor_stats("latents", latents)
                    bad_before_forward |= debug_tensor_stats("noisy_latents", noisy_latents)
                    bad_before_forward |= debug_tensor_stats("target", target)
                    bad_before_forward |= debug_tensor_stats("occ_side_latents", occ_side_latents)
                    bad_before_forward |= debug_tensor_stats("box_side_latents", box_side_latents)
                    raise_if_any_rank_nonfinite(
                        bad_before_forward,
                        "Non-finite value detected before transformer forward.",
                    )

                # Predict the noise residual
                with torch.cuda.amp.autocast(dtype=weight_dtype), torch.cuda.device(device=accelerator.device):
                    full_ref_input = occ_full_ref if args.control_occ_full_ref else (
                        full_ref if args.add_full_ref_image_in_self_attention else None
                    )
                    noise_pred = transformer3d(
                        x=noisy_latents,
                        context=repeat_prompt_embeds_per_view(
                            prompt_embeds,
                            int(args.num_camera_views),
                        ),
                        t=timesteps,
                        seq_len=seq_len,
                        y=None if args.control_occ_side_adapter else (
                            control_latents if args.train_mode in ("control", "control_ref") else None
                        ),
                        y_camera=control_camera_latents if args.train_mode == "control_camera_ref" else None,
                        clip_fea=clip_context if should_use_ref_clip_context(args) else None,
                        full_ref=full_ref_input,
                        occ_context_latents=occ_context_latents if args.control_occ_clip_context else None,
                        occ_side_latents=occ_side_latents if args.control_occ_side_adapter else None,
                        box_side_latents=box_side_latents if args.control_box_side_adapter else None,
                    )

                if args.debug_nonfinite:
                    raise_if_any_rank_nonfinite(
                        debug_tensor_stats("noise_pred", noise_pred),
                        "Non-finite value detected in transformer output.",
                    )
                
                def custom_mse_loss(noise_pred, target, weighting=None, threshold=50):
                    noise_pred = noise_pred.float()
                    target = target.float()
                    diff = noise_pred - target
                    mse_loss = F.mse_loss(noise_pred, target, reduction='none')
                    mask = (diff.abs() <= threshold).float()
                    masked_loss = mse_loss * mask
                    if weighting is not None:
                        masked_loss = masked_loss * weighting
                    sample_loss = masked_loss.flatten(start_dim=1).mean(dim=1)
                    final_loss = sample_loss.mean()
                    return final_loss, sample_loss
                
                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)
                _, sample_loss_for_logging = custom_mse_loss(
                    noise_pred.float(),
                    target.float(),
                    weighting.float(),
                )
                raw_flow_loss = sample_loss_for_logging.mean()
                flow_sample_weights = low_sigma_flow_loss_weights(
                    sigmas,
                    low_sigma_max=args.low_sigma_mixture_max,
                    low_sigma_weight=args.low_sigma_flow_loss_weight,
                ).to(device=sample_loss_for_logging.device)
                loss = (sample_loss_for_logging * flow_sample_weights).mean()
                weighted_flow_loss = loss

                detail_gradient_loss = loss.new_zeros((), dtype=torch.float32)
                detail_laplacian_loss = loss.new_zeros((), dtype=torch.float32)
                if (
                    args.detail_gradient_loss_weight > 0
                    or args.detail_laplacian_loss_weight > 0
                ):
                    predicted_clean_latents = reconstruct_clean_latents(
                        noisy_latents,
                        noise_pred,
                        sigmas,
                    )
                    if args.debug_nonfinite:
                        raise_if_any_rank_nonfinite(
                            debug_tensor_stats(
                                "predicted_clean_latents",
                                predicted_clean_latents,
                            ),
                            "Non-finite predicted clean latents detected.",
                        )
                    if args.detail_gradient_loss_weight > 0:
                        detail_gradient_loss = spatial_gradient_l1_loss(
                            predicted_clean_latents,
                            latents,
                        )
                    if args.detail_laplacian_loss_weight > 0:
                        detail_laplacian_loss = spatial_laplacian_l1_loss(
                            predicted_clean_latents,
                            latents,
                        )

                if args.debug_nonfinite:
                    bad_loss = debug_tensor_stats("loss", loss)
                    if bad_loss:
                        debug_tensor_stats("weighting", weighting)
                    raise_if_any_rank_nonfinite(
                        bad_loss,
                        "Non-finite loss detected.",
                    )

                if args.motion_sub_loss and noise_pred.size()[1] > 2:
                    gt_sub_noise = noise_pred[:, :, 1:].float() - noise_pred[:, :, :-1].float()
                    pre_sub_noise = target[:, :, 1:].float() - target[:, :, :-1].float()
                    sub_loss = F.mse_loss(gt_sub_noise, pre_sub_noise, reduction="mean")
                    loss = loss * (1 - args.motion_sub_loss_ratio) + sub_loss * args.motion_sub_loss_ratio

                loss = (
                    loss
                    + args.detail_gradient_loss_weight
                    * detail_lora_scale
                    * detail_gradient_loss
                    + args.detail_laplacian_loss_weight
                    * detail_lora_scale
                    * detail_laplacian_loss
                )
                if args.debug_nonfinite:
                    bad_combined_loss = debug_tensor_stats("combined_detail_loss", loss)
                    if bad_combined_loss:
                        debug_tensor_stats("detail_gradient_loss", detail_gradient_loss)
                        debug_tensor_stats("detail_laplacian_loss", detail_laplacian_loss)
                    raise_if_any_rank_nonfinite(
                        bad_combined_loss,
                        "Non-finite combined detail loss detected.",
                    )

                # Gather the losses across all processes for logging (if we use distributed training).
                avg_loss = accelerator.gather(loss.repeat(args.train_batch_size)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps
                last_local_step_loss = float(loss.detach().item())
                last_global_micro_loss = float(avg_loss.detach().item())
                gathered_timesteps = accelerator.gather(timesteps.detach().float().reshape(-1))
                gathered_sigmas = accelerator.gather(sigmas.detach().float().reshape(-1))
                gathered_sample_losses = accelerator.gather(sample_loss_for_logging.detach().float().reshape(-1))
                timestep_stats = summarize_tensor_stats(gathered_timesteps)
                sigma_stats = summarize_tensor_stats(gathered_sigmas)
                sigma_bin_stats = summarize_sigma_loss_bins(gathered_sigmas, gathered_sample_losses)
                accum_sample_ids.append(summarize_batch_value(batch.get("idx")))
                accum_timestep_means.append(timestep_stats["mean"])
                accum_sigma_means.append(sigma_stats["mean"])
                for bin_name, bin_stat in sigma_bin_stats.items():
                    accum_sigma_bin_loss_sums[bin_name] = (
                        accum_sigma_bin_loss_sums.get(bin_name, 0.0) + bin_stat["loss_sum"]
                    )
                    accum_sigma_bin_counts[bin_name] = (
                        accum_sigma_bin_counts.get(bin_name, 0) + bin_stat["count"]
                    )
                prompt_stats = summarize_prompt_batch(
                    batch.get("text"),
                    max_chars=args.log_prompt_max_chars,
                )
                accum_prompt_empty_ratios.append(prompt_stats["empty_ratio"])
                accum_prompt_previews.append(prompt_stats["values"])
                ref_keep_ratio = gather_optional_scalar(ref_keep_ratio_for_logging)
                ref_latent_keep_ratio = gather_optional_scalar(ref_latent_keep_ratio_for_logging)
                ref_full_keep_ratio = gather_optional_scalar(ref_full_keep_ratio_for_logging)
                ref_clip_keep_ratio = gather_optional_scalar(ref_clip_keep_ratio_for_logging)
                gathered_detail_lora_scale = gather_optional_scalar(detail_lora_scale)
                gathered_detail_gradient_loss = gather_optional_scalar(
                    float(detail_gradient_loss.detach().item())
                )
                gathered_detail_laplacian_loss = gather_optional_scalar(
                    float(detail_laplacian_loss.detach().item())
                )
                gathered_raw_flow_loss = gather_optional_scalar(
                    float(raw_flow_loss.detach().item())
                )
                gathered_weighted_flow_loss = gather_optional_scalar(
                    float(weighted_flow_loss.detach().item())
                )
                gathered_flow_loss_weight = gather_optional_scalar(
                    float(flow_sample_weights.detach().float().mean().item())
                )
                low_sigma_fraction = float(
                    (gathered_sigmas <= args.low_sigma_mixture_max)
                    .float()
                    .mean()
                    .item()
                )
                low_sigma_component_fraction = gather_optional_scalar(
                    sampling_component_value
                )
                if math.isfinite(ref_keep_ratio):
                    accum_ref_keep_ratios.append(ref_keep_ratio)
                if math.isfinite(ref_latent_keep_ratio):
                    accum_ref_latent_keep_ratios.append(ref_latent_keep_ratio)
                if math.isfinite(ref_full_keep_ratio):
                    accum_ref_full_keep_ratios.append(ref_full_keep_ratio)
                if math.isfinite(ref_clip_keep_ratio):
                    accum_ref_clip_keep_ratios.append(ref_clip_keep_ratio)
                if math.isfinite(gathered_detail_lora_scale):
                    accum_detail_lora_scales.append(gathered_detail_lora_scale)
                if math.isfinite(gathered_detail_gradient_loss):
                    accum_detail_gradient_losses.append(gathered_detail_gradient_loss)
                if math.isfinite(gathered_detail_laplacian_loss):
                    accum_detail_laplacian_losses.append(gathered_detail_laplacian_loss)
                if math.isfinite(gathered_raw_flow_loss):
                    accum_raw_flow_losses.append(gathered_raw_flow_loss)
                if math.isfinite(gathered_weighted_flow_loss):
                    accum_weighted_flow_losses.append(gathered_weighted_flow_loss)
                if math.isfinite(gathered_flow_loss_weight):
                    accum_flow_loss_weights.append(gathered_flow_loss_weight)
                if math.isfinite(low_sigma_fraction):
                    accum_low_sigma_fractions.append(low_sigma_fraction)
                if math.isfinite(low_sigma_component_fraction):
                    accum_low_sigma_component_fractions.append(
                        low_sigma_component_fraction
                    )

                # Backpropagate
                accelerator.backward(loss)
                if args.control_occ_side_adapter and args.occ_side_sanitize_grad:
                    sanitize_trainable_gradients()
                if args.debug_nonfinite:
                    bad_backward_grad = debug_trainable_grad_stats("after_backward")
                    if bad_backward_grad:
                        print(
                            f"[NONFINITE_DEBUG][rank={accelerator.process_index}][step={global_step}] "
                            f"batch_idx={batch.get('idx', 'unknown')}",
                            flush=True,
                        )
                    raise_if_any_rank_nonfinite(
                        bad_backward_grad,
                        "Non-finite trainable gradient detected after backward.",
                    )
                lora_update_snapshot = {}
                if accelerator.sync_gradients:
                    if args.detail_observability:
                        local_grad_norms = compute_lora_group_gradient_norms(lora_network)
                        last_lora_group_grad_norms = {
                            group_name: gather_optional_scalar(local_grad_norms[group_name])
                            for group_name in LORA_PARAMETER_GROUPS
                        }
                    if not args.use_deepspeed and not args.use_fsdp:
                        trainable_params_grads = [p.grad for p in trainable_params if p.grad is not None]
                        trainable_params_total_norm = torch.norm(torch.stack([torch.norm(g.detach(), 2) for g in trainable_params_grads]), 2)
                        max_grad_norm = linear_decay(args.max_grad_norm * args.initial_grad_norm_ratio, args.max_grad_norm, args.abnormal_norm_clip_start, global_step)
                        if trainable_params_total_norm / max_grad_norm > 5 and global_step > args.abnormal_norm_clip_start:
                            actual_max_grad_norm = max_grad_norm / min((trainable_params_total_norm / max_grad_norm), 10)
                        else:
                            actual_max_grad_norm = max_grad_norm
                    else:
                        actual_max_grad_norm = args.max_grad_norm

                    if not args.use_deepspeed and not args.use_fsdp and args.report_model_info and accelerator.is_main_process:
                        if trainable_params_total_norm > 1 and global_step > args.abnormal_norm_clip_start:
                            for name, param in transformer3d.named_parameters():
                                if param.requires_grad:
                                    writer.add_scalar(f'gradients/before_clip_norm/{name}', param.grad.norm(), global_step=global_step)

                    norm_sum = accelerator.clip_grad_norm_(trainable_params, actual_max_grad_norm)
                    last_total_grad_norm = gather_optional_scalar(norm_sum)
                    last_clip_max_grad_norm = gather_optional_scalar(
                        float(actual_max_grad_norm)
                    )
                    if args.debug_nonfinite:
                        bad_clipped_grad = debug_trainable_grad_stats("after_clip")
                        if bad_clipped_grad:
                            print(
                                f"[NONFINITE_DEBUG][rank={accelerator.process_index}][step={global_step}] "
                                f"batch_idx={batch.get('idx', 'unknown')}",
                                flush=True,
                            )
                        raise_if_any_rank_nonfinite(
                            bad_clipped_grad,
                            "Non-finite trainable gradient detected after clipping.",
                        )
                    if not args.use_deepspeed and not args.use_fsdp and args.report_model_info and accelerator.is_main_process:
                        writer.add_scalar(f'gradients/norm_sum', norm_sum, global_step=global_step)
                        writer.add_scalar(f'gradients/actual_max_grad_norm', actual_max_grad_norm, global_step=global_step)
                    if args.enable_cross_view_attn and args.cross_view_attn_mode == "register":
                        (
                            last_register_cross_view_gate,
                            last_register_cross_view_gate_grad,
                        ) = collect_register_cross_view_gate_stats(include_grad=True)
                    if args.detail_observability:
                        lora_update_snapshot = snapshot_lora_group_parameters(
                            lora_network,
                            max_elements_per_group=args.detail_update_sample_elements,
                        )
                optimizer.step()
                lr_scheduler.step()
                if accelerator.sync_gradients and args.detail_observability:
                    local_update_norms = compute_lora_group_sampled_update_norms(
                        lora_network,
                        lora_update_snapshot,
                    )
                    last_lora_group_update_norms = {
                        group_name: gather_optional_scalar(local_update_norms[group_name])
                        for group_name in LORA_PARAMETER_GROUPS
                    }
                if accelerator.sync_gradients and args.enable_cross_view_attn and args.cross_view_attn_mode == "register":
                    last_register_cross_view_gate, _ = collect_register_cross_view_gate_stats(include_grad=False)
                optimizer.zero_grad()

                if args.debug_nonfinite:
                    bad_optimizer_param = debug_trainable_param_stats("after_optimizer")
                    if bad_optimizer_param:
                        print(
                            f"[NONFINITE_DEBUG][rank={accelerator.process_index}][step={global_step}] "
                            f"batch_idx={batch.get('idx', 'unknown')}",
                            flush=True,
                        )
                    raise_if_any_rank_nonfinite(
                        bad_optimizer_param,
                        "Non-finite trainable parameter detected after optimizer step.",
                    )

            # Checks if the accelerator has performed an optimization step behind the scenes
            logs = {
                "local_step_loss": last_local_step_loss,
                "global_micro_loss": last_global_micro_loss,
                "lr": lr_scheduler.get_last_lr()[0],
            }
            if accelerator.sync_gradients:

                if args.use_ema:
                    ema_transformer3d.step(transformer3d.parameters())
                progress_bar.update(1)
                global_step += 1
                step_global_loss = float(train_loss)
                rolling_global_losses.append(step_global_loss)
                rolling_global_loss = float(sum(rolling_global_losses) / len(rolling_global_losses))
                timestep_mean = float(sum(accum_timestep_means) / len(accum_timestep_means)) if accum_timestep_means else float("nan")
                sigma_mean = float(sum(accum_sigma_means) / len(accum_sigma_means)) if accum_sigma_means else float("nan")
                prompt_empty_ratio = (
                    float(sum(accum_prompt_empty_ratios) / len(accum_prompt_empty_ratios))
                    if accum_prompt_empty_ratios else float("nan")
                )
                sample_idx_text = ";".join(accum_sample_ids[-args.gradient_accumulation_steps:]) if accum_sample_ids else "NA"
                prompt_preview_text = ";".join(accum_prompt_previews[-args.gradient_accumulation_steps:]) if accum_prompt_previews else "NA"
                sigma_bin_loss_text = format_sigma_bin_losses(accum_sigma_bin_loss_sums, accum_sigma_bin_counts)
                ref_keep_ratio = mean_or_nan(accum_ref_keep_ratios)
                ref_latent_keep_ratio = mean_or_nan(accum_ref_latent_keep_ratios)
                ref_full_keep_ratio = mean_or_nan(accum_ref_full_keep_ratios)
                ref_clip_keep_ratio = mean_or_nan(accum_ref_clip_keep_ratios)
                detail_lora_scale = mean_or_nan(accum_detail_lora_scales)
                detail_gradient_loss = mean_or_nan(accum_detail_gradient_losses)
                detail_laplacian_loss = mean_or_nan(accum_detail_laplacian_losses)
                raw_flow_loss = mean_or_nan(accum_raw_flow_losses)
                weighted_flow_loss = mean_or_nan(accum_weighted_flow_losses)
                flow_loss_weight = mean_or_nan(accum_flow_loss_weights)
                low_sigma_fraction = mean_or_nan(accum_low_sigma_fractions)
                low_sigma_component_fraction = mean_or_nan(
                    accum_low_sigma_component_fractions
                )
                lora_observability_scalars = {
                    **{
                        f"lora_grad_norm_{group_name}": last_lora_group_grad_norms[
                            group_name
                        ]
                        for group_name in LORA_PARAMETER_GROUPS
                    },
                    **{
                        f"lora_update_norm_{group_name}": last_lora_group_update_norms[
                            group_name
                        ]
                        for group_name in LORA_PARAMETER_GROUPS
                    },
                }
                sigma_bin_loss_scalars = {}
                for bin_name, bin_count in accum_sigma_bin_counts.items():
                    if bin_count > 0:
                        sigma_bin_loss_scalars[f"sigma_bin_loss/{bin_name}"] = (
                            accum_sigma_bin_loss_sums[bin_name] / bin_count
                        )
                        sigma_bin_loss_scalars[f"sigma_bin_count/{bin_name}"] = bin_count
                logs = {
                    "local_step_loss": last_local_step_loss,
                    "global_avg_loss": step_global_loss,
                    "rolling_global_loss": rolling_global_loss,
                    "timestep": timestep_mean,
                    "sigma": sigma_mean,
                    "sample_idx": sample_idx_text,
                    "empty_prompt": prompt_empty_ratio,
                    "ref_keep": ref_keep_ratio,
                    "ref_latent_keep": ref_latent_keep_ratio,
                    "ref_full_keep": ref_full_keep_ratio,
                    "ref_clip_keep": ref_clip_keep_ratio,
                    "register_cross_view_gate": last_register_cross_view_gate,
                    "register_cross_view_gate_grad": last_register_cross_view_gate_grad,
                    "detail_lora_scale": detail_lora_scale,
                    "detail_gradient_loss": detail_gradient_loss,
                    "detail_laplacian_loss": detail_laplacian_loss,
                    "raw_flow_loss": raw_flow_loss,
                    "weighted_flow_loss": weighted_flow_loss,
                    "flow_loss_weight": flow_loss_weight,
                    "low_sigma_fraction": low_sigma_fraction,
                    "low_sigma_component_fraction": low_sigma_component_fraction,
                    "total_grad_norm": last_total_grad_norm,
                    "clip_max_grad_norm": last_clip_max_grad_norm,
                    "lr": lr_scheduler.get_last_lr()[0],
                    **lora_observability_scalars,
                }
                accelerator.log(
                    {
                        "train_loss": step_global_loss,
                        "local_step_loss": last_local_step_loss,
                        "global_avg_loss": step_global_loss,
                        "rolling_global_loss": rolling_global_loss,
                        "global_micro_loss": last_global_micro_loss,
                        "timestep_mean": timestep_mean,
                        "sigma_mean": sigma_mean,
                        "prompt_empty_ratio": prompt_empty_ratio,
                        "ref_keep_ratio": ref_keep_ratio,
                        "ref_latent_keep_ratio": ref_latent_keep_ratio,
                        "ref_full_keep_ratio": ref_full_keep_ratio,
                        "ref_clip_keep_ratio": ref_clip_keep_ratio,
                        "register_cross_view_gate": last_register_cross_view_gate,
                        "register_cross_view_gate_grad": last_register_cross_view_gate_grad,
                        "detail_lora_scale": detail_lora_scale,
                        "detail_gradient_loss": detail_gradient_loss,
                        "detail_laplacian_loss": detail_laplacian_loss,
                        "raw_flow_loss": raw_flow_loss,
                        "weighted_flow_loss": weighted_flow_loss,
                        "flow_loss_weight": flow_loss_weight,
                        "low_sigma_fraction": low_sigma_fraction,
                        "low_sigma_component_fraction": low_sigma_component_fraction,
                        "total_grad_norm": last_total_grad_norm,
                        "clip_max_grad_norm": last_clip_max_grad_norm,
                        "lr": lr_scheduler.get_last_lr()[0],
                        **sigma_bin_loss_scalars,
                        **lora_observability_scalars,
                    },
                    step=global_step,
                )
                if accelerator.is_main_process:
                    logger.info(
                        "[TRAIN_STEP] "
                        f"step={global_step} "
                        f"local_step_loss={last_local_step_loss:.6g} "
                        f"global_avg_loss={step_global_loss:.6g} "
                        f"rolling_global_loss={rolling_global_loss:.6g} "
                        f"global_micro_loss={last_global_micro_loss:.6g} "
                        f"timestep_mean={timestep_mean:.6g} "
                        f"timestep_values={timestep_stats['values']} "
                        f"sigma_mean={sigma_mean:.6g} "
                        f"sigma_values={sigma_stats['values']} "
                        f"sigma_bin_loss={sigma_bin_loss_text} "
                        f"sample_idx={sample_idx_text} "
                        f"prompt_empty_ratio={prompt_empty_ratio:.6g} "
                        f"prompt_preview={prompt_preview_text} "
                        f"ref_keep_ratio={ref_keep_ratio:.6g} "
                        f"ref_latent_keep_ratio={ref_latent_keep_ratio:.6g} "
                        f"ref_full_keep_ratio={ref_full_keep_ratio:.6g} "
                        f"ref_clip_keep_ratio={ref_clip_keep_ratio:.6g} "
                        f"register_cross_view_gate={last_register_cross_view_gate:.6g} "
                        f"register_cross_view_gate_grad={last_register_cross_view_gate_grad:.6g} "
                        f"detail_lora_scale={detail_lora_scale:.6g} "
                        f"detail_gradient_loss={detail_gradient_loss:.6g} "
                        f"detail_laplacian_loss={detail_laplacian_loss:.6g} "
                        f"raw_flow_loss={raw_flow_loss:.6g} "
                        f"weighted_flow_loss={weighted_flow_loss:.6g} "
                        f"flow_loss_weight={flow_loss_weight:.6g} "
                        f"low_sigma_fraction={low_sigma_fraction:.6g} "
                        f"low_sigma_component_fraction={low_sigma_component_fraction:.6g} "
                        f"total_grad_norm={last_total_grad_norm:.6g} "
                        f"clip_max_grad_norm={last_clip_max_grad_norm:.6g} "
                        f"lora_grad_norm_self_attn={last_lora_group_grad_norms['self_attn']:.6g} "
                        f"lora_grad_norm_cross_attn={last_lora_group_grad_norms['cross_attn']:.6g} "
                        f"lora_grad_norm_ffn={last_lora_group_grad_norms['ffn']:.6g} "
                        f"lora_grad_norm_register_cross_view={last_lora_group_grad_norms['register_cross_view']:.6g} "
                        f"lora_update_norm_self_attn={last_lora_group_update_norms['self_attn']:.6g} "
                        f"lora_update_norm_cross_attn={last_lora_group_update_norms['cross_attn']:.6g} "
                        f"lora_update_norm_ffn={last_lora_group_update_norms['ffn']:.6g} "
                        f"lora_update_norm_register_cross_view={last_lora_group_update_norms['register_cross_view']:.6g} "
                        f"lr={lr_scheduler.get_last_lr()[0]:.6g}"
                    )
                train_loss = 0.0
                accum_sample_ids = []
                accum_timestep_means = []
                accum_sigma_means = []
                accum_sigma_bin_loss_sums = {}
                accum_sigma_bin_counts = {}
                accum_prompt_empty_ratios = []
                accum_prompt_previews = []
                accum_ref_keep_ratios = []
                accum_ref_latent_keep_ratios = []
                accum_ref_full_keep_ratios = []
                accum_ref_clip_keep_ratios = []
                accum_detail_lora_scales = []
                accum_detail_gradient_losses = []
                accum_detail_laplacian_losses = []
                accum_raw_flow_losses = []
                accum_weighted_flow_losses = []
                accum_flow_loss_weights = []
                accum_low_sigma_fractions = []
                accum_low_sigma_component_fractions = []

                if global_step % args.checkpointing_steps == 0:
                    if accelerator.is_main_process:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(args.output_dir)
                            checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                            # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                removing_checkpoints = checkpoints[0:num_to_remove]

                                logger.info(
                                    f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                )
                                logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

                                for removing_checkpoint in removing_checkpoints:
                                    removing_checkpoint = os.path.join(args.output_dir, removing_checkpoint)
                                    shutil.rmtree(removing_checkpoint)

                    accelerator.wait_for_everyone()
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path)
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        logger.info(f"Saved state to {save_path}")
                        compacted_paths = compact_old_resume_checkpoints(
                            args.output_dir,
                            args.resume_checkpoints_total_limit,
                        )
                        if compacted_paths:
                            logger.info(
                                "Compacted old DeepSpeed resume states while preserving "
                                f"inference weights: {', '.join(compacted_paths)}"
                            )
                    accelerator.wait_for_everyone()

                if accelerator.is_main_process:
                    if args.validation_prompts is not None and global_step % args.validation_steps == 0:
                        if args.use_ema:
                            # Store the UNet parameters temporarily and load the EMA parameters to perform inference.
                            ema_transformer3d.store(transformer3d.parameters())
                            ema_transformer3d.copy_to(transformer3d.parameters())
                        log_validation(
                            vae,
                            text_encoder,
                            tokenizer,
                            clip_image_encoder,
                            transformer3d,
                            args,
                            config,
                            accelerator,
                            weight_dtype,
                            global_step,
                        )
                        if args.use_ema:
                            # Switch back to the original transformer3d parameters.
                            ema_transformer3d.restore(transformer3d.parameters())

            progress_bar.set_postfix(**logs)

            if global_step >= args.max_train_steps:
                break

        if global_step >= args.max_train_steps:
            break

        if accelerator.is_main_process:
            if args.validation_prompts is not None and epoch % args.validation_epochs == 0:
                if args.use_ema:
                    # Store the UNet parameters temporarily and load the EMA parameters to perform inference.
                    ema_transformer3d.store(transformer3d.parameters())
                    ema_transformer3d.copy_to(transformer3d.parameters())
                log_validation(
                    vae,
                    text_encoder,
                    tokenizer,
                    clip_image_encoder,
                    transformer3d,
                    args,
                    config,
                    accelerator,
                    weight_dtype,
                    global_step,
                )
                if args.use_ema:
                    # Switch back to the original transformer3d parameters.
                    ema_transformer3d.restore(transformer3d.parameters())

    # Create the pipeline using the trained modules and save it.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        transformer3d = unwrap_model(transformer3d)
        if args.use_ema:
            ema_transformer3d.copy_to(transformer3d.parameters())

    if not args.skip_final_checkpoint:
        accelerator.wait_for_everyone()
        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
        accelerator.save_state(save_path)
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            logger.info(f"Saved state to {save_path}")
            compacted_paths = compact_old_resume_checkpoints(
                args.output_dir,
                args.resume_checkpoints_total_limit,
            )
            if compacted_paths:
                logger.info(
                    "Compacted old DeepSpeed resume states while preserving "
                    f"inference weights: {', '.join(compacted_paths)}"
                )
        accelerator.wait_for_everyone()

    accelerator.end_training()


if __name__ == "__main__":
    main()
