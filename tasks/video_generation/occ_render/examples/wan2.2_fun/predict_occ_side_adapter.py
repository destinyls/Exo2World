import argparse
import json
import os
import re
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_file, safe_open
from torchvision.utils import make_grid, save_image
from transformers import AutoTokenizer

current_file_path = os.path.abspath(__file__)
project_roots = [
    os.path.dirname(current_file_path),
    os.path.dirname(os.path.dirname(current_file_path)),
    os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))),
]
for project_root in project_roots:
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from data_processing.inference_quality import (
    CandidateConfig,
    QualityConfig,
    evaluate_candidates,
    load_candidate_plan,
    postprocess_selected_videos,
    promote_selected_videos,
    write_candidate_config,
    write_quality_report,
    write_surround_video,
)
from data_processing.nuscenes_api_index import resolve_camera_names
from videox_fun.models import AutoencoderKLWan3_8, Wan2_2Transformer3DModel, WanT5EncoderModel
from videox_fun.pipeline import WanFunControlPipeline
from videox_fun.utils.detail_refinement import SigmaGateConfig
from videox_fun.utils.fp8_optimization import replace_parameters_by_name
from videox_fun.utils.lora_utils import create_network
from videox_fun.utils.utils import filter_kwargs, get_video_to_video_latent, save_videos_grid

NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value!r}")


TRANSFORMER_CLASSES = {"Wan2_2Transformer3DModel": Wan2_2Transformer3DModel}
VAE_CLASSES = {"AutoencoderKLWan3_8": AutoencoderKLWan3_8}


def get_transformer_class(name: str):
    if name not in TRANSFORMER_CLASSES:
        raise ValueError(f"Unsupported transformer_class={name}. Choices: {sorted(TRANSFORMER_CLASSES)}")
    return TRANSFORMER_CLASSES[name]


def get_vae_class(name: str):
    if name not in VAE_CLASSES:
        raise ValueError(f"Unsupported vae_class={name}. Choices: {sorted(VAE_CLASSES)}")
    return VAE_CLASSES[name]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wan2.2-Fun OCC/Box side-adapter inference.")
    parser.add_argument("--transformer_path", type=str, required=True)
    parser.add_argument("--base_model_path", type=str, default="models/Diffusion_Transformer/Wan2.2-Fun-5B-Control")
    parser.add_argument("--config_path", type=str, default="config/wan2.2/wan_civitai_5b.yaml")
    parser.add_argument("--transformer_class", type=str, default="Wan2_2Transformer3DModel", choices=sorted(TRANSFORMER_CLASSES))
    parser.add_argument("--vae_class", type=str, default="AutoencoderKLWan3_8", choices=sorted(VAE_CLASSES))
    parser.add_argument("--condition_dir", type=str, required=True)
    parser.add_argument("--condition_prefix", type=str, default="SEMANTIC")
    parser.add_argument("--box_condition_dir", type=str, default=None)
    parser.add_argument("--box_condition_prefix", type=str, default="BOX_GAUSSIAN_NUSC_FRONTNESS")
    parser.add_argument("--disable_box_condition", action="store_true")
    parser.add_argument("--meta_path", type=str, required=True)
    parser.add_argument("--sample_idx", type=int, default=0)
    parser.add_argument("--condition_sample_idx", type=int, default=None)
    parser.add_argument("--box_condition_sample_idx", type=int, default=None)
    parser.add_argument("--save_path", type=str, default="samples/occ_side_adapter")
    parser.add_argument("--video_length", type=int, default=37)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument(
        "--allow_non_native_condition_input",
        action="store_true",
        help="Diagnostic-only override for legacy condition videos that are not 1920x1080.",
    )
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--gpu_memory_mode", choices=("full", "model_cpu_offload", "sequential_cpu_offload"), default="sequential_cpu_offload")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--negative_prompt", type=str, default=NEGATIVE_PROMPT)
    parser.add_argument("--require_non_empty_prompt", action="store_true")
    parser.add_argument("--lora_path", type=str, default="auto")
    parser.add_argument("--lora_rank", type=int, default=None)
    parser.add_argument("--lora_alpha", type=float, default=None)
    parser.add_argument("--lora_dropout", type=float, default=None)
    parser.add_argument("--lora_target_name", type=str, default="auto")
    parser.add_argument("--lora_skip_name", type=str, default="auto")
    detail_gate_group = parser.add_mutually_exclusive_group()
    detail_gate_group.add_argument(
        "--detail_lora_sigma_gate",
        dest="detail_lora_sigma_gate",
        action="store_true",
    )
    detail_gate_group.add_argument(
        "--disable_detail_lora_sigma_gate",
        dest="detail_lora_sigma_gate",
        action="store_false",
    )
    parser.add_argument("--detail_lora_full_max_sigma", type=float, default=None)
    parser.add_argument("--detail_lora_zero_min_sigma", type=float, default=None)
    parser.add_argument(
        "--detail_lora_gate_type",
        choices=("cosine", "linear"),
        default=None,
    )
    cross_view_group = parser.add_mutually_exclusive_group()
    cross_view_group.add_argument("--enable_cross_view_attn", dest="enable_cross_view_attn", action="store_true")
    cross_view_group.add_argument("--disable_cross_view_attn", dest="enable_cross_view_attn", action="store_false")
    parser.add_argument("--cross_view_attn_mode", choices=("none", "row", "register"), default=None)
    register_gate_group = parser.add_mutually_exclusive_group()
    register_gate_group.add_argument("--register_cross_view_use_gate", dest="register_cross_view_use_gate", action="store_true")
    register_gate_group.add_argument("--register_cross_view_no_gate", dest="register_cross_view_use_gate", action="store_false")
    parser.add_argument("--register_cross_view_gate_init", type=float, default=None)
    parser.add_argument("--register_cross_view_with_ffn", type=str_to_bool, default=None)
    view_embedding_group = parser.add_mutually_exclusive_group()
    view_embedding_group.add_argument("--enable_view_embedding", dest="enable_view_embedding", action="store_true")
    view_embedding_group.add_argument("--disable_view_embedding", dest="enable_view_embedding", action="store_false")
    parser.set_defaults(
        enable_cross_view_attn=None,
        enable_view_embedding=None,
        register_cross_view_use_gate=None,
        detail_lora_sigma_gate=None,
    )
    parser.add_argument("--view_embedding_scale", type=float, default=None)
    parser.add_argument("--num_camera_views", type=int, default=None)
    parser.add_argument(
        "--camera_names",
        type=str,
        default=None,
        help=(
            "Comma-separated camera order. By default the order is read from "
            "the selected metadata row, with the public four-camera order as fallback."
        ),
    )
    parser.add_argument("--add_learnable_full_ref_in_self_attention", action="store_true")
    parser.add_argument("--learnable_full_ref_base_height", type=int, default=22)
    parser.add_argument("--learnable_full_ref_base_width", type=int, default=40)
    parser.add_argument("--learnable_full_ref_init_std", type=float, default=1e-3)
    parser.add_argument("--learnable_full_ref_scale", type=float, default=1.0)
    parser.add_argument(
        "--occ_condition_scale",
        type=float,
        default=None,
        help="Optional inference-time override for semantic OCC side residual scale.",
    )
    parser.add_argument(
        "--box_condition_scale",
        type=float,
        default=None,
        help="Optional inference-time override for box Gaussian side residual scale.",
    )
    parser.add_argument("--zero_occ_condition", action="store_true")
    parser.add_argument("--zero_box_condition", action="store_true")
    parser.add_argument("--skip_gt_compare", action="store_true")
    parser.add_argument(
        "--quality_search_plan",
        type=Path,
        default=None,
        help="Optional JSON plan for training-free multi-candidate inference and automatic selection.",
    )
    parser.add_argument("--quality_analysis_width", type=int, default=320)
    parser.add_argument("--quality_temporal_stride", type=int, default=1)
    parser.add_argument(
        "--quality_use_gt_reference",
        action="store_true",
        help="Use synchronized source RGB only to rank candidates. The quality report records this oracle mode.",
    )
    parser.add_argument(
        "--quality_postprocess_selected",
        action="store_true",
        help="Create a conservative deflickered variant and promote it only if rescoring prefers it.",
    )
    return parser.parse_args()


def get_weight_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return torch.float32


def metadata_bool(metadata: dict[str, str], key: str) -> bool | None:
    value = metadata.get(key)
    if _is_auto(value):
        return None
    return str_to_bool(str(value))


def metadata_float(metadata: dict[str, str], key: str) -> float | None:
    value = metadata.get(key)
    if _is_auto(value):
        return None
    return float(value)


def resolve_detail_lora_gate(
    args: argparse.Namespace,
    metadata: dict[str, str],
) -> tuple[bool, SigmaGateConfig]:
    metadata_enabled = metadata_bool(metadata, "detail_lora_sigma_gate")
    enabled = (
        bool(args.detail_lora_sigma_gate)
        if args.detail_lora_sigma_gate is not None
        else bool(metadata_enabled)
    )
    metadata_full_max = metadata_float(metadata, "detail_lora_full_max_sigma")
    metadata_zero_min = metadata_float(metadata, "detail_lora_zero_min_sigma")
    metadata_gate_type = metadata.get("detail_lora_gate_type")
    full_max_sigma = (
        args.detail_lora_full_max_sigma
        if args.detail_lora_full_max_sigma is not None
        else metadata_full_max if metadata_full_max is not None else 0.3
    )
    zero_min_sigma = (
        args.detail_lora_zero_min_sigma
        if args.detail_lora_zero_min_sigma is not None
        else metadata_zero_min if metadata_zero_min is not None else 0.6
    )
    gate_type = (
        args.detail_lora_gate_type
        if args.detail_lora_gate_type is not None
        else metadata_gate_type if metadata_gate_type in {"cosine", "linear"} else "cosine"
    )
    return enabled, SigmaGateConfig(
        full_max_sigma=float(full_max_sigma),
        zero_min_sigma=float(zero_min_sigma),
        gate_type=str(gate_type),
    )


def metadata_full_ref_base(metadata: dict[str, str]) -> tuple[int, int] | None:
    value = metadata.get("learnable_full_ref_base")
    if _is_auto(value) or "x" not in str(value):
        return None
    height, width = str(value).lower().split("x", 1)
    return int(height), int(width)


def build_transformer_kwargs(config: dict, args: argparse.Namespace, lora_metadata: dict[str, str] | None = None) -> dict:
    lora_metadata = lora_metadata or {}
    transformer_kwargs = OmegaConf.to_container(config["transformer_additional_kwargs"])
    if args.enable_cross_view_attn is not None:
        transformer_kwargs["enable_cross_view_attn"] = bool(args.enable_cross_view_attn)
    metadata_cross_view_mode = lora_metadata.get("cross_view_attn_mode")
    if args.cross_view_attn_mode is not None:
        transformer_kwargs["cross_view_attn_mode"] = str(args.cross_view_attn_mode)
    elif metadata_cross_view_mode in {"none", "row", "register"}:
        transformer_kwargs["cross_view_attn_mode"] = str(metadata_cross_view_mode)
        if metadata_cross_view_mode == "register" and args.enable_cross_view_attn is None:
            transformer_kwargs["enable_cross_view_attn"] = True
    metadata_use_gate = metadata_bool(lora_metadata, "register_cross_view_use_gate")
    if args.register_cross_view_use_gate is not None:
        transformer_kwargs["register_cross_view_use_gate"] = bool(args.register_cross_view_use_gate)
    elif metadata_use_gate is not None:
        transformer_kwargs["register_cross_view_use_gate"] = metadata_use_gate
    metadata_gate_init = metadata_float(lora_metadata, "register_cross_view_gate_init")
    if args.register_cross_view_gate_init is not None:
        transformer_kwargs["register_cross_view_gate_init"] = float(args.register_cross_view_gate_init)
    elif metadata_gate_init is not None:
        transformer_kwargs["register_cross_view_gate_init"] = metadata_gate_init
    metadata_with_ffn = metadata_bool(lora_metadata, "register_cross_view_with_ffn")
    if args.register_cross_view_with_ffn is not None:
        transformer_kwargs["register_cross_view_with_ffn"] = bool(args.register_cross_view_with_ffn)
    elif metadata_with_ffn is not None:
        transformer_kwargs["register_cross_view_with_ffn"] = metadata_with_ffn
    metadata_enable_view_embedding = metadata_bool(lora_metadata, "enable_view_embedding")
    if args.enable_view_embedding is not None:
        transformer_kwargs["enable_view_embedding"] = bool(args.enable_view_embedding)
    elif metadata_enable_view_embedding is not None:
        transformer_kwargs["enable_view_embedding"] = metadata_enable_view_embedding
    elif transformer_kwargs.get("cross_view_attn_mode") == "register":
        transformer_kwargs["enable_view_embedding"] = False
    if args.view_embedding_scale is not None:
        transformer_kwargs["view_embedding_scale"] = float(args.view_embedding_scale)
    if args.num_camera_views is not None:
        transformer_kwargs["num_camera_views"] = int(args.num_camera_views)
    metadata_add_learnable_full_ref = metadata_bool(lora_metadata, "add_learnable_full_ref")
    if args.add_learnable_full_ref_in_self_attention or metadata_add_learnable_full_ref:
        base_from_metadata = metadata_full_ref_base(lora_metadata)
        base_height, base_width = base_from_metadata or (
            args.learnable_full_ref_base_height,
            args.learnable_full_ref_base_width,
        )
        transformer_kwargs["add_learnable_full_ref"] = True
        transformer_kwargs["learnable_full_ref_base_height"] = int(base_height)
        transformer_kwargs["learnable_full_ref_base_width"] = int(base_width)
        transformer_kwargs["learnable_full_ref_init_std"] = float(args.learnable_full_ref_init_std)
        transformer_kwargs["learnable_full_ref_scale"] = float(args.learnable_full_ref_scale)
    if transformer_kwargs.get("enable_view_embedding", False) and not transformer_kwargs.get("enable_cross_view_attn", False):
        raise ValueError("View embedding requires cross-view attention; pass --enable_cross_view_attn or update the config.")
    if transformer_kwargs.get("cross_view_attn_mode") == "register" and not (
        transformer_kwargs.get("add_learnable_full_ref", False) or transformer_kwargs.get("add_ref_conv", False)
    ):
        raise ValueError("Register cross-view inference requires learnable full_ref tokens or real ref full_ref tokens.")
    return transformer_kwargs


def _normalize_debug_images(images: torch.Tensor) -> torch.Tensor:
    images = images.detach().float().cpu()
    if images.numel() == 0:
        return images
    if float(images.min().item()) < 0.0:
        images = (images + 1.0) / 2.0
    return images.clamp(0.0, 1.0)


def _surround_grid_nrow(num_views: int) -> int:
    if num_views <= 4:
        return num_views
    return 3


def _first_frame_surround_grid(video: torch.Tensor | None) -> torch.Tensor | None:
    if video is None:
        return None
    if video.dim() != 5:
        raise ValueError(f"Expected [V,C,F,H,W] debug video, got shape={tuple(video.shape)}")
    return make_grid(_normalize_debug_images(video[:, :, 0]), nrow=_surround_grid_nrow(video.shape[0]), padding=2)


def save_debug_inputs_png(sample_dir: str, rgb_video: torch.Tensor | None, occ_video: torch.Tensor, box_video: torch.Tensor | None) -> str | None:
    rows = []
    for video in (rgb_video, occ_video, box_video):
        grid = _first_frame_surround_grid(video)
        if grid is not None:
            rows.append(grid)
    if not rows:
        return None
    debug_path = os.path.join(sample_dir, "debug_inputs.png")
    save_image(torch.cat(rows, dim=1), debug_path)
    return debug_path


def load_metadata(meta_path: str) -> list[dict]:
    if not meta_path or not os.path.exists(meta_path):
        return []
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    if not isinstance(metadata, list):
        raise ValueError(f"Expected list metadata: {meta_path}")
    return metadata


def load_prompt(metadata: list[dict], sample_idx: int, override_prompt: str | None) -> str:
    if override_prompt is not None:
        return override_prompt
    if sample_idx < len(metadata):
        return metadata[sample_idx].get("text", "")
    return ""


def _resolve_meta_path(value: str | None, data_root: str) -> str | None:
    if not value:
        return None
    if os.path.isabs(value):
        return value
    return os.path.join(data_root, value)


def _existing_meta_path(data_info: dict, data_root: str, keys: tuple[str, ...]) -> str | None:
    for key in keys:
        path = _resolve_meta_path(data_info.get(key), data_root)
        if path and os.path.exists(path):
            return path
    return None


def resolve_condition_video(
    condition_dir: str,
    metadata: list[dict],
    sample_idx: int,
    cam_name: str,
    prefix: str,
    include_semantic_fallbacks: bool = False,
    meta_keys: tuple[str, ...] = (),
) -> str:
    if sample_idx < len(metadata):
        path = _existing_meta_path(metadata[sample_idx], condition_dir, meta_keys)
        if path is not None:
            return path

    candidates = [
        os.path.join(condition_dir, f"{prefix}_{sample_idx:06d}_{cam_name}.mp4"),
    ]
    if include_semantic_fallbacks:
        candidates.extend(
            [
                os.path.join(condition_dir, f"SEMANTIC_OCC005_{sample_idx:06d}_{cam_name}.mp4"),
                os.path.join(condition_dir, f"SEMANTIC_{sample_idx:06d}_{cam_name}.mp4"),
                os.path.join(condition_dir, f"{cam_name}.mp4"),
            ]
        )
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Cannot find condition video for {cam_name}: {candidates}")


def resolve_gt_video(condition_dir: str, metadata: list[dict], sample_idx: int, cam_name: str) -> str | None:
    if sample_idx >= len(metadata):
        return None
    return _existing_meta_path(metadata[sample_idx], condition_dir, (f"file_path_{cam_name}",))


def resolve_transformer_checkpoint_path(transformer_path: str) -> str:
    transformer_subdir = os.path.join(transformer_path, "transformer")
    if os.path.isdir(transformer_subdir):
        return transformer_subdir
    return transformer_path


def resolve_lora_path(transformer_path: str, lora_path: str | None) -> str | None:
    if lora_path in (None, "", "none", "None"):
        return None
    if lora_path != "auto":
        if not os.path.exists(lora_path):
            raise FileNotFoundError(f"Cannot find LoRA checkpoint: {lora_path}")
        return lora_path

    candidates = [
        os.path.join(os.path.dirname(transformer_path), "lora.safetensors"),
        os.path.join(transformer_path, "lora.safetensors"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def _is_auto(value: str | None) -> bool:
    return value is None or value.strip() == "" or value.strip().lower() in {"auto", "none", "null"}


def _read_lora_metadata(lora_path: str) -> dict[str, str]:
    if os.path.splitext(lora_path)[1] != ".safetensors":
        return {}
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        return dict(f.metadata() or {})


def _infer_lora_targets_from_keys(keys: list[str]) -> str:
    inferred = []
    for key in keys:
        module_name = key.split(".", 1)[0]
        match = re.match(r"^lora_unet__blocks_\d+_(.+)$", module_name)
        if match is None:
            continue
        # lora_unet__blocks_0_self_attn_q -> self_attn.q
        suffix = match.group(1).split("_")
        if len(suffix) >= 3 and suffix[0] in {"self", "cross"} and suffix[1] == "attn":
            target = f"{suffix[0]}_attn.{'.'.join(suffix[2:])}"
        elif suffix[0] == "ffn":
            target = "ffn" if len(suffix) == 1 else f"ffn.{'.'.join(suffix[1:])}"
        else:
            target = ".".join(suffix)
        if target not in inferred:
            inferred.append(target)
    if not inferred:
        raise ValueError(
            f"Cannot infer LoRA target modules from {lora_path}. "
            "Please pass --lora_target_name explicitly."
        )
    return ",".join(inferred)


def infer_lora_config(
    lora_path: str,
    rank: int | None,
    alpha: float | None,
    dropout: float | None,
    target_name: str | None,
    skip_name: str | None,
) -> tuple[int, float, float, str, str]:
    tensors = load_file(lora_path, device="cpu")
    metadata = _read_lora_metadata(lora_path)
    inferred_rank = rank
    inferred_alpha = alpha
    inferred_dropout = dropout
    for key, value in tensors.items():
        if key.endswith("lora_down.weight") and inferred_rank is None:
            inferred_rank = int(value.shape[0])
        if key.endswith(".alpha") and inferred_alpha is None:
            inferred_alpha = float(value.item())
        if inferred_rank is not None and inferred_alpha is not None:
            break
    if inferred_rank is None:
        raise ValueError(f"Cannot infer LoRA rank from {lora_path}. Please pass --lora_rank.")
    if inferred_alpha is None:
        inferred_alpha = float(inferred_rank)
    if inferred_dropout is None:
        metadata_dropout = metadata.get("lora_dropout")
        inferred_dropout = 0.0 if _is_auto(metadata_dropout) else float(metadata_dropout)

    if _is_auto(target_name):
        metadata_target = metadata.get("lora_target_name")
        target_name = (
            metadata_target
            if not _is_auto(metadata_target)
            else _infer_lora_targets_from_keys(list(tensors.keys()))
        )
    if _is_auto(skip_name):
        metadata_skip = metadata.get("lora_skip_name")
        skip_name = metadata_skip if not _is_auto(metadata_skip) else "ffn,side_adapter,cross_view_attn"
    return inferred_rank, inferred_alpha, inferred_dropout, target_name, skip_name


def attach_lora_if_present(transformer: torch.nn.Module, args: argparse.Namespace) -> None:
    lora_path = resolve_lora_path(args.transformer_path, args.lora_path)
    if lora_path is None:
        return
    rank, alpha, dropout, target_name, skip_name = infer_lora_config(
        lora_path,
        args.lora_rank,
        args.lora_alpha,
        args.lora_dropout,
        args.lora_target_name,
        args.lora_skip_name,
    )
    print(
        "Resolved transformer LoRA config: "
        f"rank={rank}, alpha={alpha}, dropout={dropout}, "
        f"target_name={target_name}, skip_name={skip_name}"
    )
    lora_network = create_network(
        multiplier=1.0,
        network_dim=rank,
        network_alpha=alpha,
        text_encoder=None,
        transformer=transformer,
        neuron_dropout=dropout,
        target_name=target_name,
        skip_name=skip_name,
    )
    lora_network.apply_to(
        text_encoder=None,
        unet=transformer,
        apply_text_encoder=False,
        apply_unet=True,
    )
    lora_network.load_weights(lora_path)
    transformer.add_module("lora_network", lora_network)
    print(f"Loaded transformer LoRA from {lora_path} with rank={rank}, alpha={alpha}.")


def override_condition_scales(transformer: torch.nn.Module, args: argparse.Namespace) -> None:
    updates = {}
    if args.occ_condition_scale is not None:
        updates["occ_condition_scale"] = float(args.occ_condition_scale)
    if args.box_condition_scale is not None:
        updates["box_condition_scale"] = float(args.box_condition_scale)
    if not updates:
        return
    transformer.register_to_config(**updates)
    print(
        "Override condition scales: "
        + ", ".join(f"{key}={value:g}" for key, value in updates.items())
    )


def build_scheduler(config: dict, shift: float) -> FlowMatchEulerDiscreteScheduler:
    scheduler_kwargs = OmegaConf.to_container(config["scheduler_kwargs"])
    scheduler_kwargs["shift"] = shift
    return FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, scheduler_kwargs)
    )


def inference_candidates(args: argparse.Namespace) -> list[CandidateConfig]:
    defaults = CandidateConfig(
        name="single",
        seed=args.seed,
        guidance_scale=args.guidance_scale,
        shift=args.shift,
        num_inference_steps=args.num_inference_steps,
    )
    if args.quality_search_plan is None:
        return [defaults]
    return load_candidate_plan(args.quality_search_plan, defaults)


def save_generated_videos(
    sample: torch.Tensor,
    output_dir: Path,
    fps: int,
    camera_names: tuple[str, ...],
) -> tuple[dict[str, Path], Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    camera_paths: dict[str, Path] = {}
    for view_idx, cam_name in enumerate(camera_names):
        path = output_dir / f"{cam_name}.mp4"
        save_videos_grid(sample[view_idx : view_idx + 1], str(path), fps=fps, n_rows=1)
        camera_paths[cam_name] = path
    surround_path = output_dir / "generation_surround.mp4"
    save_videos_grid(sample, str(surround_path), fps=fps, n_rows=_surround_grid_nrow(len(camera_names)))
    return camera_paths, surround_path


def main() -> None:
    args = parse_args()
    weight_dtype = get_weight_dtype(args.dtype)
    device = "cuda"
    sample_size = [args.height, args.width]
    os.makedirs(args.save_path, exist_ok=True)

    metadata = load_metadata(args.meta_path)
    camera_names = resolve_camera_names(
        metadata,
        args.sample_idx,
        camera_names=args.camera_names,
        num_camera_views=args.num_camera_views,
    )
    args.num_camera_views = len(camera_names)
    print(f"Camera contract: num_camera_views={args.num_camera_views}, camera_names={camera_names}")

    config = OmegaConf.load(args.config_path)
    transformer_cls = get_transformer_class(args.transformer_class)
    vae_cls = get_vae_class(args.vae_class)
    transformer_checkpoint_path = resolve_transformer_checkpoint_path(args.transformer_path)
    resolved_lora_path = resolve_lora_path(args.transformer_path, args.lora_path)
    lora_metadata = _read_lora_metadata(resolved_lora_path) if resolved_lora_path is not None else {}
    detail_lora_sigma_gate, detail_gate_config = resolve_detail_lora_gate(
        args,
        lora_metadata,
    )
    if detail_lora_sigma_gate and resolved_lora_path is None:
        raise ValueError("Detail LoRA sigma gating requires a LoRA checkpoint.")
    print(
        "Detail LoRA gate: "
        f"enabled={detail_lora_sigma_gate}, "
        f"type={detail_gate_config.gate_type}, "
        f"full_max_sigma={detail_gate_config.full_max_sigma:g}, "
        f"zero_min_sigma={detail_gate_config.zero_min_sigma:g}"
    )
    transformer_kwargs = build_transformer_kwargs(config, args, lora_metadata=lora_metadata)
    print(
        "Cross-view config: "
        f"enable={transformer_kwargs.get('enable_cross_view_attn', False)}, "
        f"mode={transformer_kwargs.get('cross_view_attn_mode', 'row')}, "
        f"register_gate={transformer_kwargs.get('register_cross_view_use_gate', False)}, "
        f"learnable_full_ref={transformer_kwargs.get('add_learnable_full_ref', False)}"
    )
    transformer = transformer_cls.from_pretrained(
        transformer_checkpoint_path,
        low_cpu_mem_usage=False,
        torch_dtype=weight_dtype,
        transformer_additional_kwargs=transformer_kwargs,
    )
    attach_lora_if_present(transformer, args)
    transformer.eval()
    override_condition_scales(transformer, args)

    if not transformer.config.get("add_occ_side_adapter", False):
        raise ValueError(f"{args.transformer_path} is not an OCC side-adapter checkpoint.")
    if transformer.config.get("add_ref_conv", False):
        raise ValueError("OCC side-adapter inference should not enable ref_conv.")
    needs_box_condition = transformer.config.get("add_box_side_adapter", False) and not args.disable_box_condition

    vae = vae_cls.from_pretrained(
        os.path.join(args.base_model_path, config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(weight_dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(args.base_model_path, config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")),
    )
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(args.base_model_path, config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    ).eval()

    scheduler = build_scheduler(config, args.shift)
    print(
        "Inference scheduler: "
        f"{scheduler.__class__.__name__}, "
        f"num_inference_steps={args.num_inference_steps}, "
        f"shift={scheduler.config.shift}"
    )
    pipeline = WanFunControlPipeline(
        transformer=transformer,
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        scheduler=scheduler,
        clip_image_encoder=None,
    )

    if args.gpu_memory_mode == "sequential_cpu_offload":
        replace_parameters_by_name(
            transformer,
            ["modulation", "view_embedding", "learnable_full_ref", "register_cross_view_gate"],
            device=device,
        )
        if hasattr(transformer, "freqs"):
            transformer.freqs = transformer.freqs.to(device=device)
        if hasattr(transformer, "mv_freqs"):
            transformer.mv_freqs = transformer.mv_freqs.to(device=device)
        pipeline.enable_sequential_cpu_offload(device=device)
    elif args.gpu_memory_mode == "model_cpu_offload":
        pipeline.enable_model_cpu_offload(device=device)
    else:
        pipeline.to(device=device)

    prompt = load_prompt(metadata, args.sample_idx, args.prompt)
    condition_sample_idx = args.condition_sample_idx if args.condition_sample_idx is not None else args.sample_idx
    box_condition_sample_idx = (
        args.box_condition_sample_idx
        if args.box_condition_sample_idx is not None
        else condition_sample_idx
    )
    if args.require_non_empty_prompt and prompt.strip() == "":
        raise ValueError(
            "Prompt is empty. Pass --prompt, use a meta.json with non-empty text, "
            "or disable --require_non_empty_prompt."
        )
    print(f"Prompt: {prompt if prompt.strip() else '<empty>'}")
    condition_paths = [
        resolve_condition_video(
            args.condition_dir,
            metadata,
            condition_sample_idx,
            cam_name,
            args.condition_prefix,
            include_semantic_fallbacks=True,
            meta_keys=(f"control_file_path_{cam_name}",),
        )
        for cam_name in camera_names
    ]
    box_condition_paths = None
    if needs_box_condition:
        box_condition_dir = args.box_condition_dir or args.condition_dir
        box_condition_paths = [
            resolve_condition_video(
                box_condition_dir,
                metadata,
                box_condition_sample_idx,
                cam_name,
                args.box_condition_prefix,
                meta_keys=(
                    f"box_control_file_path_{cam_name}",
                    f"box_gaussian_file_path_{cam_name}",
                    f"box_file_path_{cam_name}",
                ),
            )
            for cam_name in camera_names
        ]
    gt_paths = None
    if not args.skip_gt_compare:
        gt_paths = [
            resolve_gt_video(args.condition_dir, metadata, args.sample_idx, cam_name)
            for cam_name in camera_names
        ]
        if any(path is None for path in gt_paths):
            missing = [cam_name for cam_name, path in zip(camera_names, gt_paths) if path is None]
            print(f"Skip GT comparison because metadata has no readable GT paths for: {missing}")
            gt_paths = None

    candidates = inference_candidates(args)
    sample_dir = Path(args.save_path) / f"sample_{args.sample_idx:06d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    candidate_video_paths: dict[str, dict[str, Path]] = {}
    candidate_surround_paths: dict[str, Path] = {}
    candidate_compare_paths: dict[str, Path] = {}
    with torch.no_grad():
        video_length = (
            int((args.video_length - 1) // vae.config.temporal_compression_ratio * vae.config.temporal_compression_ratio) + 1
            if args.video_length != 1
            else 1
        )
        input_video = torch.cat(
            [
                get_video_to_video_latent(
                    path,
                    video_length=video_length,
                    sample_size=sample_size,
                    fps=args.fps,
                    ref_image=None,
                    resize_mode="cover",
                    expected_source_size=None if args.allow_non_native_condition_input else (1080, 1920),
                )[0]
                for path in condition_paths
            ],
            dim=0,
        )
        if args.zero_occ_condition:
            input_video = torch.zeros_like(input_video)
        box_input_video = None
        if box_condition_paths is not None:
            box_input_video = torch.cat(
                [
                    get_video_to_video_latent(
                        path,
                        video_length=video_length,
                        sample_size=sample_size,
                        fps=args.fps,
                        ref_image=None,
                        resize_mode="cover",
                        expected_source_size=None if args.allow_non_native_condition_input else (1080, 1920),
                    )[0]
                    for path in box_condition_paths
                ],
                dim=0,
            )
            if args.zero_box_condition:
                box_input_video = torch.zeros_like(box_input_video)
        gt_video = None
        if gt_paths is not None:
            gt_video = torch.cat(
                [
                    get_video_to_video_latent(
                        path,
                        video_length=video_length,
                        sample_size=sample_size,
                        fps=args.fps,
                        ref_image=None,
                        resize_mode="cover",
                        expected_source_size=None if args.allow_non_native_condition_input else (1080, 1920),
                    )[0]
                    for path in gt_paths
                ],
                dim=0,
            )

        # Keep visualization tensors isolated from pipeline-side preprocessing.
        vis_input_video = input_video.detach().cpu().clone()
        vis_box_input_video = box_input_video.detach().cpu().clone() if box_input_video is not None else None
        vis_gt_video = gt_video.detach().cpu().clone() if gt_video is not None else None

        for candidate in candidates:
            pipeline.scheduler = build_scheduler(config, candidate.shift)
            generator = torch.Generator(device=device).manual_seed(candidate.seed)
            print(
                "Inference candidate: "
                f"name={candidate.name}, seed={candidate.seed}, "
                f"guidance_scale={candidate.guidance_scale:g}, shift={candidate.shift:g}, "
                f"num_inference_steps={candidate.num_inference_steps}"
            )
            output = pipeline(
                prompt,
                num_frames=video_length,
                negative_prompt=args.negative_prompt,
                height=args.height,
                width=args.width,
                generator=generator,
                guidance_scale=candidate.guidance_scale,
                num_inference_steps=candidate.num_inference_steps,
                num_videos_per_prompt=len(camera_names),
                control_video=input_video,
                box_control_video=box_input_video,
                control_camera_video=None,
                ref_image=None,
                start_image=None,
                clip_image=None,
                shift=candidate.shift,
                detail_lora_sigma_gate=detail_lora_sigma_gate,
                detail_lora_full_max_sigma=detail_gate_config.full_max_sigma,
                detail_lora_zero_min_sigma=detail_gate_config.zero_min_sigma,
                detail_lora_gate_type=detail_gate_config.gate_type,
            )
            sample = output.videos.detach().cpu()
            candidate_dir = (
                sample_dir / "quality_candidates" / candidate.name
                if args.quality_search_plan is not None
                else sample_dir
            )
            camera_paths, surround_path = save_generated_videos(
                sample,
                candidate_dir,
                args.fps,
                camera_names,
            )
            candidate_video_paths[candidate.name] = camera_paths
            candidate_surround_paths[candidate.name] = surround_path
            compare_rows = []
            if vis_gt_video is not None:
                compare_rows.append(vis_gt_video)
            compare_rows.append(vis_input_video)
            if vis_box_input_video is not None:
                compare_rows.append(vis_box_input_video)
            compare_rows.append(sample)
            compare_path = candidate_dir / "gt_occ_box_generation_surround.mp4"
            save_videos_grid(
                torch.cat(compare_rows, dim=0),
                str(compare_path),
                fps=args.fps,
                n_rows=len(camera_names),
            )
            candidate_compare_paths[candidate.name] = compare_path
            if args.quality_search_plan is not None:
                write_candidate_config(candidate_dir / "inference_config.json", candidate)
            del output, sample
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.quality_search_plan is not None:
        if args.quality_use_gt_reference and gt_paths is None:
            raise FileNotFoundError("GT-assisted candidate selection requested, but synchronized RGB is unavailable")
        reference_videos = (
            dict(zip(camera_names, (Path(path) for path in gt_paths)))
            if args.quality_use_gt_reference and gt_paths is not None
            else None
        )
        condition_video_map = dict(zip(camera_names, (Path(path) for path in condition_paths)))
        box_video_map = (
            dict(zip(camera_names, (Path(path) for path in box_condition_paths)))
            if box_condition_paths is not None
            else None
        )
        quality_config = QualityConfig(
            expected_frames=video_length,
            expected_fps=float(args.fps),
            analysis_width=args.quality_analysis_width,
            temporal_stride=args.quality_temporal_stride,
        )
        report = evaluate_candidates(
            candidates=candidate_video_paths,
            camera_names=camera_names,
            config=quality_config,
            condition_videos=condition_video_map,
            box_videos=box_video_map,
            reference_videos=reference_videos,
            candidate_configs={candidate.name: asdict(candidate) for candidate in candidates},
        )
        selected_name = str(report["selected_candidate"])
        selected_videos = candidate_video_paths[selected_name]
        final_videos = selected_videos
        selected_variant = "raw"
        if args.quality_postprocess_selected:
            postprocessed_videos, postprocess_receipts = postprocess_selected_videos(
                selected_videos,
                sample_dir / "quality_postprocessed" / selected_name,
                camera_names,
            )
            postprocess_comparison = evaluate_candidates(
                candidates={"raw": selected_videos, "postprocessed": postprocessed_videos},
                camera_names=camera_names,
                config=quality_config,
                condition_videos=condition_video_map,
                box_videos=box_video_map,
                reference_videos=reference_videos,
            )
            selected_variant = str(postprocess_comparison["selected_candidate"])
            if selected_variant == "postprocessed":
                final_videos = postprocessed_videos
            report["postprocess"] = {
                "selected_variant": selected_variant,
                "receipts": postprocess_receipts,
                "comparison": postprocess_comparison,
            }
        promote_selected_videos(final_videos, sample_dir, camera_names)
        if selected_variant == "postprocessed":
            report["postprocess"]["surround"] = write_surround_video(
                final_videos,
                camera_names,
                sample_dir / "generation_surround.mp4",
                columns=_surround_grid_nrow(len(camera_names)),
            )
        else:
            shutil.copy2(candidate_surround_paths[selected_name], sample_dir / "generation_surround.mp4")
        shutil.copy2(
            candidate_compare_paths[selected_name],
            sample_dir / "gt_occ_box_generation_surround.mp4",
        )
        write_quality_report(sample_dir / "quality_report.json", report)
        print(f"Selected inference candidate: {selected_name} ({selected_variant})")

    surround_nrow = _surround_grid_nrow(len(camera_names))
    save_videos_grid(vis_input_video, str(sample_dir / "semantic_occ_surround.mp4"), fps=args.fps, n_rows=surround_nrow)
    if vis_box_input_video is not None:
        save_videos_grid(vis_box_input_video, str(sample_dir / "box_gaussian_surround.mp4"), fps=args.fps, n_rows=surround_nrow)
    if vis_gt_video is not None:
        save_videos_grid(vis_gt_video, str(sample_dir / "gt_rgb_surround.mp4"), fps=args.fps, n_rows=surround_nrow)
    debug_path = save_debug_inputs_png(str(sample_dir), vis_gt_video, vis_input_video, vis_box_input_video)
    if debug_path is not None:
        print(f"Saved inference input debug grid to {debug_path}")

    with (sample_dir / "prompt.txt").open("w", encoding="utf-8") as f:
        f.write(prompt + "\n")
        f.write(f"sample_idx={args.sample_idx}\n")
        f.write(f"condition_sample_idx={condition_sample_idx}\n")
        f.write(f"box_condition_sample_idx={box_condition_sample_idx}\n")
    with (sample_dir / "cross_view_runtime.txt").open("w", encoding="utf-8") as f:
        f.write(f"num_camera_views={len(camera_names)}\n")
        f.write(f"camera_names={','.join(camera_names)}\n")
        f.write(f"enable_cross_view_attn={transformer.config.get('enable_cross_view_attn', False)}\n")
        f.write(f"cross_view_attn_mode={transformer.config.get('cross_view_attn_mode', 'row')}\n")
        f.write(f"register_cross_view_use_gate={transformer.config.get('register_cross_view_use_gate', False)}\n")
        f.write(f"register_cross_view_with_ffn={transformer.config.get('register_cross_view_with_ffn', True)}\n")
        f.write(f"add_learnable_full_ref={transformer.config.get('add_learnable_full_ref', False)}\n")
        f.write(f"detail_lora_sigma_gate={detail_lora_sigma_gate}\n")
        f.write(f"detail_lora_gate_type={detail_gate_config.gate_type}\n")
        f.write(f"detail_lora_full_max_sigma={detail_gate_config.full_max_sigma}\n")
        f.write(f"detail_lora_zero_min_sigma={detail_gate_config.zero_min_sigma}\n")
    print(f"Saved OCC side-adapter no-ref inference to {sample_dir}")


if __name__ == "__main__":
    main()
