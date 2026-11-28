from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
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

from videox_fun.models import AutoencoderKLWan3_8, CLIPModel, Wan2_2Transformer3DModel, WanT5EncoderModel
from videox_fun.pipeline import Wan2_2FunControlPipeline
from videox_fun.utils.fp8_optimization import replace_parameters_by_name
from videox_fun.utils.lora_utils import create_network
from videox_fun.utils.utils import filter_kwargs, get_image_to_video_latent, get_video_to_video_latent, save_videos_grid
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
from data_processing.nuscenes_api_index import DEFAULT_CAMERAS, resolve_camera_names


CAM_NAMES = DEFAULT_CAMERAS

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wan2.2-Fun-5B-Control OCC/Box composite inference.")
    parser.add_argument("--base_model_path", type=Path, default=Path("models/Diffusion_Transformer/Wan2.2-Fun-5B-Control"))
    parser.add_argument("--config_path", type=Path, default=Path("config/wan2.2/wan_civitai_5b.yaml"))
    parser.add_argument("--checkpoint_path", type=Path, default=None)
    parser.add_argument("--lora_path", type=str, default="auto")
    parser.add_argument("--condition_dir", type=Path, required=True)
    parser.add_argument("--condition_prefix", type=str, default="OCC_BOX_CONTROL")
    parser.add_argument("--box_condition_prefix", type=str, default="BOX_GAUSSIAN_NUSC_FRONTNESS")
    parser.add_argument("--meta_path", type=Path, required=True)
    parser.add_argument("--sample_idx", type=int, default=0)
    parser.add_argument("--save_path", type=Path, default=Path("samples/wan22_fun_control_occ_box"))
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
    parser.add_argument("--guidance_scale", type=float, default=6.0)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument(
        "--gpu_memory_mode",
        choices=("full", "model_cpu_offload", "sequential_cpu_offload"),
        default="model_cpu_offload",
    )
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--negative_prompt", type=str, default=NEGATIVE_PROMPT)
    parser.add_argument("--require_non_empty_prompt", action="store_true")
    parser.add_argument("--lora_rank", type=int, default=None)
    parser.add_argument("--lora_alpha", type=float, default=None)
    parser.add_argument("--lora_dropout", type=float, default=None)
    parser.add_argument("--lora_target_name", type=str, default="auto")
    parser.add_argument("--lora_skip_name", type=str, default="auto")
    parser.add_argument("--add_full_ref_image_in_self_attention", action="store_true")
    parser.add_argument("--enable_ref_clip_context", action="store_true")
    parser.add_argument(
        "--disable_ref_runtime",
        action="store_true",
        help="Keep the checkpoint ref architecture loaded, but do not pass ref image or CLIP image inputs at runtime.",
    )
    parser.add_argument("--ref_frame_index", type=int, default=0)
    parser.add_argument("--ref_image_latent_channels", type=int, default=48)
    parser.add_argument("--add_learnable_full_ref_in_self_attention", action="store_true")
    parser.add_argument("--learnable_full_ref_base_height", type=int, default=22)
    parser.add_argument("--learnable_full_ref_base_width", type=int, default=40)
    parser.add_argument("--learnable_full_ref_init_std", type=float, default=1e-3)
    parser.add_argument("--learnable_full_ref_scale", type=float, default=1.0)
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
    parser.set_defaults(enable_cross_view_attn=None, enable_view_embedding=None, register_cross_view_use_gate=None)
    parser.add_argument("--view_embedding_scale", type=float, default=None)
    parser.add_argument("--num_camera_views", type=int, default=None)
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


def resolve_model_or_repo_subpath(base_path: Path, subpath: str) -> str:
    candidate_path = base_path / subpath
    return str(candidate_path) if candidate_path.exists() else subpath


def metadata_bool(metadata: dict[str, str], key: str) -> bool | None:
    value = metadata.get(key)
    if is_auto(value):
        return None
    return str_to_bool(str(value))


def metadata_float(metadata: dict[str, str], key: str) -> float | None:
    value = metadata.get(key)
    if is_auto(value):
        return None
    return float(value)


def metadata_full_ref_base(metadata: dict[str, str]) -> tuple[int, int] | None:
    value = metadata.get("learnable_full_ref_base")
    if is_auto(value) or "x" not in str(value):
        return None
    height, width = str(value).lower().split("x", 1)
    return int(height), int(width)


def build_transformer_kwargs(config: dict, args: argparse.Namespace, lora_metadata: dict[str, str] | None = None) -> dict:
    lora_metadata = lora_metadata or {}
    transformer_kwargs = OmegaConf.to_container(config["transformer_additional_kwargs"])
    if args.add_full_ref_image_in_self_attention:
        ref_image_latent_channels = int(config.get("vae_kwargs", {}).get("latent_channels", args.ref_image_latent_channels))
        transformer_kwargs["add_ref_conv"] = True
        transformer_kwargs["in_dim_ref_conv"] = ref_image_latent_channels
    transformer_kwargs["add_ref_clip_context"] = bool(args.enable_ref_clip_context)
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
        raise ValueError(
            "Register cross-view inference requires learnable full_ref tokens or real ref full_ref tokens."
        )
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


def save_debug_inputs_png(
    sample_dir: Path,
    rgb_video: torch.Tensor | None,
    occ_video: torch.Tensor,
    box_video: torch.Tensor | None,
    ref_video: torch.Tensor | None = None,
) -> Path | None:
    rows = []
    for video in (rgb_video, occ_video, box_video, ref_video):
        grid = _first_frame_surround_grid(video)
        if grid is not None:
            rows.append(grid)
    if not rows:
        return None
    debug_path = sample_dir / "debug_inputs.png"
    save_image(torch.cat(rows, dim=1), str(debug_path))
    return debug_path


def load_meta(meta_path: Path) -> list[dict]:
    if not meta_path.exists():
        return []
    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    if not isinstance(metadata, list):
        raise ValueError(f"Expected list metadata: {meta_path}")
    return metadata


def resolve_meta_path(condition_dir: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = condition_dir / path
    return path if path.exists() else None


def resolve_optional_condition_video(
    condition_dir: Path,
    metadata: list[dict],
    sample_idx: int,
    cam_name: str,
    meta_keys: tuple[str, ...],
    prefixes: tuple[str, ...] = (),
) -> Path | None:
    if sample_idx < len(metadata):
        for key in meta_keys:
            path = resolve_meta_path(condition_dir, metadata[sample_idx].get(key))
            if path is not None:
                return path
    for prefix in prefixes:
        path = condition_dir / f"{prefix}_{sample_idx:06d}_{cam_name}.mp4"
        if path.exists():
            return path
    return None


def load_optional_surround_video(
    paths: list[Path | None],
    video_length: int,
    sample_size: list[int],
    fps: int,
    expected_source_size: tuple[int, int] | None,
) -> torch.Tensor | None:
    if any(path is None for path in paths):
        return None
    return torch.cat(
        [
            get_video_to_video_latent(
                str(path),
                video_length=video_length,
                sample_size=sample_size,
                fps=fps,
                ref_image=None,
                resize_mode="cover",
                expected_source_size=expected_source_size,
            )[0]
            for path in paths
        ],
        dim=0,
    )


def build_ref_inputs(
    rgb_video: torch.Tensor | None,
    frame_index: int,
) -> tuple[torch.Tensor | None, list | None]:
    if rgb_video is None:
        return None, None
    if rgb_video.dim() != 5:
        raise ValueError(f"Expected [V,C,F,H,W] RGB video for ref inputs, got shape={tuple(rgb_video.shape)}")
    if rgb_video.shape[2] <= 0:
        return None, None
    frame_index = max(0, min(int(frame_index), rgb_video.shape[2] - 1))
    ref_image = rgb_video[:, :, frame_index : frame_index + 1].contiguous()
    clip_images = [
        TF.to_pil_image(rgb_video[view_idx, :, frame_index].detach().float().clamp(0.0, 1.0))
        for view_idx in range(rgb_video.shape[0])
    ]
    return ref_image, clip_images


def load_prompt(meta_path: Path, sample_idx: int, override_prompt: str | None) -> str:
    if override_prompt is not None:
        return override_prompt
    metadata = load_meta(meta_path)
    if sample_idx < len(metadata):
        return metadata[sample_idx].get("text", "")
    return ""


def resolve_condition_video(condition_dir: Path, meta_path: Path, sample_idx: int, cam_name: str, prefix: str) -> Path:
    metadata = load_meta(meta_path)
    if sample_idx < len(metadata):
        value = metadata[sample_idx].get(f"control_file_path_{cam_name}")
        if value:
            path = Path(value)
            if not path.is_absolute():
                path = condition_dir / path
            if path.exists():
                return path
    candidates = [
        condition_dir / f"{prefix}_{sample_idx:06d}_{cam_name}.mp4",
        condition_dir / f"SEMANTIC_OCC005_{sample_idx:06d}_{cam_name}.mp4",
        condition_dir / f"SEMANTIC_{sample_idx:06d}_{cam_name}.mp4",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Cannot find control video for {cam_name}: {candidates}")


def resolve_transformer_path(base_model_path: Path, checkpoint_path: Path | None, config: dict) -> Path:
    if checkpoint_path is not None:
        transformer_dir = checkpoint_path / "transformer"
        if transformer_dir.is_dir():
            return transformer_dir
        if checkpoint_path.is_dir():
            return checkpoint_path
    subpath = config["transformer_additional_kwargs"].get("transformer_subpath", "./")
    return base_model_path / subpath


def resolve_lora_path(checkpoint_path: Path | None, lora_path: str | None) -> Path | None:
    if lora_path in (None, "", "none", "None"):
        return None
    if lora_path != "auto":
        path = Path(lora_path)
        if not path.exists():
            raise FileNotFoundError(f"Cannot find LoRA checkpoint: {path}")
        return path
    if checkpoint_path is None:
        return None
    candidates = [
        checkpoint_path / "lora.safetensors",
        checkpoint_path.parent / "lora.safetensors",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def is_auto(value: str | None) -> bool:
    return value is None or value.strip() == "" or value.strip().lower() in {"auto", "none", "null"}


def read_lora_metadata(lora_path: Path) -> dict[str, str]:
    if lora_path.suffix != ".safetensors":
        return {}
    with safe_open(str(lora_path), framework="pt", device="cpu") as f:
        return dict(f.metadata() or {})


def infer_lora_targets_from_keys(keys: list[str]) -> str:
    inferred = []
    for key in keys:
        module_name = key.split(".", 1)[0]
        match = re.match(r"^lora_unet__blocks_\d+_(.+)$", module_name)
        if match is None:
            continue
        suffix = match.group(1).split("_")
        if len(suffix) >= 3 and suffix[0] in {"self", "cross"} and suffix[1] == "attn":
            target = f"{suffix[0]}_attn.{'.'.join(suffix[2:])}"
        else:
            target = ".".join(suffix)
        if target not in inferred:
            inferred.append(target)
    if not inferred:
        raise ValueError("Cannot infer LoRA targets. Pass --lora_target_name explicitly.")
    return ",".join(inferred)


def infer_lora_config(
    lora_path: Path,
    rank: int | None,
    alpha: float | None,
    dropout: float | None,
    target_name: str | None,
    skip_name: str | None,
) -> tuple[int, float, float, str, str]:
    tensors = load_file(str(lora_path), device="cpu")
    metadata = read_lora_metadata(lora_path)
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
        raise ValueError(f"Cannot infer LoRA rank from {lora_path}")
    if inferred_alpha is None:
        inferred_alpha = float(inferred_rank)
    if inferred_dropout is None:
        metadata_dropout = metadata.get("lora_dropout")
        inferred_dropout = 0.0 if is_auto(metadata_dropout) else float(metadata_dropout)
    if is_auto(target_name):
        metadata_target = metadata.get("lora_target_name")
        target_name = metadata_target if not is_auto(metadata_target) else infer_lora_targets_from_keys(list(tensors.keys()))
    if is_auto(skip_name):
        metadata_skip = metadata.get("lora_skip_name")
        skip_name = metadata_skip if not is_auto(metadata_skip) else "ffn,side_adapter,cross_view_attn"
    return inferred_rank, inferred_alpha, inferred_dropout, target_name, skip_name


def attach_lora_if_present(transformer: torch.nn.Module, args: argparse.Namespace) -> None:
    lora_path = resolve_lora_path(args.checkpoint_path, args.lora_path)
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
    lora_network.apply_to(text_encoder=None, unet=transformer, apply_text_encoder=False, apply_unet=True)
    info = lora_network.load_weights(str(lora_path))
    transformer.add_module("lora_network", lora_network)
    print(f"Loaded transformer LoRA from {lora_path}: {info}")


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
) -> tuple[dict[str, Path], Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    camera_paths: dict[str, Path] = {}
    for view_idx, cam_name in enumerate(CAM_NAMES):
        path = output_dir / f"{cam_name}.mp4"
        save_videos_grid(sample[view_idx : view_idx + 1], str(path), fps=fps, n_rows=1)
        camera_paths[cam_name] = path
    surround_path = output_dir / "generation_surround.mp4"
    save_videos_grid(sample, str(surround_path), fps=fps, n_rows=_surround_grid_nrow(len(CAM_NAMES)))
    return camera_paths, surround_path


def main() -> None:
    args = parse_args()
    metadata = load_meta(args.meta_path)
    camera_names = resolve_camera_names(metadata, args.sample_idx, num_camera_views=args.num_camera_views)
    if camera_names != CAM_NAMES:
        raise ValueError(f"This entrypoint requires camera order {CAM_NAMES}; got {camera_names}")
    args.num_camera_views = len(CAM_NAMES)
    weight_dtype = get_weight_dtype(args.dtype)
    device = "cuda"
    sample_size = [args.height, args.width]
    args.save_path.mkdir(parents=True, exist_ok=True)

    config = OmegaConf.load(args.config_path)
    config_dict = OmegaConf.to_container(config)
    transformer_path = resolve_transformer_path(args.base_model_path, args.checkpoint_path, config_dict)
    resolved_lora_path = resolve_lora_path(args.checkpoint_path, args.lora_path)
    lora_metadata = read_lora_metadata(resolved_lora_path) if resolved_lora_path is not None else {}
    transformer_kwargs = build_transformer_kwargs(config, args, lora_metadata=lora_metadata)
    print(f"Base model: {args.base_model_path}")
    print(f"Transformer path: {transformer_path}")
    print(f"Config path: {args.config_path}")
    print(
        "Cross-view config: "
        f"enable={transformer_kwargs.get('enable_cross_view_attn', False)}, "
        f"mode={transformer_kwargs.get('cross_view_attn_mode', 'row')}, "
        f"register_gate={transformer_kwargs.get('register_cross_view_use_gate', False)}, "
        f"learnable_full_ref={transformer_kwargs.get('add_learnable_full_ref', False)}"
    )

    transformer = Wan2_2Transformer3DModel.from_pretrained(
        str(transformer_path),
        low_cpu_mem_usage=False,
        torch_dtype=weight_dtype,
        transformer_additional_kwargs=transformer_kwargs,
    )
    attach_lora_if_present(transformer, args)

    vae = AutoencoderKLWan3_8.from_pretrained(
        str(args.base_model_path / config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(weight_dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        resolve_model_or_repo_subpath(
            args.base_model_path,
            config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer"),
        ),
    )
    text_encoder = WanT5EncoderModel.from_pretrained(
        str(args.base_model_path / config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    ).eval()
    clip_image_encoder = None
    if args.enable_ref_clip_context:
        clip_image_encoder = CLIPModel.from_pretrained(
            str(args.base_model_path / config["image_encoder_kwargs"].get("image_encoder_subpath", "image_encoder")),
        ).eval()
    scheduler = build_scheduler(config, args.shift)
    print(
        "Inference scheduler: "
        f"{scheduler.__class__.__name__}, "
        f"num_inference_steps={args.num_inference_steps}, "
        f"shift={scheduler.config.shift}"
    )
    pipeline = Wan2_2FunControlPipeline(
        transformer=transformer,
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        clip_image_encoder=clip_image_encoder,
        scheduler=scheduler,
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

    prompt = load_prompt(args.meta_path, args.sample_idx, args.prompt)
    if args.require_non_empty_prompt and prompt.strip() == "":
        raise ValueError("Prompt is empty. Pass --prompt or use a meta file with non-empty text.")
    print(f"Prompt: {prompt if prompt.strip() else '<empty>'}")

    video_length = (
        int((args.video_length - 1) // vae.config.temporal_compression_ratio * vae.config.temporal_compression_ratio) + 1
        if args.video_length != 1
        else 1
    )
    control_paths = [
        resolve_condition_video(args.condition_dir, args.meta_path, args.sample_idx, cam_name, args.condition_prefix)
        for cam_name in CAM_NAMES
    ]
    rgb_debug_paths = [
        resolve_optional_condition_video(
            args.condition_dir,
            metadata,
            args.sample_idx,
            cam_name,
            (f"file_path_{cam_name}",),
        )
        for cam_name in CAM_NAMES
    ]
    box_paths = [
        resolve_optional_condition_video(
            args.condition_dir,
            metadata,
            args.sample_idx,
            cam_name,
            (
                f"box_control_file_path_{cam_name}",
                f"box_gaussian_file_path_{cam_name}",
                f"box_file_path_{cam_name}",
            ),
            prefixes=(
                args.box_condition_prefix,
                "BOX_GAUSSIAN_NUSC_FRONTNESS_OCC005",
                "BOX_GAUSSIAN_OCC005",
                "BOX_GAUSSIAN_NUSC_OCC005",
                "BOX_GAUSSIAN",
            ),
        )
        for cam_name in CAM_NAMES
    ]
    if any(path is None for path in box_paths):
        missing = [cam for cam, path in zip(CAM_NAMES, box_paths) if path is None]
        raise FileNotFoundError(
            "Cannot find Box Gaussian condition videos for "
            f"{missing}; pass --box_condition_prefix or update the meta file."
        )
    print("Control videos:")
    for path in control_paths:
        print(f"  {path}")
    print("Box control videos:")
    for path in box_paths:
        print(f"  {path}")

    candidates = inference_candidates(args)
    sample_dir = args.save_path / f"sample_{args.sample_idx:06d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    candidate_video_paths: dict[str, dict[str, Path]] = {}
    candidate_surround_paths: dict[str, Path] = {}
    with torch.no_grad():
        inpaint_video, inpaint_video_mask, _ = get_image_to_video_latent(
            None,
            None,
            video_length=video_length,
            sample_size=sample_size,
        )
        inpaint_video = inpaint_video.repeat(len(CAM_NAMES), 1, 1, 1, 1)
        inpaint_video_mask = inpaint_video_mask.repeat(len(CAM_NAMES), 1, 1, 1, 1)
        control_video = torch.cat(
            [
                get_video_to_video_latent(
                    str(path),
                    video_length=video_length,
                    sample_size=sample_size,
                    fps=args.fps,
                    ref_image=None,
                    resize_mode="cover",
                    expected_source_size=None if args.allow_non_native_condition_input else (1080, 1920),
                )[0]
                for path in control_paths
            ],
            dim=0,
        )
        box_control_video = torch.cat(
            [
                get_video_to_video_latent(
                    str(path),
                    video_length=video_length,
                    sample_size=sample_size,
                    fps=args.fps,
                    ref_image=None,
                    resize_mode="cover",
                    expected_source_size=None if args.allow_non_native_condition_input else (1080, 1920),
                )[0]
                for path in box_paths
            ],
            dim=0,
        )
        # Keep visualization isolated from pipeline-side preprocessing.
        vis_control_video = control_video.detach().cpu().clone()
        vis_box_video = box_control_video.detach().cpu().clone()
        vis_rgb_video = load_optional_surround_video(
            rgb_debug_paths,
            video_length,
            sample_size,
            args.fps,
            None if args.allow_non_native_condition_input else (1080, 1920),
        )
        vis_rgb_video = vis_rgb_video.detach().cpu().clone() if vis_rgb_video is not None else None
        ref_image = None
        clip_image = None
        runtime_ref_image = None
        runtime_clip_image = None
        if args.add_full_ref_image_in_self_attention or args.enable_ref_clip_context:
            ref_image, clip_image = build_ref_inputs(vis_rgb_video, args.ref_frame_index)
            if args.add_full_ref_image_in_self_attention and ref_image is None:
                raise FileNotFoundError("RGB videos are required to build full_ref inputs.")
            if args.enable_ref_clip_context and clip_image is None:
                raise FileNotFoundError("RGB videos are required to build CLIP reference inputs.")
            if not args.disable_ref_runtime:
                runtime_ref_image = ref_image if args.add_full_ref_image_in_self_attention else None
                runtime_clip_image = clip_image if args.enable_ref_clip_context else None
            elif args.enable_ref_clip_context and clip_image is not None:
                runtime_clip_image = [
                    Image.new("RGB", image.size, color=(0, 0, 0))
                    for image in clip_image
                ]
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
                num_videos_per_prompt=len(CAM_NAMES),
                video=inpaint_video,
                mask_video=inpaint_video_mask,
                control_video=control_video,
                box_control_video=box_control_video,
                control_camera_video=None,
                ref_image=runtime_ref_image,
                start_image=None,
                clip_image=runtime_clip_image,
                shift=candidate.shift,
            )
            candidate_dir = (
                sample_dir / "quality_candidates" / candidate.name
                if args.quality_search_plan is not None
                else sample_dir
            )
            camera_paths, surround_path = save_generated_videos(output.videos, candidate_dir, args.fps)
            candidate_video_paths[candidate.name] = camera_paths
            candidate_surround_paths[candidate.name] = surround_path
            if args.quality_search_plan is not None:
                write_candidate_config(candidate_dir / "inference_config.json", candidate)
            del output
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.quality_search_plan is not None:
        if args.quality_use_gt_reference and any(path is None for path in rgb_debug_paths):
            missing = [camera for camera, path in zip(CAM_NAMES, rgb_debug_paths) if path is None]
            raise FileNotFoundError(f"GT-assisted candidate selection requested, but RGB videos are missing for {missing}")
        reference_videos = (
            {camera: path for camera, path in zip(CAM_NAMES, rgb_debug_paths) if path is not None}
            if args.quality_use_gt_reference
            else None
        )
        condition_video_map = dict(zip(CAM_NAMES, control_paths))
        box_video_map = {camera: path for camera, path in zip(CAM_NAMES, box_paths) if path is not None}
        quality_config = QualityConfig(
            expected_frames=video_length,
            expected_fps=float(args.fps),
            analysis_width=args.quality_analysis_width,
            temporal_stride=args.quality_temporal_stride,
        )
        report = evaluate_candidates(
            candidates=candidate_video_paths,
            camera_names=CAM_NAMES,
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
                CAM_NAMES,
            )
            postprocess_comparison = evaluate_candidates(
                candidates={"raw": selected_videos, "postprocessed": postprocessed_videos},
                camera_names=CAM_NAMES,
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
        promote_selected_videos(final_videos, sample_dir, CAM_NAMES)
        if selected_variant == "postprocessed":
            report["postprocess"]["surround"] = write_surround_video(
                final_videos,
                CAM_NAMES,
                sample_dir / "generation_surround.mp4",
                columns=_surround_grid_nrow(len(CAM_NAMES)),
            )
        else:
            shutil.copy2(candidate_surround_paths[selected_name], sample_dir / "generation_surround.mp4")
        write_quality_report(sample_dir / "quality_report.json", report)
        print(f"Selected inference candidate: {selected_name} ({selected_variant})")
    surround_nrow = _surround_grid_nrow(len(CAM_NAMES))
    if vis_rgb_video is not None:
        save_videos_grid(vis_rgb_video, str(sample_dir / "gt_rgb_surround.mp4"), fps=args.fps, n_rows=surround_nrow)
    save_videos_grid(vis_control_video, str(sample_dir / "control_surround.mp4"), fps=args.fps, n_rows=surround_nrow)
    save_videos_grid(vis_box_video, str(sample_dir / "box_gaussian_surround.mp4"), fps=args.fps, n_rows=surround_nrow)
    debug_ref_image = None if args.disable_ref_runtime else ref_image
    debug_path = save_debug_inputs_png(sample_dir, vis_rgb_video, vis_control_video, vis_box_video, debug_ref_image)
    if debug_path is not None:
        print(f"Saved inference input debug grid to {debug_path}")
    with (sample_dir / "ref_runtime.txt").open("w", encoding="utf-8") as f:
        f.write(f"add_full_ref_image_in_self_attention={args.add_full_ref_image_in_self_attention}\n")
        f.write(f"add_learnable_full_ref={transformer.config.get('add_learnable_full_ref', False)}\n")
        f.write(f"enable_ref_clip_context={args.enable_ref_clip_context}\n")
        f.write(f"disable_ref_runtime={args.disable_ref_runtime}\n")
        f.write(f"enable_cross_view_attn={transformer.config.get('enable_cross_view_attn', False)}\n")
        f.write(f"cross_view_attn_mode={transformer.config.get('cross_view_attn_mode', 'row')}\n")
        f.write(f"register_cross_view_use_gate={transformer.config.get('register_cross_view_use_gate', False)}\n")
    with (sample_dir / "prompt.txt").open("w", encoding="utf-8") as f:
        f.write(prompt + "\n")
    print(f"Saved Wan2.2-Fun-Control inference to {sample_dir}")


if __name__ == "__main__":
    main()
