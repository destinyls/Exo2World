import argparse
import json
import os
import sys

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_file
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

from videox_fun.models import (
    AutoencoderKLWan,
    AutoencoderKLWan3_8,
    Wan2_2Transformer3DModel,
    WanT5EncoderModel,
    WanTransformer3DModel,
)
from videox_fun.pipeline import WanFunControlPipeline
from videox_fun.utils.fp8_optimization import replace_parameters_by_name
from videox_fun.utils.lora_utils import create_network
from videox_fun.utils.utils import filter_kwargs, get_video_to_video_latent, save_videos_grid


CAM_NAMES = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
]

NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


TRANSFORMER_CLASSES = {
    "WanTransformer3DModel": WanTransformer3DModel,
    "Wan2_2Transformer3DModel": Wan2_2Transformer3DModel,
}
VAE_CLASSES = {
    "AutoencoderKLWan": AutoencoderKLWan,
    "AutoencoderKLWan3_8": AutoencoderKLWan3_8,
}


def get_transformer_class(name: str):
    if name not in TRANSFORMER_CLASSES:
        raise ValueError(f"Unsupported transformer_class={name}. Choices: {sorted(TRANSFORMER_CLASSES)}")
    return TRANSFORMER_CLASSES[name]


def get_vae_class(name: str):
    if name not in VAE_CLASSES:
        raise ValueError(f"Unsupported vae_class={name}. Choices: {sorted(VAE_CLASSES)}")
    return VAE_CLASSES[name]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="No-ref Semantic OCC side-adapter inference.")
    parser.add_argument("--transformer_path", type=str, required=True)
    parser.add_argument("--base_model_path", type=str, default="models/Diffusion_Transformer/Wan2.2-TI2V-5B")
    parser.add_argument("--config_path", type=str, default="config/wan2.2/wan_ti2v_5b.yaml")
    parser.add_argument("--transformer_class", type=str, default="Wan2_2Transformer3DModel", choices=sorted(TRANSFORMER_CLASSES))
    parser.add_argument("--vae_class", type=str, default="AutoencoderKLWan3_8", choices=sorted(VAE_CLASSES))
    parser.add_argument("--condition_dir", type=str, default="data/videos_train_occ005_wan22_1280x704")
    parser.add_argument("--condition_prefix", type=str, default="SEMANTIC_OCC005")
    parser.add_argument("--box_condition_dir", type=str, default=None)
    parser.add_argument("--box_condition_prefix", type=str, default="BOX_GAUSSIAN_OCC005")
    parser.add_argument("--disable_box_condition", action="store_true")
    parser.add_argument("--meta_path", type=str, default="data/videos_train_occ005_wan22_1280x704/meta_occ005_box_prompt_nodepth.json")
    parser.add_argument("--sample_idx", type=int, default=0)
    parser.add_argument("--save_path", type=str, default="samples/occ_side_adapter")
    parser.add_argument("--video_length", type=int, default=37)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--fps", type=int, default=12)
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
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--lora_skip_name", type=str, default="side_adapter")
    return parser.parse_args()


def get_weight_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return torch.float32


def load_prompt(meta_path: str, sample_idx: int, override_prompt: str | None) -> str:
    if override_prompt is not None:
        return override_prompt
    if not meta_path or not os.path.exists(meta_path):
        return ""
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    if isinstance(metadata, list) and sample_idx < len(metadata):
        return metadata[sample_idx].get("text", "")
    return ""


def resolve_condition_video(
    condition_dir: str,
    sample_idx: int,
    cam_name: str,
    prefix: str,
    include_semantic_fallbacks: bool = False,
) -> str:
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


def infer_lora_config(lora_path: str, rank: int | None, alpha: float | None) -> tuple[int, float]:
    tensors = load_file(lora_path, device="cpu")
    inferred_rank = rank
    inferred_alpha = alpha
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
    return inferred_rank, inferred_alpha


def attach_lora_if_present(transformer: torch.nn.Module, args: argparse.Namespace) -> None:
    lora_path = resolve_lora_path(args.transformer_path, args.lora_path)
    if lora_path is None:
        return
    rank, alpha = infer_lora_config(lora_path, args.lora_rank, args.lora_alpha)
    lora_network = create_network(
        multiplier=1.0,
        network_dim=rank,
        network_alpha=alpha,
        text_encoder=None,
        transformer=transformer,
        neuron_dropout=args.lora_dropout,
        skip_name=args.lora_skip_name,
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


def main() -> None:
    args = parse_args()
    weight_dtype = get_weight_dtype(args.dtype)
    device = "cuda"
    sample_size = [args.height, args.width]
    os.makedirs(args.save_path, exist_ok=True)

    config = OmegaConf.load(args.config_path)
    transformer_cls = get_transformer_class(args.transformer_class)
    vae_cls = get_vae_class(args.vae_class)
    transformer_checkpoint_path = resolve_transformer_checkpoint_path(args.transformer_path)
    transformer = transformer_cls.from_pretrained(
        transformer_checkpoint_path,
        low_cpu_mem_usage=False,
        torch_dtype=weight_dtype,
        transformer_additional_kwargs=OmegaConf.to_container(config["transformer_additional_kwargs"]),
    )
    attach_lora_if_present(transformer, args)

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

    scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(config["scheduler_kwargs"]))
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
        replace_parameters_by_name(transformer, ["modulation"], device=device)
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
        raise ValueError(
            "Prompt is empty. Pass --prompt, use a meta.json with non-empty text, "
            "or disable --require_non_empty_prompt."
        )
    print(f"Prompt: {prompt if prompt.strip() else '<empty>'}")
    condition_paths = [
        resolve_condition_video(
            args.condition_dir,
            args.sample_idx,
            cam_name,
            args.condition_prefix,
            include_semantic_fallbacks=True,
        )
        for cam_name in CAM_NAMES
    ]
    box_condition_paths = None
    if needs_box_condition:
        box_condition_dir = args.box_condition_dir or args.condition_dir
        box_condition_paths = [
            resolve_condition_video(box_condition_dir, args.sample_idx, cam_name, args.box_condition_prefix)
            for cam_name in CAM_NAMES
        ]

    generator = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        video_length = (
            int((args.video_length - 1) // vae.config.temporal_compression_ratio * vae.config.temporal_compression_ratio) + 1
            if args.video_length != 1
            else 1
        )
        input_video = torch.cat(
            [
                get_video_to_video_latent(path, video_length=video_length, sample_size=sample_size, fps=args.fps, ref_image=None)[0]
                for path in condition_paths
            ],
            dim=0,
        )
        box_input_video = None
        if box_condition_paths is not None:
            box_input_video = torch.cat(
                [
                    get_video_to_video_latent(path, video_length=video_length, sample_size=sample_size, fps=args.fps, ref_image=None)[0]
                    for path in box_condition_paths
                ],
                dim=0,
            )

        output = pipeline(
            prompt,
            num_frames=video_length,
            negative_prompt=args.negative_prompt,
            height=args.height,
            width=args.width,
            generator=generator,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.num_inference_steps,
            num_videos_per_prompt=len(CAM_NAMES),
            control_video=input_video,
            box_control_video=box_input_video,
            control_camera_video=None,
            ref_image=None,
            start_image=None,
            clip_image=None,
            shift=args.shift,
        )
        sample = output.videos

    sample_dir = os.path.join(args.save_path, f"sample_{args.sample_idx:06d}")
    os.makedirs(sample_dir, exist_ok=True)
    for view_idx, cam_name in enumerate(CAM_NAMES):
        save_videos_grid(sample[view_idx : view_idx + 1], os.path.join(sample_dir, f"{cam_name}.mp4"), fps=args.fps, n_rows=1)
    save_videos_grid(sample, os.path.join(sample_dir, "generation_surround.mp4"), fps=args.fps, n_rows=3)

    with open(os.path.join(sample_dir, "prompt.txt"), "w", encoding="utf-8") as f:
        f.write(prompt + "\n")
    print(f"Saved OCC side-adapter no-ref inference to {sample_dir}")


if __name__ == "__main__":
    main()
