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
import logging
import math
import os
import pickle
import random
import shutil
import sys
from collections import deque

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
from videox_fun.models import (AutoencoderKLWan, AutoencoderKLWan3_8, CLIPModel,
                               Wan2_2Transformer3DModel, WanT5EncoderModel,
                               WanTransformer3DModel)
from videox_fun.pipeline import WanFunControlPipeline
from videox_fun.utils.discrete_sampler import DiscreteSampling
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


TRANSFORMER_CLASSES = {
    "WanTransformer3DModel": WanTransformer3DModel,
    "Wan2_2Transformer3DModel": Wan2_2Transformer3DModel,
}

VAE_CLASSES = {
    "AutoencoderKLWan": AutoencoderKLWan,
    "AutoencoderKLWan3_8": AutoencoderKLWan3_8,
}


def get_transformer_class(name):
    if name not in TRANSFORMER_CLASSES:
        raise ValueError(f"Unsupported transformer_class={name}. Choices: {sorted(TRANSFORMER_CLASSES)}")
    return TRANSFORMER_CLASSES[name]


def get_vae_class(name):
    if name not in VAE_CLASSES:
        raise ValueError(f"Unsupported vae_class={name}. Choices: {sorted(VAE_CLASSES)}")
    return VAE_CLASSES[name]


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


def load_checkpoint_state_dict(path):
    if os.path.isdir(path):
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


def configure_occ_semantic_branches(config, args):
    if not 0 <= args.occ_full_ref_dropout <= 1:
        raise ValueError("--occ_full_ref_dropout must be in [0, 1].")
    if not 0 <= args.box_condition_dropout <= 1:
        raise ValueError("--box_condition_dropout must be in [0, 1].")
    if args.control_occ_side_adapter and (args.control_occ_full_ref or args.control_occ_clip_context):
        raise ValueError("--control_occ_side_adapter should not be combined with old occ_full_ref/occ_clip_context branches.")
    if args.control_occ_side_adapter and args.train_mode == "control_camera_ref":
        raise ValueError("--control_occ_side_adapter expects semantic OCC control videos, not control_camera_ref mode.")
    if args.control_box_side_adapter and not args.control_occ_side_adapter:
        raise ValueError("--control_box_side_adapter currently expects --control_occ_side_adapter.")
    if args.finetune_type == "lora" and not (args.control_occ_side_adapter or args.control_box_side_adapter):
        raise ValueError("--finetune_type=lora is currently scoped to side-adapter training.")
    transformer_kwargs = config["transformer_additional_kwargs"]
    side_adapter_in_channels = args.side_adapter_in_channels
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
    if args.control_occ_side_adapter:
        transformer_kwargs["add_occ_side_adapter"] = True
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
    if args.control_occ_side_adapter:
        for module_name in ("occ_side_adapter", "occ_side_gates"):
            if module_name not in args.trainable_modules:
                args.trainable_modules.append(module_name)
    if args.control_box_side_adapter:
        for module_name in ("box_side_adapter", "box_side_gates"):
            if module_name not in args.trainable_modules:
                args.trainable_modules.append(module_name)


def generate_timestep_with_lognorm(low, high, shape, device="cpu", generator=None):
    u = torch.normal(mean=0.0, std=1.0, size=shape, device=device, generator=generator)
    t = 1 / (1 + torch.exp(-u)) * (high - low) + low
    return torch.clip(t.to(torch.int32), low, high - 1)

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.18.0.dev0")

logger = get_logger(__name__, log_level="INFO")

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
        help="Transformer class to instantiate. Wan2.2-only runs should keep the default.",
    )
    parser.add_argument(
        "--vae_class",
        type=str,
        default="AutoencoderKLWan3_8",
        choices=sorted(VAE_CLASSES),
        help="VAE class to instantiate. Wan2.2 TI2V uses AutoencoderKLWan3_8.",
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
        choices=["adapter", "lora"],
        help="Fine-tuning mode. `lora` trains OCC side adapter plus transformer LoRA modules.",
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
        default=32,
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
        "--lora_weight_decay",
        type=float,
        default=0.0,
        help="Weight decay for transformer LoRA parameters.",
    )
    parser.add_argument(
        "--lora_skip_name",
        type=str,
        default="side_adapter",
        help="Skip module names containing this substring when creating transformer LoRA.",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default=None,
        help="Optional LoRA checkpoint path used to initialize transformer LoRA modules.",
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
        if args.train_mode not in ("normal", "control"):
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
    if args.train_mode not in ("normal", "control"):
        clip_image_encoder.requires_grad_(False)

    lora_network = None

    if args.transformer_path is not None:
        print(f"From checkpoint: {args.transformer_path}")
        state_dict = load_checkpoint_state_dict(args.transformer_path)
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict

        m, u = transformer3d.load_state_dict(state_dict, strict=False)
        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")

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
            skip_name=args.lora_skip_name,
        )
        lora_network.apply_to(
            text_encoder=None,
            unet=transformer3d,
            apply_text_encoder=False,
            apply_unet=True,
        )
        if args.lora_path:
            info = lora_network.load_weights(args.lora_path)
            if accelerator.is_main_process:
                accelerator.print(f"Initialized transformer LoRA from {args.lora_path}: {info}")
        lora_network.requires_grad_(True)
        transformer3d.add_module("lora_network", lora_network)
        if accelerator.is_main_process:
            trainable_lora_params = sum(p.numel() for p in lora_network.parameters() if p.requires_grad)
            accelerator.print(
                "Enabled transformer LoRA for OCC side adapter training: "
                f"rank={args.lora_rank}, alpha={args.lora_alpha}, "
                f"dropout={args.lora_dropout}, trainable_params={trainable_lora_params}"
            )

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
            "lora_skip_name": str(args.lora_skip_name),
            "control_branch": "occ_box_side_adapter" if args.control_box_side_adapter else "occ_side_adapter",
            "box_control_prefix": str(args.box_control_prefix),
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

    trainable_params = list(filter(lambda p: p.requires_grad, transformer3d.parameters()))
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
        lora_params = [param for param in lora_network.parameters() if param.requires_grad]
        trainable_params_optim.append(
            {
                "params": lora_params,
                "lr": args.lora_learning_rate,
                "weight_decay": args.lora_weight_decay,
            }
        )
        if accelerator.is_main_process:
            print(
                f"Set {len(lora_params)} LoRA parameter tensors to lr : "
                f"{args.lora_learning_rate}, weight_decay : {args.lora_weight_decay}"
            )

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
    )

    def worker_init_fn(_seed):
        _seed = _seed * 256
        def _worker_init_fn(worker_id):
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
    if args.train_mode not in ("normal", "control"):
        clip_image_encoder.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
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
            if os.path.exists(pkl_path):
                with open(pkl_path, 'rb') as file:
                    _, first_epoch = pickle.load(file)
            else:
                first_epoch = global_step // num_update_steps_per_epoch
            print(f"Load pkl from {pkl_path}. Get first_epoch = {first_epoch}.")

            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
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

    idx_sampling = DiscreteSampling(args.train_sampling_steps, uniform_sampling=args.uniform_sampling)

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
        train_loss = 0.0
        accum_sample_ids = []
        accum_timestep_means = []
        accum_sigma_means = []
        accum_prompt_empty_ratios = []
        accum_prompt_previews = []
        last_local_step_loss = float("nan")
        last_global_micro_loss = float("nan")
        batch_sampler.sampler.generator = torch.Generator().manual_seed(args.seed + epoch)
        for step, batch in enumerate(train_dataloader):
            
            # print(batch['pixel_values'].shape)
            # import pdb
            # pdb.set_trace()
            # exit(-1)

            # Data batch sanity check
            if epoch == first_epoch and step == 0:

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
                    if args.train_mode not in ("normal", "control"):
                        clip_image_encoder.to(accelerator.device)
                    if not args.enable_text_encoder_in_dataloader:
                        text_encoder.to("cpu")

                full_ref = None
                occ_full_ref = None
                clip_context = None
                occ_context_latents = None
                occ_side_latents = None
                box_side_latents = None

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
                            
                    if args.train_mode != "control":
                        ref_latents = _batch_encode_vae(ref_pixel_values)
                        if args.add_full_ref_image_in_self_attention:
                            full_ref = ref_latents[:, :, 0].clone()

                        ref_latents_conv_in = torch.zeros_like(latents).to(ref_latents.device, ref_latents.dtype)
                        ref_latents_conv_in[:, :, :1] = ref_latents

                        for bs_index in range(ref_latents.size()[0]):
                            if rng is None:
                                zero_init_ref_latents_conv_in = np.random.choice([0, 1], p = [0.90, 0.10])
                            else:
                                zero_init_ref_latents_conv_in = rng.choice([0, 1], p = [0.90, 0.10])

                            if clip_idx[bs_index//6] != 0 or (zero_init_ref_latents_conv_in and latents.size()[1] != 1):
                                ref_latents_conv_in[bs_index, :, :1] = ref_latents_conv_in[bs_index, :, :1] * 0

                            if args.add_full_ref_image_in_self_attention:
                                if rng is None:
                                    zero_init_full_ref_conv_in = np.random.choice([0, 1], p = [0.90, 0.10])
                                else:
                                    zero_init_full_ref_conv_in = rng.choice([0, 1], p = [0.90, 0.10])
                                if clip_idx[bs_index//6] == 0 or zero_init_full_ref_conv_in:
                                    full_ref[bs_index] = full_ref[bs_index] * 0
                        if control_latents is None:
                            control_latents = ref_latents_conv_in
                        else:
                            control_latents = torch.cat([control_latents, ref_latents_conv_in], dim = 1)

                        clip_context = []
                        for clip_pixel_value in clip_pixel_values:
                            clip_image = Image.fromarray(np.uint8(clip_pixel_value.float().cpu().numpy()))
                            clip_image = TF.to_tensor(clip_image).sub_(0.5).div_(0.5).to(clip_image_encoder.device, weight_dtype)
                            _clip_context = clip_image_encoder([clip_image[:, None, :, :]])

                            if rng is None:
                                zero_init_clip_in = np.random.choice([True, False], p=[0.1, 0.9])
                            else:
                                zero_init_clip_in = rng.choice([True, False], p=[0.1, 0.9])
                            clip_context.append(_clip_context if not zero_init_clip_in else torch.zeros_like(_clip_context))
                            
                        clip_context = torch.cat(clip_context)
                    else:
                        if not args.control_occ_side_adapter:
                            zero_ref_latents_conv_in = torch.zeros_like(latents).to(control_latents.device, control_latents.dtype)
                            control_latents = torch.cat([control_latents, zero_ref_latents_conv_in], dim=1)
                                                
                # wait for latents = vae.encode(pixel_values) to complete
                if vae_stream_1 is not None:
                    torch.cuda.current_stream().wait_stream(vae_stream_1)

                if args.low_vram:
                    vae.to('cpu')
                    if args.train_mode not in ("normal", "control"):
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

                if not args.uniform_sampling:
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
                    if bad_before_forward:
                        raise RuntimeError("Non-finite value detected before transformer forward.")

                # Predict the noise residual
                with torch.cuda.amp.autocast(dtype=weight_dtype), torch.cuda.device(device=accelerator.device):
                    full_ref_input = occ_full_ref if args.control_occ_full_ref else (
                        full_ref if args.add_full_ref_image_in_self_attention else None
                    )
                    noise_pred = transformer3d(
                        x=noisy_latents,
                        context=prompt_embeds * 6,
                        t=timesteps,
                        seq_len=seq_len,
                        y=None if args.control_occ_side_adapter else (
                            control_latents if args.train_mode in ("control", "control_ref") else None
                        ),
                        y_camera=control_camera_latents if args.train_mode == "control_camera_ref" else None,
                        clip_fea=clip_context if args.train_mode != "control" else None,
                        full_ref=full_ref_input,
                        occ_context_latents=occ_context_latents if args.control_occ_clip_context else None,
                        occ_side_latents=occ_side_latents if args.control_occ_side_adapter else None,
                        box_side_latents=box_side_latents if args.control_box_side_adapter else None,
                    )

                if args.debug_nonfinite and debug_tensor_stats("noise_pred", noise_pred):
                    raise RuntimeError("Non-finite value detected in transformer output.")
                
                def custom_mse_loss(noise_pred, target, weighting=None, threshold=50):
                    noise_pred = noise_pred.float()
                    target = target.float()
                    diff = noise_pred - target
                    mse_loss = F.mse_loss(noise_pred, target, reduction='none')
                    mask = (diff.abs() <= threshold).float()
                    masked_loss = mse_loss * mask
                    if weighting is not None:
                        masked_loss = masked_loss * weighting
                    final_loss = masked_loss.mean()
                    return final_loss
                
                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)
                loss = custom_mse_loss(noise_pred.float(), target.float(), weighting.float())
                loss = loss.mean()

                if args.debug_nonfinite and debug_tensor_stats("loss", loss):
                    debug_tensor_stats("weighting", weighting)
                    raise RuntimeError("Non-finite loss detected.")

                if args.motion_sub_loss and noise_pred.size()[1] > 2:
                    gt_sub_noise = noise_pred[:, :, 1:].float() - noise_pred[:, :, :-1].float()
                    pre_sub_noise = target[:, :, 1:].float() - target[:, :, :-1].float()
                    sub_loss = F.mse_loss(gt_sub_noise, pre_sub_noise, reduction="mean")
                    loss = loss * (1 - args.motion_sub_loss_ratio) + sub_loss * args.motion_sub_loss_ratio

                # Gather the losses across all processes for logging (if we use distributed training).
                avg_loss = accelerator.gather(loss.repeat(args.train_batch_size)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps
                last_local_step_loss = float(loss.detach().item())
                last_global_micro_loss = float(avg_loss.detach().item())
                timestep_stats = summarize_tensor_stats(timesteps)
                sigma_stats = summarize_tensor_stats(sigmas)
                accum_sample_ids.append(summarize_batch_value(batch.get("idx")))
                accum_timestep_means.append(timestep_stats["mean"])
                accum_sigma_means.append(sigma_stats["mean"])
                prompt_stats = summarize_prompt_batch(
                    batch.get("text"),
                    max_chars=args.log_prompt_max_chars,
                )
                accum_prompt_empty_ratios.append(prompt_stats["empty_ratio"])
                accum_prompt_previews.append(prompt_stats["values"])

                # Backpropagate
                accelerator.backward(loss)
                if args.control_occ_side_adapter and args.occ_side_sanitize_grad:
                    sanitize_trainable_gradients()
                if args.debug_nonfinite and debug_trainable_grad_stats("after_backward"):
                    print(
                        f"[NONFINITE_DEBUG][rank={accelerator.process_index}][step={global_step}] "
                        f"batch_idx={batch.get('idx', 'unknown')}",
                        flush=True,
                    )
                    raise RuntimeError("Non-finite trainable gradient detected after backward.")
                if accelerator.sync_gradients:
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
                    if args.debug_nonfinite and debug_trainable_grad_stats("after_clip"):
                        print(
                            f"[NONFINITE_DEBUG][rank={accelerator.process_index}][step={global_step}] "
                            f"batch_idx={batch.get('idx', 'unknown')}",
                            flush=True,
                        )
                        raise RuntimeError("Non-finite trainable gradient detected after clipping.")
                    if not args.use_deepspeed and not args.use_fsdp and args.report_model_info and accelerator.is_main_process:
                        writer.add_scalar(f'gradients/norm_sum', norm_sum, global_step=global_step)
                        writer.add_scalar(f'gradients/actual_max_grad_norm', actual_max_grad_norm, global_step=global_step)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

                if args.debug_nonfinite and debug_trainable_param_stats("after_optimizer"):
                    print(
                        f"[NONFINITE_DEBUG][rank={accelerator.process_index}][step={global_step}] "
                        f"batch_idx={batch.get('idx', 'unknown')}",
                        flush=True,
                    )
                    raise RuntimeError("Non-finite trainable parameter detected after optimizer step.")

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
                logs = {
                    "local_step_loss": last_local_step_loss,
                    "global_avg_loss": step_global_loss,
                    "rolling_global_loss": rolling_global_loss,
                    "timestep": timestep_mean,
                    "sigma": sigma_mean,
                    "sample_idx": sample_idx_text,
                    "empty_prompt": prompt_empty_ratio,
                    "lr": lr_scheduler.get_last_lr()[0],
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
                        "lr": lr_scheduler.get_last_lr()[0],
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
                        f"sample_idx={sample_idx_text} "
                        f"prompt_empty_ratio={prompt_empty_ratio:.6g} "
                        f"prompt_preview={prompt_preview_text} "
                        f"lr={lr_scheduler.get_last_lr()[0]:.6g}"
                    )
                train_loss = 0.0
                accum_sample_ids = []
                accum_timestep_means = []
                accum_sigma_means = []
                accum_prompt_empty_ratios = []
                accum_prompt_previews = []

                if global_step % args.checkpointing_steps == 0:
                    if args.use_deepspeed or args.use_fsdp or accelerator.is_main_process:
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

                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")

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

    if not args.skip_final_checkpoint and (args.use_deepspeed or args.use_fsdp or accelerator.is_main_process):
        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
        accelerator.save_state(save_path)
        logger.info(f"Saved state to {save_path}")

    accelerator.end_training()


if __name__ == "__main__":
    main()
