from __future__ import annotations

from typing import Optional

from diffusers import FlowMatchEulerDiscreteScheduler

from ..models import AutoencoderKLWan, AutoTokenizer, Wan2_2Transformer3DModel, WanT5EncoderModel
from .pipeline_wan_fun_control import WanFunControlPipeline


class Wan2_2FunControlPipeline(WanFunControlPipeline):
    """Wan2.2-Fun single-transformer control pipeline compatibility wrapper.

    The current driving stack uses the shared Wan control implementation for
    multi-view control-video conditioning. Wan2.2-Fun-5B-Control is a single
    transformer checkpoint, so this wrapper keeps the official class name and
    constructor shape while delegating to the existing native control path.
    """

    _optional_components = ["clip_image_encoder", "transformer_2"]
    model_cpu_offload_seq = "text_encoder->clip_image_encoder->transformer->vae"

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        text_encoder: WanT5EncoderModel,
        vae: AutoencoderKLWan,
        transformer: Wan2_2Transformer3DModel,
        scheduler: FlowMatchEulerDiscreteScheduler,
        transformer_2: Optional[Wan2_2Transformer3DModel] = None,
        clip_image_encoder=None,
    ) -> None:
        if transformer_2 is not None:
            raise ValueError(
                "This wrapper supports the single-transformer Wan2.2-Fun-5B-Control path only. "
                "Use the upstream Wan2.2 MoE pipeline for high/low-noise transformer pairs."
            )
        super().__init__(
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            vae=vae,
            transformer=transformer,
            scheduler=scheduler,
            clip_image_encoder=clip_image_encoder,
        )
        self.register_modules(transformer_2=None)


class Wan2_2FunPipeline(Wan2_2FunControlPipeline):
    """Compatibility alias for UI imports in single-transformer text/video generation."""


class Wan2_2FunInpaintPipeline(Wan2_2FunControlPipeline):
    """Compatibility alias for UI imports in single-transformer inpaint/control mode."""
