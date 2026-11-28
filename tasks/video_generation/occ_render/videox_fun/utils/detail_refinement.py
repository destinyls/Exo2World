"""Low-noise detail-refinement helpers shared by training and inference."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SigmaGateConfig:
    """Configuration for a low-noise cosine gate."""

    full_max_sigma: float = 0.3
    zero_min_sigma: float = 0.6
    gate_type: str = "cosine"

    def __post_init__(self) -> None:
        if not 0.0 <= self.full_max_sigma < self.zero_min_sigma:
            raise ValueError(
                "Sigma gate thresholds must satisfy "
                "0 <= full_max_sigma < zero_min_sigma."
            )
        if self.gate_type not in {"cosine", "linear"}:
            raise ValueError(
                f"Unsupported sigma gate type {self.gate_type!r}; "
                "expected 'cosine' or 'linear'."
            )

    def metadata(self) -> dict[str, str]:
        return {
            "detail_lora_full_max_sigma": str(self.full_max_sigma),
            "detail_lora_zero_min_sigma": str(self.zero_min_sigma),
            "detail_lora_gate_type": self.gate_type,
        }


def sigma_gate_value(
    sigma: float | torch.Tensor,
    config: SigmaGateConfig,
) -> float | torch.Tensor:
    """Return a gate that is one at low sigma and zero at high sigma."""

    is_tensor = isinstance(sigma, torch.Tensor)
    sigma_tensor = torch.as_tensor(sigma)
    working_sigma = sigma_tensor.float()
    denominator = config.zero_min_sigma - config.full_max_sigma
    transition = (
        (working_sigma - config.full_max_sigma) / denominator
    ).clamp(0.0, 1.0)
    if config.gate_type == "cosine":
        gate = 0.5 * (1.0 + torch.cos(math.pi * transition))
    else:
        gate = 1.0 - transition
    gate = torch.where(
        working_sigma <= config.full_max_sigma,
        torch.ones_like(gate),
        gate,
    )
    gate = torch.where(
        working_sigma >= config.zero_min_sigma,
        torch.zeros_like(gate),
        gate,
    )
    if is_tensor:
        return gate.to(device=sigma_tensor.device, dtype=working_sigma.dtype)
    return float(gate.item())


def scalar_sigma_gate_from_batch(
    sigmas: torch.Tensor,
    config: SigmaGateConfig,
    tolerance: float = 1e-6,
) -> float:
    """Resolve one rank-local gate and reject mixed-sigma micro-batches."""

    flattened = sigmas.detach().float().reshape(sigmas.shape[0], -1)[:, 0]
    if flattened.numel() == 0:
        raise ValueError("Cannot compute a detail gate from an empty sigma tensor.")
    sigma_min = float(flattened.min().item())
    sigma_max = float(flattened.max().item())
    if sigma_max - sigma_min > tolerance:
        raise ValueError(
            "Dynamic scalar LoRA gating requires one sigma per rank-local "
            f"micro-batch, got range [{sigma_min:.6g}, {sigma_max:.6g}]."
        )
    return float(sigma_gate_value(sigma_min, config))


def scheduler_sigma_at_step(scheduler: Any, step_index: int) -> float:
    """Read the sigma used by a scheduler at one denoising step."""

    sigmas = getattr(scheduler, "sigmas", None)
    if sigmas is None:
        raise ValueError(
            f"Scheduler {scheduler.__class__.__name__} does not expose sigmas; "
            "dynamic detail LoRA gating cannot be applied safely."
        )
    sigma_tensor = torch.as_tensor(sigmas).flatten()
    if not 0 <= step_index < sigma_tensor.numel():
        raise IndexError(
            f"Scheduler sigma index {step_index} is outside [0, {sigma_tensor.numel()})."
        )
    return float(sigma_tensor[step_index].detach().float().item())


def reconstruct_clean_latents(
    noisy_latents: torch.Tensor,
    predicted_velocity: torch.Tensor,
    sigmas: torch.Tensor,
) -> torch.Tensor:
    """Recover x0 for x_sigma = x0 + sigma * velocity."""

    return noisy_latents.float() - sigmas.float() * predicted_velocity.float()


def low_sigma_flow_loss_weights(
    sigmas: torch.Tensor,
    low_sigma_max: float,
    low_sigma_weight: float,
) -> torch.Tensor:
    """Return one flow-loss weight per sample based on its scalar sigma."""

    if not 0.0 < low_sigma_max <= 1.0:
        raise ValueError("low_sigma_max must be in (0, 1].")
    if low_sigma_weight <= 0.0:
        raise ValueError("low_sigma_weight must be positive.")
    if sigmas.ndim == 0 or sigmas.shape[0] == 0:
        raise ValueError("sigmas must contain a non-empty batch dimension.")

    sample_sigmas = sigmas.detach().float().reshape(sigmas.shape[0], -1)[:, 0]
    return torch.where(
        sample_sigmas <= low_sigma_max,
        torch.full_like(sample_sigmas, low_sigma_weight),
        torch.ones_like(sample_sigmas),
    )


def spatial_gradient_l1_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Compare first-order horizontal and vertical latent gradients."""

    prediction = prediction.float()
    target = target.float()
    pred_dx = prediction[..., 1:] - prediction[..., :-1]
    target_dx = target[..., 1:] - target[..., :-1]
    pred_dy = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    return 0.5 * (
        F.l1_loss(pred_dx, target_dx, reduction="mean")
        + F.l1_loss(pred_dy, target_dy, reduction="mean")
    )


def _spatial_laplacian(value: torch.Tensor) -> torch.Tensor:
    batch, channels, frames, height, width = value.shape
    flattened = value.permute(0, 2, 1, 3, 4).reshape(
        batch * frames,
        channels,
        height,
        width,
    )
    padded = F.pad(flattened, (1, 1, 1, 1), mode="replicate")
    laplacian = (
        padded[..., 1:-1, 2:]
        + padded[..., 1:-1, :-2]
        + padded[..., 2:, 1:-1]
        + padded[..., :-2, 1:-1]
        - 4.0 * flattened
    )
    return laplacian.reshape(batch, frames, channels, height, width).permute(
        0,
        2,
        1,
        3,
        4,
    )


def spatial_laplacian_l1_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Compare second-order spatial latent responses."""

    return F.l1_loss(
        _spatial_laplacian(prediction.float()),
        _spatial_laplacian(target.float()),
        reduction="mean",
    )
