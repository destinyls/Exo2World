"""Discrete timestep samplers used by Wan control training."""

import math
import os
from typing import Dict, Optional, Sequence, Tuple

import torch


class DiscreteSampling:
    def __init__(
        self,
        num_idx: int,
        uniform_sampling: bool = False,
        start_num_idx: int = 0,
        sp_size: int = 1,
    ) -> None:
        self.num_idx = num_idx
        self.start_num_idx = start_num_idx
        self.uniform_sampling = uniform_sampling
        self.is_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        self.debug = os.environ.get("DISCRETE_SAMPLER_DEBUG", "0") == "1"

        if self.is_distributed and self.uniform_sampling:
            world_size = torch.distributed.get_world_size()
            self.rank = torch.distributed.get_rank()

            i = 1
            while True:
                if world_size % i != 0 or num_idx % (world_size // i) != 0:
                    i += 1
                else: 
                    if i >= sp_size:
                        self.group_num = world_size // i
                    elif sp_size > world_size:
                        self.group_num = 1
                    else:
                        self.group_num = world_size // sp_size
                    break
            assert self.group_num > 0 
            assert world_size % self.group_num == 0 
            # the number of rank in one group 
            self.group_width = world_size // self.group_num  
            self.sigma_interval = self.num_idx // self.group_num
            if self.debug:
                print('rank=%d world_size=%d group_num=%d group_width=%d sigma_interval=%s' % (
                      self.rank, world_size, self.group_num,
                      self.group_width, self.sigma_interval))
        
    def __call__(
        self,
        n_samples: int,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if self.is_distributed and self.uniform_sampling: 
            group_index = self.rank // self.group_width
            idx = torch.randint(
                    self.start_num_idx + group_index * self.sigma_interval,
                    self.start_num_idx + (group_index + 1) * self.sigma_interval,
                    (n_samples,), 
                    generator=generator, device=device,
                )
            if self.debug:
                print('proc[%d] idx=%s' % (self.rank, idx))
        else:   
            idx = torch.randint(
                    self.start_num_idx, self.start_num_idx + self.num_idx, (n_samples,), 
                    generator=generator, device=device,
                )
        return idx


class StratifiedSigmaSampling:
    """Sample scheduler indices from low, middle, and high sigma strata.

    In distributed training each micro-step assigns a fixed number of ranks to
    every stratum, then rotates the rank-to-stratum mapping. This gives an exact
    global ratio when the world size is compatible with the requested ratios
    and avoids permanently coupling one rank to one noise range.
    """

    STRATUM_NAMES: Tuple[str, ...] = ("low", "mid", "high")

    def __init__(
        self,
        sigmas: torch.Tensor,
        num_idx: int,
        start_num_idx: int = 0,
        ratios: Sequence[float] = (0.5, 0.25, 0.25),
        low_sigma_max: float = 0.3,
        mid_sigma_max: float = 0.7,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
    ) -> None:
        if num_idx <= 0:
            raise ValueError("num_idx must be positive.")
        if start_num_idx < 0:
            raise ValueError("start_num_idx must be non-negative.")
        if len(ratios) != len(self.STRATUM_NAMES):
            raise ValueError(f"Expected three sigma ratios, got {ratios}.")
        if any(ratio < 0 for ratio in ratios) or sum(ratios) <= 0:
            raise ValueError(f"Sigma ratios must be non-negative with a positive sum, got {ratios}.")
        if not 0.0 < low_sigma_max < mid_sigma_max:
            raise ValueError(
                "Sigma thresholds must satisfy 0 < low_sigma_max < mid_sigma_max."
            )

        flat_sigmas = torch.as_tensor(sigmas, dtype=torch.float32).flatten().cpu()
        end_num_idx = start_num_idx + num_idx
        if end_num_idx > flat_sigmas.numel():
            raise ValueError(
                f"Requested scheduler indices [{start_num_idx}, {end_num_idx}) "
                f"but only {flat_sigmas.numel()} sigmas are available."
            )

        valid_indices = torch.arange(start_num_idx, end_num_idx, dtype=torch.long)
        valid_sigmas = flat_sigmas[valid_indices]
        masks = (
            valid_sigmas <= low_sigma_max,
            (valid_sigmas > low_sigma_max) & (valid_sigmas <= mid_sigma_max),
            valid_sigmas > mid_sigma_max,
        )
        self.indices_by_stratum = tuple(valid_indices[mask] for mask in masks)
        empty_strata = [
            name
            for name, indices in zip(self.STRATUM_NAMES, self.indices_by_stratum)
            if indices.numel() == 0
        ]
        if empty_strata:
            raise ValueError(
                f"Sigma thresholds produced empty strata: {empty_strata}. "
                f"Observed sigma range is [{valid_sigmas.min().item():.6g}, "
                f"{valid_sigmas.max().item():.6g}]."
            )

        ratio_total = float(sum(ratios))
        self.ratios = tuple(float(ratio) / ratio_total for ratio in ratios)
        self.low_sigma_max = float(low_sigma_max)
        self.mid_sigma_max = float(mid_sigma_max)
        self.rank, self.world_size = self._resolve_distributed_context(rank, world_size)
        self.rank_counts = self._allocate_rank_counts(self.world_size, self.ratios)
        self.call_index = 0

    @staticmethod
    def _resolve_distributed_context(
        rank: Optional[int],
        world_size: Optional[int],
    ) -> Tuple[int, int]:
        is_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        resolved_rank = torch.distributed.get_rank() if rank is None and is_distributed else (rank or 0)
        resolved_world_size = (
            torch.distributed.get_world_size()
            if world_size is None and is_distributed
            else (world_size or 1)
        )
        if resolved_world_size <= 0:
            raise ValueError("world_size must be positive.")
        if not 0 <= resolved_rank < resolved_world_size:
            raise ValueError(
                f"rank must be in [0, world_size), got rank={resolved_rank}, "
                f"world_size={resolved_world_size}."
            )
        return int(resolved_rank), int(resolved_world_size)

    @staticmethod
    def _allocate_rank_counts(
        world_size: int,
        ratios: Sequence[float],
    ) -> Tuple[int, ...]:
        raw_counts = [world_size * ratio for ratio in ratios]
        counts = [int(value) for value in raw_counts]
        remaining = world_size - sum(counts)
        fractional_order = sorted(
            range(len(ratios)),
            key=lambda index: (raw_counts[index] - counts[index], ratios[index]),
            reverse=True,
        )
        for index in fractional_order[:remaining]:
            counts[index] += 1
        return tuple(counts)

    def _stratum_for_call(
        self,
        generator: Optional[torch.Generator],
        device: Optional[torch.device],
    ) -> int:
        if self.world_size == 1:
            ratio_tensor = torch.tensor(self.ratios, dtype=torch.float32, device=device)
            return int(
                torch.multinomial(
                    ratio_tensor,
                    num_samples=1,
                    replacement=True,
                    generator=generator,
                ).item()
            )

        slot = (self.rank + self.call_index) % self.world_size
        cumulative = 0
        for index, count in enumerate(self.rank_counts):
            cumulative += count
            if slot < cumulative:
                return index
        return len(self.rank_counts) - 1

    def __call__(
        self,
        n_samples: int,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if n_samples <= 0:
            raise ValueError("n_samples must be positive.")
        stratum_index = self._stratum_for_call(generator=generator, device=device)
        candidate_indices = self.indices_by_stratum[stratum_index]
        sampled_positions = torch.randint(
            0,
            candidate_indices.numel(),
            (n_samples,),
            generator=generator,
            device=device,
        )
        sampled_indices = candidate_indices.to(device=device)[sampled_positions]
        self.call_index += 1
        return sampled_indices

    def describe(self) -> Dict[str, object]:
        return {
            "ratios": dict(zip(self.STRATUM_NAMES, self.ratios)),
            "rank_counts": dict(zip(self.STRATUM_NAMES, self.rank_counts)),
            "index_counts": {
                name: int(indices.numel())
                for name, indices in zip(self.STRATUM_NAMES, self.indices_by_stratum)
            },
            "low_sigma_max": self.low_sigma_max,
            "mid_sigma_max": self.mid_sigma_max,
            "rank": self.rank,
            "world_size": self.world_size,
        }


class LowSigmaMixtureSampling:
    """Mix focused low-sigma samples with the original uniform schedule.

    Distributed ranks use a deterministic rotating assignment. Across a
    sufficiently long sequence of calls, the component ratio converges exactly
    to ``low_sigma_ratio`` without permanently binding one rank to low noise.
    """

    def __init__(
        self,
        sigmas: torch.Tensor,
        num_idx: int,
        start_num_idx: int = 0,
        low_sigma_ratio: float = 0.7,
        low_sigma_max: float = 0.3,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
    ) -> None:
        if num_idx <= 0:
            raise ValueError("num_idx must be positive.")
        if start_num_idx < 0:
            raise ValueError("start_num_idx must be non-negative.")
        if not 0.0 <= low_sigma_ratio <= 1.0:
            raise ValueError("low_sigma_ratio must be in [0, 1].")
        if not 0.0 < low_sigma_max <= 1.0:
            raise ValueError("low_sigma_max must be in (0, 1].")

        flat_sigmas = torch.as_tensor(sigmas, dtype=torch.float32).flatten().cpu()
        end_num_idx = start_num_idx + num_idx
        if end_num_idx > flat_sigmas.numel():
            raise ValueError(
                f"Requested scheduler indices [{start_num_idx}, {end_num_idx}) "
                f"but only {flat_sigmas.numel()} sigmas are available."
            )

        self.all_indices = torch.arange(start_num_idx, end_num_idx, dtype=torch.long)
        valid_sigmas = flat_sigmas[self.all_indices]
        self.low_indices = self.all_indices[valid_sigmas <= low_sigma_max]
        if self.low_indices.numel() == 0:
            raise ValueError(
                f"No scheduler indices satisfy sigma <= {low_sigma_max}. "
                f"Observed range is [{valid_sigmas.min().item():.6g}, "
                f"{valid_sigmas.max().item():.6g}]."
            )

        self.low_sigma_ratio = float(low_sigma_ratio)
        self.low_sigma_max = float(low_sigma_max)
        self.rank, self.world_size = StratifiedSigmaSampling._resolve_distributed_context(
            rank,
            world_size,
        )
        self.call_index = 0
        self.last_component = "uninitialized"

    def _use_low_component(
        self,
        generator: Optional[torch.Generator],
        device: Optional[torch.device],
    ) -> bool:
        if self.world_size == 1:
            draw = torch.rand((), generator=generator, device=device)
            return bool(draw.item() < self.low_sigma_ratio)

        rotated_slot = (self.rank + self.call_index) % self.world_size
        position = self.call_index * self.world_size + rotated_slot
        before = math.floor(position * self.low_sigma_ratio + 1e-12)
        after = math.floor((position + 1) * self.low_sigma_ratio + 1e-12)
        return after > before

    def __call__(
        self,
        n_samples: int,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if n_samples <= 0:
            raise ValueError("n_samples must be positive.")
        use_low = self._use_low_component(generator=generator, device=device)
        candidates = self.low_indices if use_low else self.all_indices
        sampled_positions = torch.randint(
            0,
            candidates.numel(),
            (n_samples,),
            generator=generator,
            device=device,
        )
        sampled_indices = candidates.to(device=device)[sampled_positions]
        self.last_component = "low" if use_low else "original"
        self.call_index += 1
        return sampled_indices

    def describe(self) -> Dict[str, object]:
        return {
            "low_sigma_ratio": self.low_sigma_ratio,
            "low_sigma_max": self.low_sigma_max,
            "low_index_count": int(self.low_indices.numel()),
            "original_index_count": int(self.all_indices.numel()),
            "rank": self.rank,
            "world_size": self.world_size,
        }
