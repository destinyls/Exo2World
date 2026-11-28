"""Experiment-local pipeline and sampler; never changes the installed DD code."""
import hashlib
import itertools

import numpy as np
import torch
from mmdet.datasets.builder import PIPELINES

import projects.mmdet3d_plugin.datasets.builder as dataset_builder
from projects.mmdet3d_plugin.datasets.samplers import GroupInBatchSampler


@PIPELINES.register_module()
class CanonicalizeNativeLidarPoints:
    """Apply the same +90 degree basis change as the benchmark info converter."""

    def __call__(self, results):
        points = results["points"]
        values = points if isinstance(points, np.ndarray) else points.tensor
        xy = values[:, :2].copy() if isinstance(values, np.ndarray) else values[:, :2].clone()
        values[:, 0], values[:, 1] = -xy[:, 1], xy[:, 0]
        return results


class DomainBalancedSequenceSampler(GroupInBatchSampler):
    """Half of global batch slots per domain, chronological within every slot."""

    def __init__(self, dataset, *args, **kwargs):
        self.domains = np.asarray([row["benchmark_domain"] for row in dataset.data_infos])
        self.mixed = len(set(self.domains)) > 1
        super().__init__(dataset, *args, **kwargs)
        if self.mixed and self.global_batch_size % 2:
            raise ValueError("Equal mixture requires an even global batch size")
        for group, indices in self.group_idx_to_sample_idxs.items():
            if len(set(self.domains[indices])) != 1:
                raise ValueError(f"A temporal group crosses domains: {group}")

    def _group_indices_per_global_sample_idx(self, global_sample_idx):
        if not self.mixed:
            yield from super()._group_indices_per_global_sample_idx(global_sample_idx)
            return
        domain = "gt" if global_sample_idx % 2 == 0 else "virtual"
        groups = [g for g, indices in self.group_idx_to_sample_idxs.items()
                  if self.domains[indices[0]] == domain]
        if len(groups) < self.global_batch_size // 2:
            raise ValueError(f"Too few independent {domain} sequence groups")

        def shuffled():
            generator = torch.Generator().manual_seed(self.seed + (100003 if domain == "virtual" else 0))
            while True:
                for index in torch.randperm(len(groups), generator=generator).tolist():
                    yield groups[index]

        yield from itertools.islice(shuffled(), global_sample_idx // 2, None, self.global_batch_size // 2)

    def _state_contract(self):
        contract = super()._state_contract()
        contract["benchmark_domain_hash"] = hashlib.sha256(self.domains.tobytes()).hexdigest()
        contract["mixture"] = "exact_1_to_1_per_global_batch" if self.mixed else "gt_only"
        return contract


dataset_builder.GroupInBatchSampler = DomainBalancedSequenceSampler
