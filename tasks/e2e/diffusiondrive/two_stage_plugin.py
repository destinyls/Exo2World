"""Scoped map-free and proportional temporal sampling contracts."""
import hashlib
import json
from pathlib import Path

import numpy as np
import projects.mmdet3d_plugin.datasets.builder as dataset_builder
import torch
from mmcv.runner import HOOKS, Hook, get_dist_info
from projects.mmdet3d_plugin.datasets.samplers import GroupInBatchSampler
from torch_compat import install as install_torch_compat

install_torch_compat()


class ProportionalSequenceSampler(GroupInBatchSampler):
    """Random sequence permutations, no fixed domain slots or frame shuffling.

    Each selected group is consumed completely. Uniform group traversal therefore
    yields sample-count-proportional exposure over complete permutations.
    """

    def __init__(self, dataset, *args, **kwargs):
        super().__init__(dataset, *args, **kwargs)
        self.domains = np.asarray([row["benchmark_domain"] for row in dataset.data_infos])
        for indices in self.group_idx_to_sample_idxs.values():
            if not indices or len(set(self.domains[indices])) != 1:
                raise ValueError("Temporal groups must be nonempty and domain-pure")
        if self.skip_prob or self.sequence_flip_prob:
            raise ValueError("Proportional chronological sampling cannot skip or reverse frames")

    def _state_contract(self):
        result = super()._state_contract()
        result.update(mixture="pooled_random_group_permutations",
                      benchmark_domain_hash=hashlib.sha256(self.domains.tobytes()).hexdigest())
        return result


# Imported after the legacy plugin; this affects only this new runtime/process.
dataset_builder.GroupInBatchSampler = ProportionalSequenceSampler


@HOOKS.register_module()
class DiffusionDriveTwoStageContractHook(Hook):
    def __init__(self, stage, stage1_checkpoint=None):
        self.stage, self.stage1_checkpoint = stage, stage1_checkpoint

    def before_run(self, runner):
        model = runner.model.module if hasattr(runner.model, "module") else runner.model
        if hasattr(model.head, "map_head"):
            raise ValueError("Unexpected map head")
        transfer = None
        if self.stage == 2:
            planner = model.head.motion_plan_head
            if type(planner).__name__ != "V13MotionPlanningHead" or not planner.map_free:
                raise ValueError("Not the approved DiffusionDrive map-free planner")
            parent = torch.load(self.stage1_checkpoint, map_location="cpu", weights_only=False)["state_dict"]
            current = model.state_dict()
            if set(parent) - set(current):
                raise ValueError("Unexpected Stage1 checkpoint keys")
            missing = set(current) - set(parent)
            if any(not name.startswith("head.motion_plan_head.") for name in missing):
                raise ValueError("Stage1 did not initialize every shared model parameter")
            # On resume the model legitimately differs from its Stage1 parent.
            if runner.iter == 0:
                for name, tensor in parent.items():
                    value = current[name].detach().cpu()
                    if value.shape != tensor.shape or not torch.equal(value, tensor.to(value.dtype)):
                        raise ValueError(f"Stage1 transfer mismatch: {name}")
            transfer = dict(parent=self.stage1_checkpoint, shared_keys=len(parent),
                            new_planning_keys=len(missing), checked_initial_values=runner.iter == 0)
        rank, world = get_dist_info()
        receipt = dict(status="passed", model="DiffusionDrive map-free", stage=self.stage,
                       rank=rank, world_size=world, transfer=transfer,
                       sampler="pooled_random_group_permutations")
        (Path(runner.work_dir) / f"two_stage_contract_rank_{rank}.json").write_text(json.dumps(receipt, indent=2))

    def after_train_iter(self, runner):
        loss = runner.outputs.get("loss")
        if loss is not None and not torch.isfinite(loss.detach()).all():
            raise FloatingPointError("Non-finite training loss")
