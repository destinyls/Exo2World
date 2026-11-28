"""Install the proven proportional sampler and verify native stage transfer."""
import json
import time
from pathlib import Path

import torch
from mmcv.runner import HOOKS, Hook
from two_stage_plugin import ProportionalSequenceSampler
import projects.mmdet3d_plugin.datasets.builder as builder

builder.GroupInBatchSampler = ProportionalSequenceSampler


@HOOKS.register_module()
class SparseFormalContractHook(Hook):
    def __init__(self, stage, stage1_checkpoint=None):
        self.stage = stage
        self.parent = stage1_checkpoint

    def before_run(self, runner):
        model = runner.model.module
        if hasattr(model.head, "map_head"):
            raise ValueError("Unexpected map head")
        if self.stage == 2:
            state = torch.load(self.parent, map_location="cpu", weights_only=False)["state_dict"]
            current = model.state_dict()
            if set(state) - set(current) or any(not k.startswith("head.motion_plan_head.")
                                               for k in set(current) - set(state)):
                raise ValueError("Stage1 does not cover all shared model parameters")
            if runner.iter == 0:
                for name, tensor in state.items():
                    value = current[name].detach().cpu()
                    if value.shape != tensor.shape or not torch.equal(value, tensor.to(value.dtype)):
                        raise ValueError(f"Stage1 transfer mismatch: {name}")
        self.started = time.time()

    def after_train_iter(self, runner):
        loss = runner.outputs.get("loss")
        if loss is not None and not torch.isfinite(loss.detach()).all():
            raise FloatingPointError("Non-finite training loss")
        step = runner.iter + 1
        if runner.rank == 0 and (step <= 3 or step % 10 == 0):
            record = dict(step=step, stage=self.stage, loss=float(loss.detach()), updated=time.time(),
                          sampler="pooled_random_group_permutations")
            path = Path(runner.work_dir) / "progress.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, allow_nan=False))
            tmp.replace(path)
