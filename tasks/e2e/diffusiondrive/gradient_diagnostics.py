"""Failure-only diagnostics; retain the existing non-finite-gradient stop."""

import json
import math
from pathlib import Path

import torch
from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class NonfiniteGradientDiagnosticHook(Hook):
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)

    def after_train_iter(self, runner):
        norms = runner.log_buffer.val_history.get("grad_norm", [])
        if not norms or math.isfinite(float(norms[-1])):
            return
        model = runner.model.module
        invalid_gradients, invalid_parameters = {}, []
        for name, parameter in model.named_parameters():
            if not bool(torch.isfinite(parameter.detach()).all()):
                invalid_parameters.append(name)
            gradient = parameter.grad
            if gradient is not None:
                count = int((~torch.isfinite(gradient.detach())).sum().item())
                if count:
                    invalid_gradients[name] = count
        scales = [hook.loss_scaler.state_dict() for hook in runner.hooks
                  if hasattr(hook, "loss_scaler")]
        loss = float(runner.outputs["loss"].detach().cpu())
        receipt = dict(completed_iter=runner.iter + 1, rank=runner.rank,
                       loss=str(loss), gradient_norm=str(float(norms[-1])),
                       nonfinite_gradient_elements=invalid_gradients,
                       nonfinite_parameters=invalid_parameters, amp_scalers=scales,
                       optimizer_or_gradient_modified=False,
                       existing_stop_guard_preserved=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"nonfinite_{runner.iter + 1:06d}_rank_{runner.rank}.json"
        path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        runner.logger.error("Non-finite gradient details: %s", path)
