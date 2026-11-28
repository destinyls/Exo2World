"""Bounded real-DDP probes of the new recipe, without advancing its optimizer."""

import torch

from ..common.periodic_validation import preserve_training_state
from ..common.runner_data import adapter_for, to_device
from ..common.temporal import TemporalIndex


def probe_recipe(controller, wrapped, optimizer, infos, policy, rank, device, geometry):
    name = "bevheight_plus" if controller.config["ema"] else "bevheight"
    index = TemporalIndex(infos, "gt", "train", policy=policy, allow_targets=True)
    sample = next(index[i] for i in range(rank, len(index)) if all(index[i].valid_history))
    batch = to_device(adapter_for(name, policy, training=True, geometry=geometry).encode(
        sample, index.targets(sample)), device)
    model = controller.model
    values = []
    updates = (9999, 10000) if controller.config["ema"] else (0,)
    with preserve_training_state(model, device):
        model.train()
        for update in updates:
            controller.before_update(update)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model._parse_losses(wrapped(return_loss=True, **batch))
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite recipe boundary probe")
            values.append(dict(update=update, temporal_enabled=getattr(model.detector, "with_prev", None),
                               loss=float(loss), grad_norm=float(grad), branches=model.qualification_gradients()))
        optimizer.zero_grad(set_to_none=True)
    controller.before_update(controller.updates)
    return dict(status="complete", optimizer_advanced=False, updates=controller.updates, boundary=values)
