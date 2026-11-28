"""Per-slot MomAD memory with explicit temporal checkpoint fields."""
import torch

FIELDS = ("batch_size", "last_planning_classification", "last_planning_prediction",
          "last_final_planning_prediction", "last_plan_query", "last_ego_cmd",
          "previous_sequence", "previous_timestamp")


def prepare_momentum(head, metas, mask, batch_size, device):
    rows = metas["img_metas"]
    sequences = [row["e2e_sequence"] for row in rows]
    timestamps = [float(row["timestamp"]) for row in rows]
    if len(rows) != batch_size:
        raise ValueError("Metadata does not match temporal batch slots")
    if head.batch_size != batch_size:
        head._reset_momentum_state(batch_size, device)
        head.previous_sequence = [None] * batch_size
        head.previous_timestamp = [None] * batch_size
    keep = torch.tensor([
        old == new and previous is not None and abs(now - previous - 0.5) < 0.02
        for old, new, previous, now in zip(head.previous_sequence, sequences,
                                         head.previous_timestamp, timestamps)
    ], device=device, dtype=torch.bool)
    if mask is None:
        keep.zero_()
    else:
        keep &= mask.to(device).bool()
    for key in FIELDS[1:6]:
        value = getattr(head, key).to(device).detach().clone()
        value[~keep] = 0
        setattr(head, key, value)
    head.previous_sequence = sequences
    head.previous_timestamp = timestamps
    return keep


def install_temporal_state():
    from projects.mmdet3d_plugin.apis import training_state
    original = training_state.temporal_targets
    if getattr(original, "momad_enabled", False):
        return

    def targets(model):
        result = original(model)
        for name, module in model.named_modules():
            if type(module).__name__ == "MotionPlanningHeadroboAD":
                result[name] = (module, FIELDS)
        return result
    targets.momad_enabled = True
    training_state.temporal_targets = targets
    from projects.mmdet3d_plugin.apis import full_state_runner
    full_state_runner.temporal_targets = targets
