"""Explicit height-family recipe for GT-only and balanced Mixed training."""

import math
from contextlib import contextmanager

import torch

RECIPE = "mixed100k_v1"
PREDICTION_REPAIR = dict(version="positive-dimension-underflow-v1", zero_floor="fp32_tiny",
                         keep_all_predictions=True, training_changed=False)


def recipe(model, stage, budget):
    plus = model == "bevheight_plus"
    if model not in ("bevheight_plus", "bevheight") or budget != (50000 if plus else 100000):
        raise ValueError("Height recipe requires 50K per ++ stage or 100K BEVHeight")
    if plus and stage not in ("depth", "fusion"):
        raise ValueError("Invalid height stage")
    return dict(name=RECIPE, stage=stage if plus else "height", budget=budget, total_budget=100000,
                base_lr=5e-5 if plus else 2.5e-5, weight_decay=.01 if plus else 1e-7,
                warmup_steps=500, warmup_ratio=.001, cosine_floor=.001, gradient_clip=5.,
                temporal_start_update=10000 if plus else None, ema=plus,
                ema_decay=.9999 if plus else None, ema_ramp=2000 if plus else None,
                parent_weights="final_depth_ema" if plus and stage == "fusion" else "ImageNet_R50",
                validation_weights="ema" if plus else "model", seed_policy="stage-local seed0",
                stage_transition="new optimizer/scheduler/EMA; allowlisted parameter transfer")


def lr_factor(update, config):
    if not 0 <= update < config["budget"]:
        raise ValueError("Update outside height schedule")
    warmup = min(update / config["warmup_steps"], 1.)
    warmup = config["warmup_ratio"] + (1 - config["warmup_ratio"]) * warmup
    return warmup * (config["cosine_floor"] + (1 - config["cosine_floor"]) *
                     (1 + math.cos(math.pi * update / config["budget"])) / 2)


def qualification_covers_arm(qualified, arm):
    return bool(qualified.get("mixed_validation") or
                (arm == "gt_only" and qualified.get("arm") == "gt_only"))


def qualification_comparison(protocol):
    # The real fusion parent is produced later; its full protocol is checked separately.
    omit = {"qualification", "arm", "mixed", "height_parent_sha256"}
    return {k: v for k, v in protocol.items() if k not in omit}


def validate_parent(saved, protocol, *, smoke):
    parent = saved["protocol"]
    for key in ("model", "mixed", "seed", "world_size", "infos_sha256", "pretrained_sha256",
                "image_geometry"):
        if parent.get(key) != protocol.get(key):
            raise ValueError(f"Depth/fusion protocol mismatch: {key}")
    selection = protocol.get("height_parent_selection")
    if selection:
        validate_selected_parent(saved, protocol, selection)
    elif parent.get("code_sha256") != protocol.get("code_sha256"):
        raise ValueError("Depth/fusion protocol mismatch: code_sha256")
    expected = recipe("bevheight_plus", "depth", 50000)
    if parent.get("height_training") != expected or parent.get("height_stage") != "depth":
        raise ValueError("Parent must use the approved depth recipe")
    if not selection and (parent.get("qualification") != smoke or (not smoke and saved["step"] != 50000)):
        raise ValueError("Formal fusion requires the final formal depth checkpoint, not smoke weights")
    state = saved.get("height_training", {})
    if state.get("updates") != saved["step"] or not state.get("ema"):
        raise ValueError("Missing completed parent EMA state")


def validate_selected_parent(saved, protocol, selection):
    """Bind early transfer to a complete validation winner and reviewed source changes."""
    if (selection.get("policy") != "best_completed_validation_ema_v1"
            or selection.get("test_used_for_selection") is not False
            or saved["protocol"].get("qualification") is not False
            or protocol.get("height_stage") != "fusion"):
        raise ValueError("Invalid validation-selected depth parent")
    candidates = selection.get("validation_candidates", [])
    if not candidates or len({p["step"] for p in candidates}) != len(candidates):
        raise ValueError("Missing or duplicate validation candidates")
    for point in candidates:
        if (not math.isfinite(point["mAP_10class"]) or not 0 <= point["mAP_10class"] <= 1
                or point["samples"] != 1620 or point["world_size"] != protocol["world_size"]
                or not 0 < point["step"] <= 50000 or point["step"] % 2000):
            raise ValueError("Incomplete depth validation candidate")
    best = max(candidates, key=lambda p: (p["mAP_10class"], -p["step"]))
    if (selection.get("selected") != best or saved["step"] != best["step"]
            or protocol.get("height_parent_sha256") != best["checkpoint_sha256"]):
        raise ValueError("Depth parent is not the recorded validation winner")
    before, after = saved["protocol"]["code_sha256"], protocol["code_sha256"]
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    allowed = {"common/benchmark.py", "bevheight_plus/training.py"}
    if protocol.get("height_prediction_repair") == PREDICTION_REPAIR:
        allowed.add("bevheight_plus/model.py")
    recorded = selection.get("source_changes", {})
    if (before.keys() != after.keys() or not changed <= allowed or set(recorded) != changed
            or any(recorded[k] != {"before": before[k], "after": after[k]} for k in changed)):
        raise ValueError("Unapproved source change across selected depth transfer")


def validate_prediction_continuation(state, parent, output, protocol, transition):
    """Authorize only the qualified zero-size decode repair from an intact full state."""
    import json
    from pathlib import Path

    from ..common.prepare import digest

    parent, output = Path(parent).resolve(), Path(output).resolve()
    old = state["protocol"]
    if (transition.get("schema") != "height-prediction-continuation-v1"
            or protocol.get("model") != "bevheight_plus" or protocol.get("height_stage") != "fusion"
            or protocol.get("height_prediction_repair") != PREDICTION_REPAIR):
        raise ValueError("Wrong height prediction continuation")
    if (Path(transition["parent_checkpoint"]).resolve() != parent
            or Path(transition["output"]).resolve() != output
            or output == parent.parent or parent.parent in output.parents or output in parent.parents):
        raise ValueError("Continuation must preserve its parent in a separate run")
    omit = {"code_sha256", "height_prediction_repair", "height_parent_selection"}
    if {k: v for k, v in old.items() if k not in omit} != {k: v for k, v in protocol.items() if k not in omit}:
        raise ValueError("Training/data/schedule protocol changed")
    selections = [{k: v for k, v in p["height_parent_selection"].items() if k != "source_changes"}
                  for p in (old, protocol)]
    if selections[0] != selections[1]:
        raise ValueError("Depth parent selection changed")
    before, after = old["code_sha256"], protocol["code_sha256"]
    changes = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    if (before != transition["parent_code_sha256"] or after != transition["qualified_code_sha256"]
            or before.keys() != after.keys()
            or not changes <= {"common/benchmark.py", "bevheight_plus/training.py", "bevheight_plus/model.py"}):
        raise ValueError("Unrelated or unrecorded source changes")
    receipt = json.loads((parent / "manifest.json").read_text())
    if (receipt["status"] != "complete" or receipt["world_size"] != protocol["world_size"]
            or receipt["world_size"] != 8 or receipt["step"] != state["step"]
            or state["step"] != transition["step"]
            or any(not (parent / f"rank_{r}.pth").stat().st_size for r in range(8))
            or digest(parent / "full_state.pth") != receipt["full_state_sha256"]
            or receipt["full_state_sha256"] != transition["parent_sha256"]):
        raise ValueError("Incomplete or changed parent checkpoint")
    evidence_path = Path(transition["validation_receipt"])
    if digest(evidence_path) != transition["validation_receipt_sha256"]:
        raise ValueError("Validation receipt changed")
    evidence = json.loads(evidence_path.read_text())
    if (evidence["status"] != "complete" or evidence["test_used"] is not False
            or evidence["parent_sha256"] != transition["parent_sha256"]
            or evidence["code_sha256"] != after or evidence["samples"] != 1620
            or evidence["world_size"] != 8 or evidence["returncode"] != 0
            or evidence["missing"] != 0 or evidence["duplicates"] != 0
            or not evidence["predictions_preserved"] or not evidence["only_zero_sizes_changed"]
            or not evidence["resumed_eight_rank_qualification"]):
        raise ValueError("Prediction repair has not passed full validation and restore qualification")


class HeightTraining:
    def __init__(self, model, optimizer, config):
        self.model, self.config, self.updates = model, config, 0
        for group in optimizer.param_groups:
            group.update(lr=config["base_lr"], weight_decay=config["weight_decay"])
        self.ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if config["ema"] else None
        self.before_update(0)

    def before_update(self, update):
        start = self.config["temporal_start_update"]
        if start is not None:
            self.model.detector.with_prev = update >= start

    @torch.no_grad()
    def after_update(self, step):
        if step != self.updates + 1:
            raise ValueError("Height update/EMA sequence changed")
        self.updates = step
        if self.ema is not None:
            decay = self.config["ema_decay"] * (1 - math.exp(-step / self.config["ema_ramp"]))
            for name, value in self.model.state_dict().items():
                if value.is_floating_point():
                    self.ema[name].mul_(decay).add_(value.detach(), alpha=1 - decay)
                else:
                    self.ema[name].copy_(value)

    def state_dict(self):
        return dict(config=self.config, updates=self.updates, ema=self.ema)

    def rank_state(self):
        return {k: self.ema[k].detach().cpu().clone() for k, _ in self.model.named_buffers()} if self.ema else {}

    def load_state_dict(self, state, rank_buffers, step):
        if state["config"] != self.config or state["updates"] != step:
            raise ValueError("Height schedule/EMA checkpoint mismatch")
        if (state["ema"] is None) != (self.ema is None):
            raise ValueError("EMA presence changed")
        if self.ema is not None:
            if set(state["ema"]) != set(self.ema) or set(rank_buffers) != {k for k, _ in self.model.named_buffers()}:
                raise ValueError("Incomplete EMA state")
            with torch.no_grad():
                for k, target in self.ema.items():
                    target.copy_(rank_buffers.get(k, state["ema"][k]))
                    if not torch.equal(target.cpu(), rank_buffers.get(k, state["ema"][k]).cpu()):
                        raise ValueError("EMA restore verification failed")
        self.updates = step
        self.before_update(step)

    @contextmanager
    def evaluation(self):
        if self.ema is None:
            yield
            return
        original = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        try:
            self.model.load_state_dict(self.ema, strict=True)
            yield
        finally:
            self.model.load_state_dict(original, strict=True)


def checkpoint_weights(state):
    return state["height_training"]["ema"] if state["protocol"]["height_training"]["ema"] else state["model"]
