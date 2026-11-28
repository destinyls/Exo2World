"""Bounded same-state eight-rank replay; never changes a formal training run."""

import argparse
import contextlib
import copy
import datetime
import hashlib
import json
import logging
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils._python_dispatch import TorchDispatchMode

from tasks.occupancy_prediction.common.dataset import OccupancyDataset
from tasks.occupancy_prediction.common.distributed import broadcast_buffers
from tasks.occupancy_prediction.common.gradients import checked_clip_grad_norm
from tasks.occupancy_prediction.common.metrics import OccupancyMetrics
from tasks.occupancy_prediction.common.pipeline import ordered_prefetch
from tasks.occupancy_prediction.common.prepared_inputs import prepare_training_sample, training_kwargs
from tasks.occupancy_prediction.common.qualification import VAL_INDICES, merge_metrics, state_digest
from tasks.occupancy_prediction.common.runtime import build_adapter
from tasks.occupancy_prediction.tools.qualify_distributed import gather, restore_rng, rng_state, write


def compare_trees(expected, actual, rtol=2e-4, atol=1e-5):
    """Check every tensor element, reporting largest errors without dropping small values."""
    scalars, statistics = [], {}

    def visit(a, b, path):
        if torch.is_tensor(a) and torch.is_tensor(b):
            if a.shape != b.shape or a.dtype != b.dtype:
                scalars.append(path)
                return
            if not a.numel():
                return
            if not a.is_floating_point():
                if not torch.equal(a, b):
                    scalars.append(path)
                return
            delta = (a - b).abs()
            bad = ~torch.isfinite(a) | ~torch.isfinite(b) | (delta > atol + rtol * a.abs())
            group = statistics.setdefault(str(a.device), [])
            group.append((path, torch.stack((delta.max(), delta.norm(), a.norm(), bad.sum().to(a.dtype)))))
        elif isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            for k in a:
                visit(a[k], b[k], f"{path}/{k}")
        elif isinstance(a, (tuple, list)) and type(a) is type(b) and len(a) == len(b):
            for k, (x, y) in enumerate(zip(a, b)):
                visit(x, y, f"{path}/{k}")
        elif type(a) is not type(b) or a != b:
            scalars.append(path)

    visit(expected, actual, "")
    errors = []
    for group in statistics.values():
        rows = torch.stack([value for _, value in group]).detach().cpu().double().tolist()
        errors.extend(dict(path=name, max_absolute=row[0], relative_l2=row[1] / max(row[2], 1e-30),
                           failed_elements=int(row[3])) for (name, _), row in zip(group, rows))
    return dict(passed=not scalars and all(not x["failed_elements"] for x in errors),
                structural_mismatches=scalars, tensor_count=len(errors),
                failed_tensors=sum(x["failed_elements"] > 0 for x in errors),
                failed_elements=sum(x["failed_elements"] for x in errors),
                max_absolute=max((x["max_absolute"] for x in errors), default=0.),
                largest_failures=sorted((x for x in errors if x["failed_elements"]),
                                        key=lambda x: x["max_absolute"], reverse=True)[:5],
                largest=sorted(errors, key=lambda x: x["max_absolute"], reverse=True)[:5])


def layouts(value):
    if torch.is_tensor(value):
        return (str(value.dtype), tuple(value.shape), tuple(value.stride()))
    if isinstance(value, dict):
        return {k: layouts(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [layouts(v) for v in value]
    return type(value).__name__


def numerical_gate(ranks, variant):
    """Communication bookkeeping counts are diagnostics, not numerical comparisons."""
    if len(ranks) != 8 or {r["rank"] for r in ranks} != set(range(8)) or any(not r["rows"] for r in ranks):
        return False
    return all(rw["exact_native_kwargs"] and rw["variants"][variant]["exact_rng"]
               and all(rw["variants"][variant][k]["passed"]
                       for k in ("loss_parts", "gradients", "model", "optimizer"))
               for r in ranks for rw in r["rows"]) and all(
        r["rows"][-1]["variants"][variant]["changed_prediction_voxels"] == 0 for r in ranks)


class Operators(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls[str(func)] += 1
        return func(*args, **(kwargs or {}))


class NativeTraining(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, kwargs):
        return self.model.forward_train(**kwargs)


def update(ddp, model, optimizer, kwargs, trace=False, fused=None, attention=False, deform=False):
    optimizer.zero_grad(set_to_none=True)
    operators = Operators()
    from tasks.occupancy_prediction.common.deterministic_resampling import resampling_diagnosis
    from tasks.occupancy_prediction.common.ordered_attention import attention_value_diagnosis
    from tasks.occupancy_prediction.common.ordered_deform_conv import deform_input_diagnosis
    policy = contextlib.nullcontext() if fused is None else resampling_diagnosis(True, fused=fused)
    with (policy, attention_value_diagnosis(attention), deform_input_diagnosis(deform),
          operators if trace else contextlib.nullcontext()):
        native = ddp(kwargs)
        parts = {k: v.mean() if torch.is_tensor(v) else sum(x.mean() for x in v)
                 for k, v in native.items() if "loss" in k}
        loss = sum(parts.values())
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite native loss")
        loss.backward()
    gradients = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    norm = checked_clip_grad_norm(model.parameters())
    optimizer.step()
    torch.cuda.synchronize()
    return dict(parts={k: v.detach() for k, v in parts.items()}, gradients=gradients,
                loss=float(loss), grad_norm=float(norm), operators=dict(operators.calls),
                rng=state_digest(rng_state()))


def evaluate(adapter, dataset, rank):
    indices = VAL_INDICES[rank::8]
    expected = [dataset.index[i].current.frame_id for i in indices]
    metric = OccupancyMetrics(expected)
    predictions = {}
    broadcast_buffers(adapter.model)
    adapter.model.eval()
    with torch.no_grad():
        for i in indices:
            sensor, target = dataset.sensors(i), dataset.target(i)
            pred = np.asarray(adapter.predict(sensor))
            metric.update(sensor["frame_id"], pred, target)
            predictions[sensor["frame_id"]] = pred.copy()
    adapter.model.train()
    return dict(rank=rank, indices=list(indices), **metric.result()), predictions


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--model", choices=("occformer", "cotr", "opus"), required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--infos", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--deterministic-convolutions", action="store_true")
    parser.add_argument("--compare-fused", action="store_true")
    parser.add_argument("--compare-ordered-attention", action="store_true")
    parser.add_argument("--compare-ordered-dcn", action="store_true")
    parser.add_argument("--kernel-profile", choices=("installed", "stride", "stride-tree", "stride-tree-cf", "fixed-segments"), default="installed")
    parser.add_argument("--kernel-root", type=Path)
    args = parser.parse_args()
    from tasks.occupancy_prediction.common.kernel_diagnosis import kernel_candidate, reference_identity
    if args.kernel_profile != "installed" and not args.compare_fused:
        raise ValueError("Candidate comparison requires the isolated fused gate")
    if (args.kernel_profile == "stride") != (args.kernel_root is not None):
        raise ValueError("Stride diagnosis requires a frozen kernel root")
    if args.kernel_profile in {"stride", "stride-tree", "stride-tree-cf"} and args.model != "opus":
        raise ValueError("Stride candidate is restricted to the isolated OPUS experiment")
    if args.kernel_profile == "fixed-segments" and not args.compare_ordered_attention:
        raise ValueError("Fixed segments require the ordered-attention COTR gate")
    if args.compare_ordered_attention and (not args.compare_fused or args.model != "cotr"):
        raise ValueError("Attention comparison requires isolated fused COTR")
    if args.compare_ordered_dcn and (not args.compare_fused or args.model != "occformer"):
        raise ValueError("DCN comparison requires isolated fused OccFormer")
    if int(os.environ["WORLD_SIZE"]) != 8 or not 1 <= args.updates <= 8:
        raise ValueError("Only bounded eight-rank diagnosis is supported")
    rank, device = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if args.compare_fused:
        os.environ["TRITON_CACHE_DIR"] = f"/tmp/occupancy-triton/{args.model}/rank{rank}"
    torch.cuda.set_device(device)
    if args.deterministic_convolutions:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=10))
    try:
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=False)
        dist.barrier()
        logging.disable(logging.INFO)
        import cv2
        cv2.setNumThreads(0)
        os.environ["OCC_NATIVE_WORKDIR"] = str(args.output / "native")
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)
        adapter = build_adapter(args.model, args.upstream)
        model = adapter.model
        ddp = DistributedDataParallel(NativeTraining(model), device_ids=[device],
                                      broadcast_buffers=True, static_graph=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=.01)
        datasets = {d: OccupancyDataset(args.infos, d, "train", history=adapter.history,
                                       target_cache=args.cache) for d in ("gt", "virtual")}
        val = OccupancyDataset(args.infos, "gt", "val", history=adapter.history, target_cache=args.cache)
        random.seed(rank)
        np.random.seed(rank)
        torch.manual_seed(rank)
        torch.cuda.manual_seed(rank)
        plan = [("gt" if (rank + step) % 2 == 0 else "virtual", 40 + 81 * (step - 1) + rank)
                for step in range(1, args.updates + 3)]
        record = dict(rank=rank, model=args.model, world_size=8, rtol=2e-4, atol=1e-5,
                      kernel_profile=args.kernel_profile,
                      kernel_identity=reference_identity(args.kernel_root) if args.kernel_root else None,
                      data={k: ds.identity for k, ds in datasets.items()}, rows=[],
                      source_manifest_sha256=hashlib.sha256(
                          (Path(os.environ["OCC_CODE_ROOT"]) / "source_manifest.json").read_bytes()).hexdigest(),
                      deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                      cudnn_deterministic=torch.backends.cudnn.deterministic,
                      cudnn_benchmark=torch.backends.cudnn.benchmark)

        def load(item):
            domain, index = item
            sensor, target = datasets[domain].sensors(index), datasets[domain].target(index)
            return prepare_training_sample(adapter, sensor, target), target

        ddp.train()
        with ordered_prefetch(plan, load, workers=1, ahead=2) as inputs:
            for step, (sensor, target) in enumerate(inputs, 1):
                raw = {k: v for k, v in sensor.items() if k != "_prepared_training"}
                original = adapter.loss_inputs(raw, target, device)
                prepared = training_kwargs(adapter, sensor, target)
                if state_digest(original) != state_digest(prepared) or layouts(original) != layouts(prepared):
                    raise RuntimeError("Native input content/layout differs")
                del original, prepared
                if step <= 2:
                    update(ddp, model, optimizer, adapter.loss_inputs(raw, target, device),
                           fused=False if args.compare_fused else None)
                    continue
                before = copy.deepcopy(model.state_dict())
                before_optimizer = copy.deepcopy(optimizer.state_dict())
                before_rng = rng_state()
                row = dict(step=step, frame_id=sensor["frame_id"], exact_native_kwargs=True,
                           variants={})
                reference = None
                for variant in ("baseline", "baseline_replay", "prepared"):
                    model.load_state_dict(before, strict=True)
                    optimizer.load_state_dict(copy.deepcopy(before_optimizer))
                    restore_rng(before_rng)
                    kwargs = (training_kwargs(adapter, sensor, target) if variant == "prepared"
                              else adapter.loss_inputs(raw, target, device))
                    if state_digest(rng_state()) != state_digest(before_rng):
                        raise RuntimeError("Input preparation consumed RNG")
                    with kernel_candidate(args.kernel_profile if variant == "prepared" else "installed",
                                          args.kernel_root if variant == "prepared" else None):
                        result = update(ddp, model, optimizer, kwargs, trace=step == 3,
                                        fused=(variant == "prepared") if args.compare_fused else None,
                                        attention=args.compare_ordered_attention and variant == "prepared",
                                        deform=args.compare_ordered_dcn and variant == "prepared")
                    if variant == "baseline":
                        reference = result
                        after = copy.deepcopy(model.state_dict())
                        after_optimizer = copy.deepcopy(optimizer.state_dict())
                        after_rng = rng_state()
                        own = dict(loss=result["loss"], grad_norm=result["grad_norm"], operators=result["operators"])
                    else:
                        own = dict(loss=result["loss"], grad_norm=result["grad_norm"],
                                   loss_parts=compare_trees(reference["parts"], result["parts"]),
                                   gradients=compare_trees(reference["gradients"], result["gradients"]),
                                   model=compare_trees(after, model.state_dict()),
                                   optimizer=compare_trees(after_optimizer, optimizer.state_dict()),
                                   exact_rng=reference["rng"] == result["rng"],
                                   exact_operator_counts=reference["operators"] == result["operators"],
                                   operator_count_differences={k: [reference["operators"].get(k, 0), result["operators"].get(k, 0)]
                                       for k in reference["operators"].keys() | result["operators"].keys()
                                       if reference["operators"].get(k, 0) != result["operators"].get(k, 0)})
                    if step == args.updates + 2:
                        metrics, predictions = evaluate(adapter, val, rank)
                        own["evaluation"] = metrics
                        if variant == "baseline":
                            reference_predictions = predictions
                        else:
                            own["changed_prediction_voxels"] = sum(int((predictions[k] != v).sum())
                                                                    for k, v in reference_predictions.items())
                    row["variants"][variant] = own
                    del result, kwargs
                model.load_state_dict(after, strict=True)
                optimizer.load_state_dict(after_optimizer)
                restore_rng(after_rng)
                record["rows"].append(row)
                print(json.dumps(dict(rank=rank, step=step, comparisons={k: {n: v["passed"] for n, v in x.items()
                                   if isinstance(v, dict) and "passed" in v}
                                   for k, x in row["variants"].items()})), flush=True)
                del before, before_optimizer, after, after_optimizer, reference
        record["parameters_sha256"] = state_digest(dict(model.named_parameters()))
        ranks = gather(record)
        if len({r["parameters_sha256"] for r in ranks}) != 1:
            raise RuntimeError("Rank parameters diverged")
        if rank == 0:
            evaluations = {v: merge_metrics([val.index[i].current.frame_id for i in VAL_INDICES],
                           [r["rows"][-1]["variants"][v]["evaluation"] for r in ranks])
                           for v in ("baseline", "baseline_replay", "prepared")}
            checks = {v: numerical_gate(ranks, v) for v in ("baseline_replay", "prepared")}
            write(args.output / "receipt.json", dict(status="complete", model=args.model, ranks=ranks,
                  strict_same_state=checks, evaluation=evaluations,
                  trace_scope="ATen forward/backward including DDP reducer bookkeeping, not a native graph-equivalence gate",
                  scope="same-state bounded replay; not independent trajectory or full validation acceptance"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
