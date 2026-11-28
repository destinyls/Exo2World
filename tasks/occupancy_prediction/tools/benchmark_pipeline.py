"""Bounded eight-device A/B input-pipeline measurement, never a formal trainer."""

import argparse
import copy
import datetime
import hashlib
import json
import logging
import os
import random
import runpy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from tasks.occupancy_prediction.common import dataset as dataset_module
from tasks.occupancy_prediction.common.dataset import OccupancyDataset
from tasks.occupancy_prediction.common.deterministic_resampling import resampling_diagnosis
from tasks.occupancy_prediction.common.gradients import checked_clip_grad_norm
from tasks.occupancy_prediction.common.pipeline import ordered_prefetch
from tasks.occupancy_prediction.common.prepared_inputs import prepare_training_sample, training_kwargs
from tasks.occupancy_prediction.common.qualification import state_digest
from tasks.occupancy_prediction.common.runtime import build_adapter
from tasks.occupancy_prediction.common.update_profile import profile_update
from tasks.occupancy_prediction.tools.qualify_distributed import TrainingModule, gather, rng_state, write


def legacy_clip(parameters):
    parameters = list(parameters)
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients or any(not torch.isfinite(g).all() for g in gradients):
        raise RuntimeError("Missing/non-finite gradients")
    norm = torch.nn.utils.clip_grad_norm_(parameters, 35.)
    if not torch.isfinite(norm) or norm <= 0:
        raise RuntimeError("Invalid gradient norm")
    return norm


def check_same_gradient_clipping(parameters):
    """Compare both implementations on exactly the same real backward gradients."""
    parameters = [p for p in parameters if p.grad is not None]
    originals = [p.grad.clone() for p in parameters]
    expected_norm = legacy_clip(parameters)
    expected = [p.grad.clone() for p in parameters]
    for p, original in zip(parameters, originals):
        p.grad.copy_(original)
    actual_norm = checked_clip_grad_norm(parameters)
    equal = torch.stack([torch.eq(p.grad, e).all() for p, e in zip(parameters, expected)]).all()
    if not equal or not torch.equal(actual_norm, expected_norm):
        raise RuntimeError("Gradient check optimization changed clipping")
    return actual_norm, dict(exact_norm=True, exact_clipped_gradients=True,
                             tensors=len(parameters), elements=sum(p.numel() for p in parameters))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--infos", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-grid", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--cached-update-checks", choices=("legacy", "norm"))
    parser.add_argument("--prepared-inputs", action="store_true")
    parser.add_argument("--deterministic-convolutions", action="store_true")
    parser.add_argument("--deterministic-resampling", action="store_true")
    parser.add_argument("--single-variant", choices=("baseline", "baseline_replay", "prepared"))
    parser.add_argument("--probe-backward", action="store_true")
    parser.add_argument("--time-resampling", action="store_true")
    parser.add_argument("--profile-update", action="store_true")
    parser.add_argument("--trace-matching-dot", action="store_true")
    parser.add_argument("--fused-resampling", action="store_true")
    parser.add_argument("--ordered-attention", action="store_true")
    parser.add_argument("--ordered-dcn", action="store_true")
    parser.add_argument("--kernel-profile", choices=("installed", "stride", "stride-tree", "stride-tree-cf", "fixed-segments"), default="installed")
    parser.add_argument("--kernel-root", type=Path)
    parser.add_argument("--trace-coordinate-reference", type=Path)
    parser.add_argument("--capture-state-steps", type=int, nargs="+", default=[])
    args = parser.parse_args()
    from tasks.occupancy_prediction.common.kernel_diagnosis import (
        cpu_tree,
        kernel_candidate,
        reference_identity,
    )
    if (args.kernel_profile != "installed" or args.trace_coordinate_reference or args.capture_state_steps) and (
            not args.fused_resampling or not args.single_variant):
        raise ValueError("Kernel/state diagnosis requires one isolated fused variant")
    if (args.kernel_profile == "stride") != (args.kernel_root is not None):
        raise ValueError("Stride diagnosis requires a frozen kernel root")
    if args.kernel_profile in {"stride", "stride-tree", "stride-tree-cf"} and args.model != "opus":
        raise ValueError("Stride candidate is restricted to the isolated OPUS experiment")
    if args.kernel_profile == "fixed-segments" and (args.model != "cotr" or not args.ordered_attention):
        raise ValueError("Fixed segments are restricted to isolated ordered-attention COTR")
    if args.trace_coordinate_reference and (args.model != "opus" or args.steps > 4):
        raise ValueError("Coordinate tracing is bounded to four OPUS updates")
    if any(s < 1 or s > args.steps for s in args.capture_state_steps):
        raise ValueError("State capture step is outside this bounded run")
    if len(args.capture_state_steps) > 4 or len(set(args.capture_state_steps)) != len(args.capture_state_steps):
        raise ValueError("At most four distinct state captures per rank")
    if args.ordered_attention and (args.model != "cotr" or not args.fused_resampling):
        raise ValueError("Ordered attention is only qualified as an isolated fused COTR diagnostic")
    if args.ordered_dcn and (args.model != "occformer" or not args.fused_resampling):
        raise ValueError("Ordered DCN requires isolated fused OccFormer diagnosis")
    if (args.probe_backward or args.time_resampling) and (not args.single_variant or args.steps > 4):
        raise ValueError("Operator diagnosis requires a single variant and at most four updates")
    if args.profile_update and (args.steps != 4 or not args.single_variant
                               or args.time_resampling or args.probe_backward
                               or args.capture_state_steps or args.trace_coordinate_reference
                               or args.trace_matching_dot):
        raise ValueError("Update profiling requires four isolated updates without other instrumentation")
    if args.trace_matching_dot and (args.model != "cotr" or args.steps > 4
                                   or not args.single_variant or not args.ordered_attention
                                   or not args.deterministic_resampling or not args.deterministic_convolutions
                                   or args.time_resampling or args.probe_backward
                                   or args.capture_state_steps):
        raise ValueError("Matching trace requires at most four isolated deterministic COTR updates")
    if args.cached_update_checks and args.prepared_inputs:
        raise ValueError("Benchmark one optimization at a time")
    if args.deterministic_convolutions and not args.prepared_inputs:
        raise ValueError("Convolution control requires a paired prepared-input benchmark")
    if args.deterministic_resampling and (not args.prepared_inputs or args.model not in {"occformer", "cotr", "opus"}):
        raise ValueError("Resampling control is restricted to the three isolated prepared-input benchmarks")
    if args.single_variant and not args.prepared_inputs:
        raise ValueError("Fresh-process variants require the paired prepared-input protocol")
    if args.deterministic_convolutions:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    limit = 32 if args.cached_update_checks or args.prepared_inputs else 16
    if not 0 < args.warmup < args.steps <= limit or int(os.environ["WORLD_SIZE"]) != 8:
        raise ValueError("Bounded qualification only: eight ranks, explicit warmup and update limit")
    rank, device = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if args.fused_resampling:
        os.environ["TRITON_CACHE_DIR"] = f"/tmp/occupancy-triton/{args.model}/rank{rank}"
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    events = [] if args.time_resampling else None
    policy = resampling_diagnosis(args.deterministic_resampling, events=events, fused=args.fused_resampling)
    resampling_counts = policy.__enter__()
    from tasks.occupancy_prediction.common.ordered_attention import attention_value_diagnosis
    attention_policy = attention_value_diagnosis(args.ordered_attention)
    attention_policy.__enter__()
    from tasks.occupancy_prediction.common.ordered_deform_conv import deform_input_diagnosis
    deform_policy = deform_input_diagnosis(args.ordered_dcn)
    deform_policy.__enter__()
    coordinate_trace = {}
    kernel_policy = kernel_candidate(args.kernel_profile, args.kernel_root,
                                     args.trace_coordinate_reference, coordinate_trace)
    kernel_entered = False
    matching_policy, matching_entered, matching_trace = None, False, {}
    try:
        kernel_policy.__enter__()
        kernel_entered = True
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
        from tasks.occupancy_prediction.common.matching_diagnosis import matching_assignment_diagnosis
        matching_policy = matching_assignment_diagnosis(
            adapter.model, args.trace_matching_dot, matching_trace,
            capture_failure=args.output / "matching_failure_rank0.pt" if rank == 0 else None)
        matching_policy.__enter__()
        matching_entered = True
        ddp = DistributedDataParallel(TrainingModule(adapter), device_ids=[device],
                                      broadcast_buffers=True, static_graph=True)
        initial = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
        datasets = {d: OccupancyDataset(args.infos, d, "train", history=adapter.history) for d in ("gt", "virtual")}
        fast_aggregate = dataset_module.aggregate_native
        reference = runpy.run_path(str(args.reference_grid))["aggregate_native"]
        # Extend the qualification anchor pattern without changing its four-step resume contract.
        plan = [("gt" if (rank + step) % 2 == 0 else "virtual", 40 + 81 * (step - 1) + rank)
                for step in range(1, args.steps + 1)]
        identity = dict(model=args.model, rank=rank, world_size=8, steps=args.steps, warmup=args.warmup,
                        data={d: ds.identity for d, ds in datasets.items()},
                        reference_grid_sha256=hashlib.sha256(args.reference_grid.read_bytes()).hexdigest(),
                        manifest_sha256=hashlib.sha256((Path(os.environ["OCC_CODE_ROOT"]) / "source_manifest.json").read_bytes()).hexdigest(),
                        dtype="float32", global_batch=8, optimizer="AdamW", lr=1e-5,
                        weight_decay=.01, grad_clip=35, history=adapter.history,
                        cudnn_deterministic=torch.backends.cudnn.deterministic,
                        cudnn_benchmark=torch.backends.cudnn.benchmark,
                        deterministic_resampling=args.deterministic_resampling,
                        fused_resampling=args.fused_resampling,
                        ordered_attention=args.ordered_attention,
                        ordered_dcn=args.ordered_dcn,
                        kernel_profile=args.kernel_profile,
                        kernel_identity=reference_identity(args.kernel_root) if args.kernel_root else None,
                        coordinate_reference=reference_identity(args.trace_coordinate_reference)
                        if args.trace_coordinate_reference else None,
                        capture_state_steps=args.capture_state_steps,
                        trace_matching_dot=args.trace_matching_dot,
                        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                        blas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                        variants={}, scope="input-pipeline throughput only; no formal training or accuracy claim")

        def load(item):
            domain, index = item
            start = time.perf_counter()
            sensor = datasets[domain].sensors(index)
            images_end = time.perf_counter()
            target = datasets[domain].target(index)
            if args.prepared_inputs and variant == "prepared":
                sensor = prepare_training_sample(adapter, sensor, target)
            end = time.perf_counter()
            return sensor, target, dict(domain=domain, index=index, frame_id=sensor["frame_id"],
                   target_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
                   image_seconds=images_end-start, target_seconds=end-images_end)

        variants = ((f"cached_{args.cached_update_checks}",) if args.cached_update_checks else
                    ("baseline", "baseline_replay", "prefetch_cold", "prefetch_cached"))
        if args.prepared_inputs:
            if not hasattr(adapter, "loss_inputs"):
                raise ValueError("Adapter does not expose deterministic host preparation")
            variants = ("baseline", "baseline_replay", "prepared")
            identity["scope"] = "prefetched warm-cache host-preparation A/B; no formal training"
            if args.single_variant:
                variants = (args.single_variant,)
        if args.cached_update_checks or args.prepared_inputs:
            # Populate derived labels before either timed arm, without retaining image batches.
            for ds in datasets.values():
                ds.target_cache = args.cache
            for domain, index in plan:
                datasets[domain].target(index)
            if args.cached_update_checks:
                identity["scope"] = "fresh-process cached-input gradient-check A/B; no formal training"
                identity["update_checks"] = args.cached_update_checks
        for variant in variants:
            synchronous = variant.startswith("baseline") and not args.prepared_inputs
            dataset_module.aggregate_native = reference if synchronous else fast_aggregate
            for ds in datasets.values():
                ds.target_cache = None if synchronous else args.cache
            adapter.model.load_state_dict(initial, strict=True)
            optimizer = torch.optim.AdamW(adapter.model.parameters(), lr=1e-5, weight_decay=.01)
            random.seed(rank)
            np.random.seed(rank)
            torch.manual_seed(rank)
            torch.cuda.manual_seed(rank)
            ddp.train()
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.reset_peak_memory_stats()
            rows = []
            clipping_equivalence = None
            with ordered_prefetch(plan, load, workers=0 if synchronous else 1, ahead=2) as inputs, \
                    profile_update(args.profile_update and rank == 0,
                                   args.output / f"profile_{variant}_rank{rank}.json") as profiler:
                for step in range(1, args.steps + 1):
                    coordinate_trace["step"] = step
                    start_wall = time.time()
                    start = time.perf_counter()
                    sensor, target, row = next(inputs)
                    data_end = time.perf_counter()
                    if step == 1:
                        row["input_sha256"] = state_digest({k: v for k, v in sensor.items()
                                                            if k != "_prepared_training"})
                        row["rng_sha256"] = state_digest(rng_state())
                        row["model_sha256"] = state_digest(adapter.model.state_dict())
                        if args.prepared_inputs and variant == "prepared":
                            baseline_kwargs = adapter.loss_inputs(sensor, target, device)
                            prepared_kwargs = training_kwargs(adapter, sensor, target)
                            if state_digest(baseline_kwargs) != state_digest(prepared_kwargs):
                                raise RuntimeError("Host preparation changed native device inputs")
                            row["exact_native_kwargs"] = True
                            del baseline_kwargs, prepared_kwargs
                        # Diagnostics are outside the measured post-warmup interval.
                    optimizer.zero_grad(set_to_none=True)
                    losses = ddp(sensor, target)
                    loss = sum(v.mean() if torch.is_tensor(v) else sum(x.mean() for x in v)
                               for k, v in losses.items() if "loss" in k)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite native loss")
                    if args.probe_backward:
                        from tasks.occupancy_prediction.common.backward_probe import BackwardProbe, extension_probe
                        probe = BackwardProbe(args.output / f"backward_rank{rank}_step{step}.pt")
                        with probe, extension_probe(probe.output) as extensions:
                            loss.backward()
                        row["backward_probe"] = dict(calls=dict(probe.calls), first=probe.first,
                                                     extensions=extensions)
                    else:
                        loss.backward()
                    check_start = time.perf_counter()
                    if args.prepared_inputs:
                        norm = checked_clip_grad_norm(adapter.model.parameters())
                    elif args.cached_update_checks == "norm":
                        if step == 1:
                            norm, clipping_equivalence = check_same_gradient_clipping(adapter.model.parameters())
                        else:
                            norm = checked_clip_grad_norm(adapter.model.parameters())
                    else:
                        norm = legacy_clip(adapter.model.parameters())
                    check_seconds = time.perf_counter() - check_start
                    optimizer.step()
                    torch.cuda.synchronize()
                    end = time.perf_counter()
                    if events is not None:
                        timings = {}
                        for name, begin, finish in events:
                            timings[name] = timings.get(name, 0.) + begin.elapsed_time(finish) / 1000
                        row["resampling_seconds"] = timings
                        events.clear()
                    row.update(step=step, loss=float(loss), grad_norm=float(norm),
                               lr=optimizer.param_groups[0]["lr"],
                               started_unix=start_wall, finished_unix=time.time(),
                               data_wait_seconds=data_end-start, update_seconds=end-data_end,
                               gradient_check_clip_host_seconds=check_seconds,
                               end_to_end_seconds=end-start)
                    rows.append(row)
                    if step in args.capture_state_steps:
                        state = cpu_tree(dict(
                            parameters=dict(adapter.model.named_parameters()),
                            gradients={k: p.grad for k, p in adapter.model.named_parameters()},
                            buffers=dict(adapter.model.named_buffers()), optimizer=optimizer.state_dict(),
                            rng=rng_state(), step=step, sampler_cursor=step,
                            scheduler=dict(kind="constant", lr=optimizer.param_groups[0]["lr"])))
                        with (args.output / f"state_{step:03d}_rank_{rank}.pt").open("xb") as stream:
                            torch.save(dict(identity={k: v for k, v in identity.items() if k != "variants"},
                                            rows=rows, state=state,
                                            gradient_scope="post-DDP, post-clip, before next zero_grad"), stream)
                        del state
                    print(json.dumps(dict(variant=variant, rank=rank, **row)), flush=True)
                    del sensor, target, losses, loss
                    if profiler is not None:
                        profiler.step()
            record = dict(rows=rows, peak_device_bytes=torch.cuda.max_memory_allocated(),
                          same_gradient_clipping=clipping_equivalence)
            if args.prepared_inputs:
                digest = state_digest(dict(adapter.model.named_parameters()))
                if len(set(gather(digest))) != 1:
                    raise RuntimeError("DDP parameters diverged")
                record["synchronized_parameters_sha256"] = digest
                # Endpoint checks are outside the timing window, and are per rank:
                # BN buffers need not agree between ranks but must replay exactly.
                record["endpoint_sha256"] = {
                    "gradients": state_digest({k: p.grad for k, p in adapter.model.named_parameters()}),
                    "buffers": state_digest(dict(adapter.model.named_buffers())),
                    "optimizer": state_digest(optimizer.state_dict()),
                    "rng": state_digest(rng_state()),
                }
            if not args.cached_update_checks and variant != "baseline" and not args.single_variant:
                base = identity["variants"]["baseline"]["rows"]
                for before, after in zip(base, rows):
                    for key in ("domain", "index", "frame_id", "target_sha256"):
                        if before[key] != after[key]:
                            raise RuntimeError(f"Pipeline changed training input: {key}")
                for key in ("input_sha256", "rng_sha256", "model_sha256"):
                    if base[0][key] != rows[0][key]:
                        raise RuntimeError(f"A/B initial state changed: {key}")
                record["equivalent_targets_plan_initial_input_and_state"] = True
                record["numerical_replay"] = {}
                for field in ("loss", "grad_norm"):
                    actual = np.array([r[field] for r in rows])
                    expected = np.array([r[field] for r in base])
                    record["numerical_replay"][field] = dict(
                        strict_tolerance_met=bool(np.allclose(actual, expected, rtol=2e-4, atol=1e-5)),
                        max_absolute_difference=float(np.max(np.abs(actual - expected))),
                        max_relative_difference=float(np.max(np.abs(actual - expected) / np.maximum(np.abs(expected), 1e-12))))
            write(args.output / f"{variant}_rank_{rank}.json", record)
            identity["variants"][variant] = copy.deepcopy(record)
            del optimizer
            dist.barrier()
        identity["resampling_calls"] = dict(resampling_counts)
        identity["coordinate_trace"] = coordinate_trace
        if args.trace_matching_dot and (not matching_trace.get("calls")
                                       or not any(row["dots"] for row in matching_trace["calls"])):
            raise RuntimeError("No real matching dots were checked")
        identity["matching_trace"] = matching_trace
        ranks = gather(identity)
        if rank == 0:
            numerical_scope = (
                "Fresh-process gradient-check measurement; compare paired receipts and exact same-gradient proof"
                if args.cached_update_checks else
                "Input-equivalent throughput measurement, not numerical trajectory qualification; baseline_replay quantifies unchanged-path variability")
            summary = dict(status="complete", model=args.model, world_size=8, ranks=ranks, variants={},
                           numerical_scope=numerical_scope,
                           throughput_usable=not bool(args.capture_state_steps or args.trace_coordinate_reference
                                                      or args.time_resampling or args.profile_update
                                                      or args.trace_matching_dot))
            for variant in identity["variants"]:
                rows = [[r for r in item["variants"][variant]["rows"] if r["step"] > args.warmup] for item in ranks]
                critical = [max(r["end_to_end_seconds"] for r in step) for step in zip(*rows)]
                summary["variants"][variant] = dict(
                    critical_path_seconds=float(np.mean(critical)), samples_per_second=8 / float(np.mean(critical)),
                    mean_data_wait_seconds=float(np.mean([r["data_wait_seconds"] for rr in rows for r in rr])),
                    mean_update_seconds=float(np.mean([r["update_seconds"] for rr in rows for r in rr])),
                    peak_device_gib=max(r["variants"][variant]["peak_device_bytes"] for r in ranks)/2**30,
                    measured_updates=len(critical))
            write(args.output / "receipt.json", summary)
        dist.barrier()
    finally:
        if args.trace_matching_dot and args.output.exists():
            write(args.output / f"matching_rank_{rank}.json", matching_trace)
        if matching_entered:
            matching_policy.__exit__(*sys.exc_info())
        if kernel_entered:
            kernel_policy.__exit__(None, None, None)
        deform_policy.__exit__(None, None, None)
        attention_policy.__exit__(None, None, None)
        policy.__exit__(None, None, None)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
