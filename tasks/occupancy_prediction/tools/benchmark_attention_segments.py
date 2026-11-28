"""Compare COTR segment candidates on existing captures, without loading a model."""

import argparse
import hashlib
import json
import os
import statistics
import time
from functools import partial
from pathlib import Path

import torch

from tasks.occupancy_prediction.common.kernel_diagnosis import kernel_candidate
from tasks.occupancy_prediction.common.ordered_attention import value_gradient
from tasks.occupancy_prediction.tools.diagnose_prepared_replay import compare_trees


def measure(call):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="store_true", help="Separate diagnostic trace of the first capture")
    args = parser.parse_args()
    paths = sorted(args.captures.glob("backward_rank*_step*_ms_deform_attn_backward_*.pt"))
    if not paths or len(paths) > 32:
        raise ValueError("Expected 1..32 existing real operator captures")
    torch.cuda.set_device(0)
    rows = []
    for path in paths:
        capture = torch.load(path, weights_only=False, map_location="cpu")
        v, shapes, _, loc, attention, incoming = [x.cuda() if torch.is_tensor(x) else x
                                                 for x in capture["args"][:6]]
        call = partial(value_gradient, v, shapes, loc, attention, incoming)
        native = capture["outputs"][6].cuda()
        results, times, repeat = {}, {p: [] for p in ("installed", "fixed-segments")}, {}
        for profile in times:
            with kernel_candidate(profile):
                for _ in range(3):
                    result, _ = measure(call)
                results[profile] = result.clone()
                repeat[profile] = True
        # Alternate order; measure the whole value VJP, including host/device sync.
        for iteration in range(6):
            for profile in list(times)[::1 if iteration % 2 == 0 else -1]:
                with kernel_candidate(profile):
                    result, elapsed = measure(call)
                times[profile].append(elapsed)
                repeat[profile] &= torch.equal(result, results[profile])
        checks = dict(native=compare_trees(native, results["fixed-segments"]),
                      installed=compare_trees(results["installed"], results["fixed-segments"]))
        row = dict(capture=str(path), value_shape=list(v.shape), level_sizes=shapes.tolist(),
                   median_seconds={p: statistics.median(t) for p, t in times.items()},
                   exact_repeat=repeat, checks=checks)
        row["passed"] = all(repeat.values()) and all(c["passed"] for c in checks.values())
        if args.profile and not rows:
            row["operator_profiles"] = {}
            for profile in times:
                with kernel_candidate(profile), torch.profiler.profile(activities=[
                        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as trace:
                    measure(call)
                row["operator_profiles"][profile] = [dict(
                    name=e.key, calls=e.count, self_cpu_us=e.self_cpu_time_total,
                    self_device_us=getattr(e, "self_device_time_total", None))
                    for e in sorted(trace.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True)[:20]]
        rows.append(row)
        del call, capture, v, shapes, loc, attention, incoming, native, results, result
    passed = all(r["passed"] for r in rows)
    result = dict(status="passed" if passed else "failed", rows=rows, rtol=2e-4, atol=1e-5,
                  source_manifest_sha256=hashlib.sha256(
                      (Path(os.environ["OCC_CODE_ROOT"]) / "source_manifest.json").read_bytes()).hexdigest(),
                  hardware=dict(device=torch.cuda.get_device_name(0), torch=torch.__version__, hip=torch.version.hip),
                  scope="Captured operator correctness and latency only; not end-to-end speed or replay acceptance")
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(dict(status=result["status"], captures=len(rows))))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
