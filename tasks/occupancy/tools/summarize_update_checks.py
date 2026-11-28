"""Summarize a fresh-process A/B against the already-prefetched input pipeline."""

import argparse
import json
from pathlib import Path

import numpy as np

from .summarize_performance import utilization


def compare(base, optimized):
    for receipt in (base, optimized):
        if (receipt.get("status") != "complete" or receipt.get("world_size") != 8
                or len(receipt.get("ranks", [])) != 8
                or {r["rank"] for r in receipt["ranks"]} != set(range(8))):
            raise ValueError("Incomplete eight-rank measurement")
    if base["model"] != optimized["model"]:
        raise ValueError("Model mismatch")
    proofs, differences = [], {k: [] for k in ("loss", "grad_norm")}
    def ranks(receipt):
        return sorted(receipt["ranks"], key=lambda r: r["rank"])
    for before, after in zip(ranks(base), ranks(optimized)):
        for key in ("model", "steps", "warmup", "data", "manifest_sha256", "dtype", "global_batch",
                    "optimizer", "lr", "weight_decay", "grad_clip", "history"):
            if before[key] != after[key]:
                raise ValueError(f"Changed A/B contract: {key}")
        a, b = before["variants"]["cached_legacy"], after["variants"]["cached_norm"]
        proof = b.get("same_gradient_clipping") or {}
        if not (proof.get("exact_norm") and proof.get("exact_clipped_gradients")):
            raise ValueError("Missing same-gradient clipping equivalence")
        proofs.append(proof)
        if len(a["rows"]) != before["steps"] or len(b["rows"]) != after["steps"]:
            raise ValueError("Incomplete update records")
        for x, y in zip(a["rows"], b["rows"]):
            for key in ("step", "domain", "index", "frame_id", "target_sha256"):
                if x[key] != y[key]:
                    raise ValueError(f"Changed A/B inputs: {key}")
            for key in differences:
                differences[key].append((x[key], y[key]))
        for key in ("input_sha256", "rng_sha256", "model_sha256"):
            if a["rows"][0][key] != b["rows"][0][key]:
                raise ValueError(f"Changed initial A/B state: {key}")
    a, b = base["variants"]["cached_legacy"], optimized["variants"]["cached_norm"]
    old, new = a["critical_path_seconds"], b["critical_path_seconds"]
    numerical = {}
    for key, pairs in differences.items():
        expected, actual = np.asarray(pairs).T
        numerical[key] = dict(strict_tolerance_met=bool(np.allclose(actual, expected, rtol=2e-4, atol=1e-5)),
            max_absolute_difference=float(np.max(np.abs(actual - expected))),
            max_relative_difference=float(np.max(np.abs(actual - expected) / np.maximum(np.abs(expected), 1e-12))))
    result = dict(model=base["model"], baseline=a, optimized=b, speedup=old/new,
                  throughput_improvement_percent=100*(old/new-1), step_time_reduction_percent=100*(1-new/old),
                  exact_clipping_all_ranks=True, gradient_tensors=proofs[0]["tensors"],
                  fresh_process_numerical_replay=numerical)
    for name, receipt, variant in (("baseline", base, "cached_legacy"), ("optimized", optimized, "cached_norm")):
        rows = [r for rank in receipt["ranks"] for r in rank["variants"][variant]["rows"] if r["step"] > rank["warmup"]]
        result[name]["mean_gradient_check_clip_host_seconds"] = float(np.mean([r["gradient_check_clip_host_seconds"] for r in rows]))
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    suite = json.loads((args.root / "benchmark_receipt.json").read_text())
    if suite.get("status") != "complete" or suite.get("experiment") != "gradient-checks":
        raise ValueError("Fresh-process gradient-check suite is not complete")
    summaries = []
    models = sorted(name.removesuffix("_legacy") for name in suite["models"] if name.endswith("_legacy"))
    for model in models:
        receipts, samples = {}, {}
        for case in ("legacy", "norm"):
            name = f"{model}_{case}"
            exit_record = json.loads((args.root / "results" / f"{name}.exit.json").read_text())
            if exit_record["returncode"] != 0:
                raise ValueError(f"Unsuccessful process: {name}")
            receipts[case] = json.loads((args.root / "results" / name / "receipt.json").read_text())
            samples[case] = [json.loads(line) for line in (args.root / "results" / f"{name}.devices.jsonl").read_text().splitlines()]
        result = compare(receipts["legacy"], receipts["norm"])
        for name, case in (("baseline", "legacy"), ("optimized", "norm")):
            result[name]["device_busy"] = utilization(receipts[case], samples[case], f"cached_{case}")
        summaries.append(result)
    value = dict(status="complete", models=summaries, scope="short FP32 qualification throughput, not full training accuracy",
                 numerical_scope="Exact clipping is tested on identical real gradients; independent model trajectories may remain nondeterministic")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(value, stream, indent=2)
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
