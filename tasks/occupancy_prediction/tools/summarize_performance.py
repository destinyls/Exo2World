"""Summarize completed throughput receipts and device counters, without remote access."""

import argparse
import json
import statistics
from pathlib import Path


def utilization(receipt, samples, variant):
    rows = [row for rank in receipt["ranks"] for row in rank["variants"][variant]["rows"]
            if row["step"] > rank["warmup"]]
    start = min(row["started_unix"] for row in rows)
    end = max(row["finished_unix"] for row in rows)
    records = [row for row in samples if start <= row["unix"] <= end]
    # Refuse to call a partial set of readable devices the eight-device average.
    valid = [row for row in records if len(row["busy_percent"]) == receipt["world_size"]]
    if not valid or len(valid) != len(records):
        return dict(mean_percent=None, observations=len(valid), coverage="unavailable_or_partial")
    return dict(mean_percent=statistics.mean(v for row in valid for v in row["busy_percent"].values()),
                observations=len(valid), coverage="all_eight_devices", started_unix=start, finished_unix=end)


def prepared_comparison(receipt):
    """Use the warmed replay baseline, retaining the unchanged-path variability."""
    if not receipt.get("throughput_usable", True):
        raise ValueError("Instrumented state capture or tracing cannot qualify throughput")
    ranks = receipt["ranks"]
    if len(ranks) != 8 or {r["rank"] for r in ranks} != set(range(8)):
        raise ValueError("Incomplete eight-rank measurement")
    cases = [r["variants"][v] for r in ranks for v in ("baseline", "baseline_replay", "prepared")]
    has_endpoints = any("endpoint_sha256" in case for case in cases)
    if has_endpoints and any(set(case.get("endpoint_sha256", {})) !=
                             {"gradients", "buffers", "optimizer", "rng"} for case in cases):
        raise ValueError("Incomplete replay endpoint checks")
    for variant in ("baseline", "baseline_replay", "prepared"):
        hashes = {r["variants"][variant].get("synchronized_parameters_sha256") for r in ranks}
        if None in hashes or len(hashes) != 1:
            raise ValueError("Missing or inconsistent synchronized parameters")
        for rank in ranks:
            case = rank["variants"][variant]
            if len(case["rows"]) != rank["steps"]:
                raise ValueError("Incomplete measured updates")
            if variant != "baseline" and not case.get("equivalent_targets_plan_initial_input_and_state"):
                raise ValueError("Missing input/state equivalence")
            if variant == "prepared" and not case["rows"][0].get("exact_native_kwargs"):
                raise ValueError("Missing exact native device-input proof")
    timings = {name: receipt["variants"][name]["critical_path_seconds"]
               for name in ("baseline", "baseline_replay", "prepared")}
    if any(value <= 0 for value in timings.values()):
        raise ValueError("Invalid timing")
    base, replay, optimized = (timings[k] for k in ("baseline", "baseline_replay", "prepared"))
    numerical = {
        variant: all(r["variants"][variant]["numerical_replay"][field]["strict_tolerance_met"]
                     for r in ranks for field in ("loss", "grad_norm"))
        for variant in ("baseline_replay", "prepared")}
    endpoints = {
        variant: all(r["variants"][variant].get("exact_endpoint_state", True)
                     and r["variants"][variant].get("exact_final_parameters", True)
                     and (not has_endpoints or (
                         r["variants"][variant]["endpoint_sha256"] == r["variants"]["baseline"]["endpoint_sha256"]
                         and r["variants"][variant]["synchronized_parameters_sha256"] ==
                         r["variants"]["baseline"]["synchronized_parameters_sha256"])) for r in ranks)
        for variant in ("baseline_replay", "prepared")}
    endpoint_scope = ("exact_gradients_buffers_optimizer_rng_and_parameters"
                      if has_endpoints
                      else "legacy_receipt_no_full_endpoint_checks")
    faster = optimized < .98*min(base, replay)
    return dict(reference="baseline_replay", exact_native_inputs_all_ranks=True,
                synchronized_parameters_all_ranks=True,
                throughput_improvement_percent=100*(replay/optimized-1),
                step_time_reduction_percent=100*(1-optimized/replay),
                unchanged_baseline_timing_variation_percent=100*(replay/base-1),
                faster_than_both_baselines_by_two_percent=faster,
                strict_numerical_replay=numerical,
                endpoint_scope=endpoint_scope, endpoint_replay=endpoints,
                strict_throughput_and_numerical_acceptance=(faster and all(numerical.values())
                                                          and all(endpoints.values())))


def summarize(root):
    suite = json.loads((root / "benchmark_receipt.json").read_text())
    if suite["status"] != "complete":
        raise ValueError("Incomplete benchmark suite")
    result = dict(scope=suite["scope"], models={})
    for model in suite["models"]:
        receipt = json.loads((root / "results" / model / "receipt.json").read_text())
        exit_record = json.loads((root / "results" / f"{model}.exit.json").read_text())
        if (receipt["status"] != "complete" or exit_record["returncode"] != 0 or len(receipt["ranks"]) != 8
                or {rank["rank"] for rank in receipt["ranks"]} != set(range(8))):
            raise ValueError(f"Incomplete model: {model}")
        samples = [json.loads(line) for line in (root / "results" / f"{model}.devices.jsonl").read_text().splitlines()]
        base = receipt["variants"]["baseline"]["critical_path_seconds"]
        variants = {}
        for variant, metrics in receipt["variants"].items():
            speedup = base / metrics["critical_path_seconds"]
            variants[variant] = dict(metrics, speedup=speedup,
                                     throughput_improvement_percent=(speedup - 1) * 100,
                                     step_time_reduction_percent=(1 - 1 / speedup) * 100,
                                     utilization=utilization(receipt, samples, variant))
            if variant != "baseline":
                variants[variant]["numerical_replay"] = {
                    field: dict(
                        strict_tolerance_met=all(r["variants"][variant]["numerical_replay"][field]["strict_tolerance_met"]
                                                 for r in receipt["ranks"]),
                        max_absolute_difference=max(r["variants"][variant]["numerical_replay"][field]["max_absolute_difference"]
                                                     for r in receipt["ranks"]),
                        max_relative_difference=max(r["variants"][variant]["numerical_replay"][field]["max_relative_difference"]
                                                     for r in receipt["ranks"]))
                    for field in ("loss", "grad_norm")}
        result["models"][model] = variants
        if "prepared" in variants:
            result.setdefault("prepared_comparison", {})[model] = prepared_comparison(receipt)
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
