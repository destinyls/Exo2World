"""Compare fresh-process benchmark variants without changing acceptance tolerances."""

import copy

import numpy as np

VARIANTS = ("baseline", "baseline_replay", "prepared")
IDENTITY = ("model", "rank", "world_size", "steps", "warmup", "data", "reference_grid_sha256",
            "manifest_sha256", "dtype", "global_batch", "optimizer", "lr", "weight_decay",
            "grad_clip", "history", "cudnn_deterministic", "cudnn_benchmark", "deterministic_resampling",
            "deterministic_algorithms", "blas_workspace_config")


def combine_fresh_variants(cases):
    if set(cases) != set(VARIANTS):
        raise ValueError("All three independent variants are required")
    for name, case in cases.items():
        if case["status"] != "complete" or len(case["ranks"]) != 8 or {r["rank"] for r in case["ranks"]} != set(range(8)):
            raise ValueError(f"Incomplete fresh variant: {name}")
    result = copy.deepcopy(cases["baseline"])
    result["throughput_usable"] = all(c.get("throughput_usable", True) for c in cases.values())
    result["fresh_process_per_variant"] = True
    result["numerical_scope"] = "Independent processes reset native caches and DDP reducers; tolerances unchanged"
    result["variants"] = {v: cases[v]["variants"][v] for v in VARIANTS}
    by_rank = {v: {r["rank"]: r for r in cases[v]["ranks"]} for v in VARIANTS}
    for rank in result["ranks"]:
        base = rank["variants"]["baseline"]
        if len(base["rows"]) != rank["steps"]:
            raise ValueError("Incomplete baseline updates")
        for variant in VARIANTS[1:]:
            current = by_rank[variant][rank["rank"]]
            if any(current[k] != rank[k] for k in IDENTITY):
                raise ValueError("Fresh variant changed experiment identity")
            if any(current.get(k, False) != rank.get(k, False)
                   for k in ("fused_resampling", "ordered_attention", "ordered_dcn")):
                raise ValueError("Fresh variant changed its resampling implementation")
            if any(current.get(k) != rank.get(k) for k in
                   ("kernel_profile", "kernel_identity", "coordinate_reference", "capture_state_steps")):
                raise ValueError("Fresh variant changed its diagnostic implementation")
            record = copy.deepcopy(current["variants"][variant])
            rows = record["rows"]
            if len(rows) != rank["steps"]:
                raise ValueError("Incomplete variant updates")
            for before, after in zip(base["rows"], rows):
                if any(before[k] != after[k] for k in ("step", "domain", "index", "frame_id", "target_sha256", "lr")):
                    raise ValueError("Fresh variant changed input order, target or LR")
            if any(base["rows"][0][k] != rows[0][k] for k in ("input_sha256", "rng_sha256", "model_sha256")):
                raise ValueError("Fresh variant changed initial inputs, model or RNG")
            if variant == "prepared" and not rows[0].get("exact_native_kwargs"):
                raise ValueError("Missing prepared-input equivalence")
            record["equivalent_targets_plan_initial_input_and_state"] = True
            record["exact_final_parameters"] = (record["synchronized_parameters_sha256"] ==
                                                base["synchronized_parameters_sha256"])
            if "endpoint_sha256" in base or "endpoint_sha256" in record:
                keys = {"gradients", "buffers", "optimizer", "rng"}
                if set(base.get("endpoint_sha256", {})) != keys or set(record.get("endpoint_sha256", {})) != keys:
                    raise ValueError("Incomplete replay endpoint checks")
                record["exact_endpoint_state"] = record["endpoint_sha256"] == base["endpoint_sha256"]
            record["numerical_replay"] = {}
            for field in ("loss", "grad_norm"):
                actual = np.array([r[field] for r in rows])
                expected = np.array([r[field] for r in base["rows"]])
                record["numerical_replay"][field] = dict(
                    strict_tolerance_met=bool(np.allclose(actual, expected, rtol=2e-4, atol=1e-5)),
                    max_absolute_difference=float(np.max(np.abs(actual - expected))),
                    max_relative_difference=float(np.max(np.abs(actual - expected) / np.maximum(np.abs(expected), 1e-12))))
            record["resampling_calls"] = current["resampling_calls"]
            rank["variants"][variant] = record
    return result
