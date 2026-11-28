"""Elementwise comparison of locally produced, trusted diagnostic state captures."""

import argparse
import json
from pathlib import Path

import torch

from tasks.occupancy_prediction.common.qualification import state_digest
from tasks.occupancy_prediction.common.replay_comparison import IDENTITY
from tasks.occupancy_prediction.tools.diagnose_prepared_replay import compare_trees

STATE_FIELDS = {"parameters", "gradients", "buffers", "optimizer", "rng",
                "step", "sampler_cursor", "scheduler"}


def compare_capture(before, after, reference_profile, candidate_profile):
    a, b = before["identity"], after["identity"]
    if any(a[k] != b[k] for k in IDENTITY):
        raise ValueError("Changed experiment identity, including diagnostic source manifest")
    for key in ("fused_resampling", "ordered_attention", "ordered_dcn", "capture_state_steps"):
        if a[key] != b[key]:
            raise ValueError(f"Changed experiment control: {key}")
    if a["kernel_profile"] != reference_profile or b["kernel_profile"] != candidate_profile:
        raise ValueError("Unexpected kernel profile")
    if a["coordinate_reference"] or b["coordinate_reference"]:
        raise ValueError("Operator tracing is not a clean continuous-state comparison")
    if a["world_size"] != 8 or a["rank"] not in range(8):
        raise ValueError("Eight-rank evidence required")
    for capture in (before, after):
        state, identity = capture["state"], capture["identity"]
        if set(state) != STATE_FIELDS:
            raise ValueError("Incomplete full-state capture")
        step = state["step"]
        if step not in identity["capture_state_steps"] or state["sampler_cursor"] != step:
            raise ValueError("Invalid state position")
        if [r["step"] for r in capture["rows"]] != list(range(1, step + 1)):
            raise ValueError("Incomplete continuous trajectory")
        if (not state["parameters"] or not state["optimizer"].get("state")
                or not state["optimizer"].get("param_groups")
                or set(state["parameters"]) != set(state["gradients"])):
            raise ValueError("Incomplete model, gradients or optimizer")
        if set(state["rng"]) != {"python", "numpy", "torch", "device"}:
            raise ValueError("Incomplete RNG state")
        if state["scheduler"] != dict(kind="constant", lr=identity["lr"]):
            raise ValueError("Changed LR control")
        if capture["gradient_scope"] != "post-DDP, post-clip, before next zero_grad":
            raise ValueError("Changed gradient capture point")
    if before["state"]["step"] != after["state"]["step"]:
        raise ValueError("Different state positions")
    for x, y in zip(before["rows"], after["rows"]):
        if any(x[k] != y[k] for k in ("step", "domain", "index", "frame_id", "target_sha256", "lr")):
            raise ValueError("Changed sample order, target or LR")
    if any(before["rows"][0][k] != after["rows"][0][k]
           for k in ("input_sha256", "rng_sha256", "model_sha256")):
        raise ValueError("Changed initial input/model/RNG")
    checks = {k: compare_trees(before["state"][k], after["state"][k])
              for k in sorted(STATE_FIELDS - {"rng"})}
    for key in ("loss", "grad_norm"):
        checks[key] = compare_trees(torch.tensor([r[key] for r in before["rows"]], dtype=torch.float64),
                                   torch.tensor([r[key] for r in after["rows"]], dtype=torch.float64))
    exact_rng = state_digest(before["state"]["rng"]) == state_digest(after["state"]["rng"])
    return dict(rank=a["rank"], step=before["state"]["step"], checks=checks, exact_rng=exact_rng,
                passed=exact_rng and all(c["passed"] for c in checks.values()),
                reference_kernel=a["kernel_identity"], candidate_kernel=b["kernel_identity"],
                source_manifest_sha256=a["manifest_sha256"])


def compare_directories(reference, candidate, steps, reference_profile, candidate_profile):
    if not steps or sorted(set(steps)) != list(steps) or any(s < 1 or s > 32 for s in steps):
        raise ValueError("Explicit ordered, unique capture steps in 1..32 required")
    rows = []
    for step in steps:
        for rank in range(8):
            name = f"state_{step:03d}_rank_{rank}.pt"
            # Only operator-generated trusted captures, never user-supplied checkpoints.
            before = torch.load(reference / name, map_location="cpu", weights_only=False)
            after = torch.load(candidate / name, map_location="cpu", weights_only=False)
            if any(c["identity"]["rank"] != rank or c["state"]["step"] != step for c in (before, after)):
                raise ValueError("Capture filename/identity mismatch")
            rows.append(compare_capture(before, after, reference_profile, candidate_profile))
            del before, after
    return dict(status="passed" if all(r["passed"] for r in rows) else "failed",
                rtol=2e-4, atol=1e-5, steps=steps, world_size=8, rows=rows,
                first_failed_capture=next((dict(step=r["step"], rank=r["rank"])
                                           for r in rows if not r["passed"]), None),
                scope="Full tensors at explicit captures, no interpolation between captures; "
                      "separate fresh-process replay and uninstrumented speed tests still required")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference-profile", choices=("installed", "stride", "stride-tree", "stride-tree-cf", "fixed-segments"), required=True)
    parser.add_argument("--candidate-profile", choices=("installed", "stride", "stride-tree", "stride-tree-cf", "fixed-segments"), required=True)
    parser.add_argument("--steps", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare_directories(args.reference, args.candidate, args.steps,
                                 args.reference_profile, args.candidate_profile)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
