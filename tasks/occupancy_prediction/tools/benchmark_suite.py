"""Run bounded A/B throughput measurements in an isolated, explicitly selected container."""

import argparse
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

from tasks.occupancy_prediction.common.replay_comparison import combine_fresh_variants


def sample_devices(path, stop):
    cards = sorted(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"))
    with path.open("x") as stream:
        while not stop.is_set():
            values = {}
            for card in cards:
                try:
                    values[card.parent.parent.name] = int(card.read_text())
                except (OSError, ValueError):
                    pass
            stream.write(json.dumps(dict(unix=time.time(), busy_percent=values)) + "\n")
            stream.flush()
            stop.wait(.5)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--infos", required=True)
    parser.add_argument("--reference-grid", required=True)
    parser.add_argument("--models", nargs="+", default=["surroundocc", "tpvformer", "stcocc", "fbocc", "sparseocc", "gaussianformer"])
    parser.add_argument("--experiment", choices=("input", "gradient-checks", "prepared-inputs", "prepared-replay"), default="input")
    parser.add_argument("--deterministic-convolutions", action="store_true")
    parser.add_argument("--deterministic-resampling", action="store_true")
    parser.add_argument("--fresh-variants", action="store_true")
    parser.add_argument("--fused-resampling", action="store_true")
    parser.add_argument("--ordered-attention", action="store_true")
    parser.add_argument("--ordered-dcn", action="store_true")
    parser.add_argument("--kernel-profile", choices=("installed", "stride", "stride-tree", "stride-tree-cf", "fixed-segments"), default="installed")
    parser.add_argument("--kernel-root", type=Path)
    args = parser.parse_args()
    if args.kernel_profile != "installed" and (not args.fresh_variants or not args.fused_resampling):
        raise ValueError("Kernel candidates require isolated fused fresh-process variants")
    if (args.kernel_profile == "stride") != (args.kernel_root is not None):
        raise ValueError("Stride diagnosis requires a frozen kernel root")
    if args.kernel_profile in {"stride", "stride-tree", "stride-tree-cf"} and args.models != ["opus"]:
        raise ValueError("Stride candidate is restricted to isolated OPUS")
    if args.kernel_profile == "fixed-segments" and (args.models != ["cotr"] or not args.ordered_attention):
        raise ValueError("Fixed segments require isolated ordered-attention COTR")
    if args.fused_resampling and not args.deterministic_resampling:
        raise ValueError("Fused kernels require isolated resampling diagnosis")
    if args.ordered_attention and (args.models != ["cotr"] or not args.fused_resampling):
        raise ValueError("Ordered attention requires the isolated fused COTR benchmark")
    if args.ordered_dcn and (args.models != ["occformer"] or not args.fused_resampling):
        raise ValueError("Ordered DCN requires the isolated fused OccFormer benchmark")
    if args.deterministic_convolutions and args.experiment not in ("prepared-replay", "prepared-inputs"):
        raise ValueError("Convolution determinism is an isolated diagnostic control only")
    if args.deterministic_resampling and (args.experiment != "prepared-inputs" or
                                         not set(args.models) <= {"occformer", "cotr", "opus"}):
        raise ValueError("Resampling control is restricted to isolated three-model trajectory checks")
    if args.fresh_variants and args.experiment != "prepared-inputs":
        raise ValueError("Fresh-process comparison requires prepared-input variants")
    results = args.root / "results"
    results.mkdir(parents=True, exist_ok=False)
    summary = dict(status="running", models={}, started_unix=time.time(), experiment=args.experiment,
                   scope="bounded throughput A/B; no formal training")
    jobs = ([(model, check) for model in args.models for check in ("legacy", "norm")]
            if args.experiment == "gradient-checks" else [(model, None) for model in args.models])
    environment = dict(os.environ, NCCL_IB_DISABLE="1", NCCL_DEBUG="WARN")
    if args.deterministic_resampling:
        environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for model, check in jobs:
        name = f"{model}_{check}" if check else model
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        runtime = Path(__file__).parent / ("gaussian_runtime.sh" if model == "gaussianformer" else "runtime.sh")
        module = ("diagnose_prepared_replay" if args.experiment == "prepared-replay" else "benchmark_pipeline")
        command = ["bash", str(runtime), "-m", "torch.distributed.run", "--rdzv-backend=static",
                   "--master-addr=127.0.0.1", f"--master-port={port}", "--nnodes=1", "--nproc-per-node=8",
                   "--max-restarts=0", "-m", f"tasks.occupancy_prediction.tools.{module}",
                   "--model", model, "--upstream", args.upstream, "--infos", args.infos,
                   "--output", str(results / name),
                   "--cache", str(args.root / "derived_cache" / model)]
        if args.experiment != "prepared-replay":
            command += ["--reference-grid", args.reference_grid]
        if args.deterministic_convolutions:
            command += ["--deterministic-convolutions"]
        if args.deterministic_resampling:
            command += ["--deterministic-resampling"]
        if args.fused_resampling:
            command += ["--fused-resampling"]
        if args.ordered_attention:
            command += ["--ordered-attention"]
        if args.ordered_dcn:
            command += ["--ordered-dcn"]
        if args.kernel_profile != "installed":
            command += ["--kernel-profile", args.kernel_profile]
        if args.kernel_root:
            command += ["--kernel-root", str(args.kernel_root)]
        if check:
            command += ["--cached-update-checks", check, "--steps", "24", "--warmup", "4"]
        if args.experiment == "prepared-inputs":
            command += ["--prepared-inputs", "--steps", "24", "--warmup", "4"]
        record = dict(command=command, started_unix=time.time())
        (results / f"{name}.command.json").write_text(json.dumps(record, indent=2))
        stop = threading.Event()
        monitor = threading.Thread(target=sample_devices, args=(results / f"{name}.devices.jsonl", stop))
        monitor.start()
        try:
            if args.fresh_variants:
                cases = {}
                for variant in ("baseline", "baseline_replay", "prepared"):
                    child = command.copy()
                    path = results / f"{name}_{variant}"
                    child[child.index("--output") + 1] = str(path)
                    child += ["--single-variant", variant]
                    started = time.time()
                    with (results / f"{name}_{variant}.log").open("x") as log:
                        code = subprocess.run(child, env=environment,
                                              stdout=log, stderr=subprocess.STDOUT).returncode
                    (results / f"{name}_{variant}.exit.json").write_text(json.dumps(
                        dict(command=child, returncode=code, started_unix=started, finished_unix=time.time()), indent=2))
                    if code:
                        break
                    cases[variant] = json.loads((path / "receipt.json").read_text())
                if not code:
                    combined = combine_fresh_variants(cases)
                    (results / name).mkdir(exist_ok=False)
                    (results / name / "receipt.json").write_text(json.dumps(combined, indent=2))
            else:
                with (results / f"{name}.log").open("x") as log:
                    code = subprocess.run(command, env=environment,
                                          stdout=log, stderr=subprocess.STDOUT).returncode
        finally:
            stop.set()
            monitor.join()
        record.update(returncode=code, finished_unix=time.time())
        (results / f"{name}.exit.json").write_text(json.dumps(record, indent=2))
        if code:
            summary.update(status="failed", failed_model=model, failed_case=name)
            (args.root / "benchmark_receipt.json").write_text(json.dumps(summary, indent=2))
            raise SystemExit(code)
        result = json.loads((results / name / "receipt.json").read_text())
        summary["models"][name] = dict(status=result["status"], variants=result.get("variants", {}))
        if args.experiment == "prepared-replay":
            summary["models"][name]["strict_same_state"] = result["strict_same_state"]
        (args.root / "benchmark_receipt.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(dict(model=model, case=name, **summary["models"][name])), flush=True)
    summary.update(status="complete", finished_unix=time.time())
    (args.root / "benchmark_receipt.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
