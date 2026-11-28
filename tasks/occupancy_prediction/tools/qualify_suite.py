"""Sequential, fail-closed eight-device qualification in an already isolated container."""

import argparse
import json
import os
import socket
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--infos", required=True)
    parser.add_argument("--models", nargs="+", default=["surroundocc", "tpvformer", "stcocc", "fbocc", "sparseocc", "gaussianformer"])
    parser.add_argument("--prepared-inputs", action="store_true")
    args = parser.parse_args()
    results = args.root / "results"
    results.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).parent
    summary = dict(scope="8-device minimal qualification only; no formal training", models={}, started_unix=time.time())
    env = dict(os.environ, NCCL_IB_DISABLE="1", NCCL_DEBUG="WARN")
    for model in args.models:
        output = results / model
        output.mkdir()
        runtime = scripts / ("gaussian_runtime.sh" if model == "gaussianformer" else "runtime.sh")
        for phase in ("train", "resume"):
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]
            command = ["bash", str(runtime), "-m", "torch.distributed.run", "--rdzv-backend=static",
                       "--master-addr=127.0.0.1", f"--master-port={port}", "--nnodes=1",
                       "--nproc-per-node=8", "--max-restarts=0", "-m",
                       "tasks.occupancy_prediction.tools.qualify_distributed", "--model", model,
                       "--upstream", args.upstream, "--infos", args.infos, "--output", str(output), "--phase", phase]
            if args.prepared_inputs:
                command += ["--prepared-inputs"]
            record = dict(model=model, phase=phase, command=command, started_unix=time.time())
            (output / f"{phase}.command.json").write_text(json.dumps(record, indent=2))
            print(json.dumps(dict(model=model, phase=phase, status="started")), flush=True)
            with (output / f"{phase}.log").open("x") as log:
                code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            record.update(returncode=code, finished_unix=time.time())
            (output / f"{phase}.exit.json").write_text(json.dumps(record, indent=2))
            if code:
                summary.update(status="failed", failed_model=model, failed_phase=phase)
                (args.root / "suite_receipt.json").write_text(json.dumps(summary, indent=2))
                raise SystemExit(code)
        train = json.loads((output / "train/receipt.json").read_text())
        resume = json.loads((output / "resume/receipt.json").read_text())
        metrics = json.loads((output / "resume/metrics.json").read_text())
        if (train["status"] != "complete" or resume["status"] != "complete"
                or len(resume["ranks"]) != 8 or metrics["samples"] != 16
                or any(not r["restore"]["exact_all_state"] or not r["restore"]["independent_process"]
                       for r in resume["ranks"])):
            raise RuntimeError("Missing qualification evidence")
        record = dict(status="qualified_eight_device", world_size=8, updates=4,
                      independent_process_full_state_restore=True, evaluation_samples=16,
                      final_losses=[r["steps"][-1]["loss"] for r in resume["ranks"]],
                      semantic_miou=metrics["semantic_miou"], occupied_iou=metrics["occupied_iou"])
        summary["models"][model] = record
        (output / "receipt.json").write_text(json.dumps(record, indent=2))
        (args.root / "suite_receipt.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(dict(model=model, **record)), flush=True)
    summary.update(status="complete", finished_unix=time.time())
    (args.root / "suite_receipt.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
