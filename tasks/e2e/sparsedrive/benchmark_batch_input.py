"""Isolated eight-rank A/B updates from one complete formal checkpoint."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=("gt_only", "gt_virtual"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", choices=("input_v1", "input_v2"), default="input_v1")
    parser.add_argument("--compact-input", action="store_true")
    parser.add_argument("--updates", type=int, default=50)
    args = parser.parse_args()
    sys.path.insert(1, str(args.runtime))
    from mmcv import Config
    import torch
    from qualify import check_bundle, command, write
    from validate_parallel_input import fingerprint
    manifest = json.loads(args.source.read_text())
    start = manifest["completed_iters"]
    if args.updates < 50 or args.updates % 10:
        raise ValueError("Use at least 50 updates in complete ten-step windows")
    stop = start + args.updates
    check_bundle(args.source.parent, 8, start)
    original = args.root / "configs" / f"{args.arm}_stage1_seed0.py"
    original_cfg = Config.fromfile(str(original))
    if stop >= original_cfg.runner.max_iters:
        raise ValueError("Too close to the formal stage boundary for this A/B test")
    args.output.mkdir(parents=True, exist_ok=False)
    modes = ("baseline", "optimized")
    for ordinal, mode in enumerate(modes):
        cfg = copy.deepcopy(original_cfg)
        cfg.work_dir = str(args.output / mode / "work")
        cfg.custom_hooks[-1].update(interval=cfg.runner.max_iters + 1, stop_after=stop,
                                    checkpoint_iters=[], audit_iters=[start + 1, start + 2])
        config_path = args.output / f"{mode}.py"
        cfg.dump(str(config_path))
        script = (args.root / f"performance/{args.baseline}/code/train_parallel_input.py"
                  if mode == "baseline" else Path(__file__).with_name("train_parallel_input.py"))
        options = (["--input-threads", "4"] if mode == "baseline" and args.baseline == "input_v1"
                   else ["--input-threads", "8", "--batch-threads", "4"])
        if mode == "optimized" and args.compact_input:
            options += ["--compact-input"]
        command(args.output, args.runtime, mode, [sys.executable, "-m", "torch.distributed.run",
                "--nproc_per_node=8", f"--master_port={29981 + ordinal}", str(script),
                "--runtime", str(args.runtime), *options, str(config_path), "--launcher", "pytorch",
                "--no-validate", "--deterministic", "--seed", "0", "--work-dir", cfg.work_dir,
                "--resume-from", str(args.source)])
        check_bundle(Path(cfg.work_dir) / f"full_iter_{stop:06d}", 8, stop)
    checks, loss_differences = [], []
    for rank in range(8):
        data = {}
        for mode in modes:
            work = args.output / mode / "work"
            terminal = json.loads((work / f"terminal_rank_{rank}.json").read_text())
            if terminal["completed_iters"] != stop or terminal["max_iters"] != manifest["max_iters"]:
                raise ValueError("A/B step count or LR horizon changed")
            data[mode] = torch.load(work / f"full_iter_{stop:06d}" / f"rank_{rank}.pth",
                                    map_location="cpu", weights_only=False)
        for key in ("rng", "sampler", "lr_hooks"):
            if fingerprint(data["baseline"][key]) != fingerprint(data["optimized"][key]):
                raise AssertionError(f"A/B final {key} differs on rank {rank}")
        for step in (start + 1, start + 2):
            audit = [json.loads((args.output / mode / "work" / f"audit_{step:06d}_rank_{rank}.json").read_text())
                     for mode in modes]
            for key in ("image_sha256", "image_shape", "learning_rates", "amp_scaler"):
                if audit[0][key] != audit[1][key]:
                    raise AssertionError(f"A/B {key} differs at step {step} rank {rank}")
            if not all(math.isfinite(row["loss"]) for row in audit):
                raise FloatingPointError("Non-finite A/B loss")
            delta = abs(audit[0]["loss"] - audit[1]["loss"])
            if not math.isclose(audit[0]["loss"], audit[1]["loss"], rel_tol=1e-3, abs_tol=1e-3):
                raise AssertionError(f"A/B loss changed unexpectedly: {rank}, {step}, {delta}")
            loss_differences.append(delta)
        checks.append(dict(rank=rank, exact_images=True, exact_rng=True, exact_sampler=True, exact_lr=True))
    timings = {}
    for mode in modes:
        text = (args.output / "logs" / f"{mode}.log").read_text()
        rows = []
        for line in text.splitlines():
            match = re.search(r"Iter \[(\d+)/(\d+)\].*?time: ([0-9.]+), data_time: ([0-9.]+)", line)
            if match and start + 10 < int(match[1]) < stop:
                rows.append(dict(step=int(match[1]), seconds=float(match[3]), data_seconds=float(match[4])))
        if len(rows) < 3:
            raise ValueError("Insufficient post-warmup timing windows")
        timings[mode] = dict(rows=rows, mean_seconds=statistics.mean(row["seconds"] for row in rows),
                             mean_data_seconds=statistics.mean(row["data_seconds"] for row in rows))
    speedup = timings["baseline"]["mean_seconds"] / timings["optimized"]["mean_seconds"]
    result = dict(status="passed" if speedup >= 1.05 else "no_material_speedup", world_size=8, arm=args.arm,
                  source=str(args.source), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  start_step=start, stop_step=stop, formal_updates_reused=False, rank_checks=checks,
                  baseline=args.baseline, compact_input=args.compact_input,
                  max_first_two_step_loss_abs_difference=max(loss_differences), timings=timings, speedup=speedup,
                  benchmark_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(args.output / "receipt.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
