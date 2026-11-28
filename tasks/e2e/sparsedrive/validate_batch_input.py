"""Validate native, camera-only and synchronous batch loading on both stages."""
import argparse
import copy
from functools import partial
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time

import cv2
import numpy as np
import torch

from validate_parallel_input import fingerprint, restore_rng, rng_state


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera-threads", type=int, default=8, choices=(4, 8))
    parser.add_argument("--batch-threads", type=int, default=4, choices=(2, 4))
    parser.add_argument("--compact-input", action="store_true")
    args = parser.parse_args()
    sys.path.insert(1, str(args.runtime.resolve()))
    from mmcv import Config
    from mmcv.parallel import collate
    from mmcv.utils import import_modules_from_strings
    from torch.utils.data import DataLoader
    from parallel_input import install as cameras
    from batch_input import install as batches
    from compact_input import install as compact

    cv2.setNumThreads(8)
    torch.set_num_threads(4)
    records, config_hashes = [], {}
    domain_counts = {"gt": 0, "virtual": 0}
    for arm in ("gt_only", "gt_virtual"):
        for stage in (1, 2):
            name = f"{arm}_stage{stage}_seed0.py"
            path = args.root / "configs" / name
            config_hashes[name] = digest(path)
            cfg = Config.fromfile(str(path))
            import_modules_from_strings(**cfg.custom_imports)
            from projects.mmdet3d_plugin.datasets.builder import custom_build_dataset
            from diffusiondrive_benchmark_plugin import DomainBalancedSequenceSampler
            dataset = custom_build_dataset(cfg.data.train)
            size = cfg.data.samples_per_gpu

            def make_loader(rank, sampler_state=None):
                sampler = DomainBalancedSequenceSampler(dataset, batch_size=size, world_size=8, rank=rank, seed=0)
                if sampler_state is not None:
                    sampler.load_state_dict(sampler_state)
                loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0,
                                    collate_fn=partial(collate, samples_per_gpu=size), pin_memory=False)
                return sampler, iter(loader)

            for rank in (0, 7):
                random.seed(75 + rank)
                np.random.seed(75 + rank)
                torch.manual_seed(75 + rank)
                initial = rng_state()
                outcomes = {}
                modes = [("native", 0, 0), ("camera_v1", 4, 0), ("batch", args.camera_threads, args.batch_threads)]
                if args.compact_input:
                    modes.append(("compact", args.camera_threads, args.batch_threads))
                for mode, ct, bt in modes:
                    cameras(ct)
                    batches(bt)
                    compact(mode == "compact")
                    sampler, iterator = make_loader(rank)
                    restore_rng(initial)
                    steps = []
                    for step in range(2):
                        start = time.perf_counter()
                        data = next(iterator)
                        seconds = time.perf_counter() - start
                        steps.append(dict(input_sha256=fingerprint(data), rng_sha256=fingerprint(rng_state()),
                                          sampler_sha256=fingerprint(sampler.state_dict()), seconds=seconds))
                        if step == 0:
                            resume_rng, resume_sampler = rng_state(), copy.deepcopy(sampler.state_dict())
                    restored_sampler, restored_iterator = make_loader(rank, resume_sampler)
                    restore_rng(resume_rng)
                    restored_data = next(restored_iterator)
                    restored = dict(input_sha256=fingerprint(restored_data), rng_sha256=fingerprint(rng_state()),
                                    sampler_sha256=fingerprint(restored_sampler.state_dict()))
                    if any(restored[key] != steps[1][key] for key in restored):
                        raise AssertionError(f"Batch-boundary restoration changed {name}, rank {rank}, {mode}")
                    outcomes[mode] = steps
                for step in range(2):
                    for key in ("input_sha256", "rng_sha256", "sampler_sha256"):
                        if len({values[step][key] for values in outcomes.values()}) != 1:
                            raise AssertionError(f"Changed {key}: {name}, rank {rank}, batch {step}")
                domain_counts["gt"] += 2 * size if arm == "gt_only" else size
                domain_counts["virtual"] += size if arm == "gt_virtual" else 0
                records.append(dict(config=name, rank=rank, batch_size=size, comparisons=outcomes))
            del dataset
    sources = ("parallel_input.py", "train_parallel_input.py", "validate_parallel_input.py", "run_experiment.py",
               "batch_input.py", "validate_batch_input.py", "compact_input.py")
    timings = {mode: statistics.mean(step["seconds"] for row in records for step in row["comparisons"][mode])
               for mode in ("native", "camera_v1", "batch", *(["compact"] if args.compact_input else []))}
    receipt = dict(status="passed", exact_inputs=True, exact_rng=True, exact_sampler=True, exact_resume=True,
                   samples=sum(domain_counts.values()), domains=domain_counts, records=records,
                   mean_batch_seconds=timings, camera_threads=args.camera_threads, batch_threads=args.batch_threads,
                   compact_input=args.compact_input,
                   runtime_manifest_sha256=digest(args.runtime / "runtime_manifest.json"),
                   config_sha256=config_hashes["gt_virtual_stage1_seed0.py"], config_hashes=config_hashes,
                   source_files={name: digest(Path(__file__).with_name(name)) for name in sources})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2)
    print("VALIDATION_JSON=" + json.dumps({k: v for k, v in receipt.items() if k != "records"}))


if __name__ == "__main__":
    main()
