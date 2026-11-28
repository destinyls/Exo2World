"""Check complete input/RNG equivalence and paired CPU timings on real samples."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np
import torch


def fingerprint(value) -> str:
    from mmcv.parallel import DataContainer
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, DataContainer):
            visit(item.data)
        elif torch.is_tensor(item):
            visit(item.detach().cpu().numpy())
        elif isinstance(item, np.ndarray):
            digest.update(str((item.dtype, item.shape)).encode())
            digest.update(np.ascontiguousarray(item).tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(str((type(item).__name__, len(item))).encode())
            for part in item:
                visit(part)
        elif item is None or isinstance(item, (str, int, float, bool, np.generic)):
            digest.update(repr(item).encode())
        else:
            raise TypeError(f"Unhandled input type {type(item)}")

    visit(value)
    return digest.hexdigest()


def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def restore_rng(state) -> None:
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-domain", type=int, default=12)
    args = parser.parse_args()
    sys.path.insert(1, str(args.runtime.resolve()))
    from mmcv import Config
    from mmcv.utils import import_modules_from_strings
    from parallel_input import install
    cfg = Config.fromfile(args.config)
    import_modules_from_strings(**cfg.custom_imports)
    from projects.mmdet3d_plugin.datasets.builder import custom_build_dataset
    dataset = custom_build_dataset(cfg.data.train)
    domains = {"gt": [], "virtual": []}
    for index, info in enumerate(dataset.data_infos):
        camera = next(iter(info["cams"].values()))
        domain = "virtual" if "virtual_vehicle" in camera["data_path"] else "gt"
        domains[domain].append(index)
    if not all(domains.values()):
        raise ValueError("Both GT and Virtual samples are required")
    selected = [(domain, indices[i]) for domain, indices in domains.items()
                for i in np.linspace(0, len(indices) - 1, args.samples_per_domain, dtype=int)]
    random.seed(71)
    np.random.seed(71)
    torch.manual_seed(71)
    records = []
    for ordinal, (domain, index) in enumerate(selected):
        before = rng_state()
        outputs, after, times = {}, {}, {}
        order = (0, 4, 2) if ordinal % 2 else (2, 4, 0)
        for threads in order:
            install(threads)
            restore_rng(before)
            start = time.perf_counter()
            data = dataset[index]
            times[threads] = time.perf_counter() - start
            outputs[threads] = fingerprint(data)
            after[threads] = rng_state()
        if len(set(outputs.values())) != 1:
            raise AssertionError(f"Input tensor/metadata mismatch: {domain} {index}")
        rng_hash = [fingerprint(state) for state in after.values()]
        if len(set(rng_hash)) != 1:
            raise AssertionError(f"Random stream changed: {domain} {index}")
        restore_rng(after[0])
        records.append(dict(domain=domain, index=index, output_sha256=outputs[0],
                            rng_sha256=rng_hash[0], seconds=times))
    install(0)
    timings = {threads: statistics.mean(r["seconds"][threads] for r in records) for threads in (0, 2, 4)}
    receipt = dict(status="passed", samples=len(records), domains={k: sum(r["domain"] == k for r in records) for k in domains},
                   exact_inputs=True, exact_rng=True, mean_seconds=timings, samples_detail=records,
                   config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                   runtime_manifest_sha256=hashlib.sha256((args.runtime / "runtime_manifest.json").read_bytes()).hexdigest(),
                   source_files={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ("parallel_input.py", "train_parallel_input.py", "validate_parallel_input.py", "run_experiment.py")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2)
    print("VALIDATION_JSON=" + json.dumps({k: v for k, v in receipt.items() if k != "samples_detail"}))


if __name__ == "__main__":
    main()
