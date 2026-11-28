"""Compare OpenCV thread counts on real inputs without using an accelerator."""

import argparse
import hashlib
import json
import pickle
import random
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from bootstrap import model_config, register
from data import FrozenFourCameraData


def fingerprint(batch: dict) -> str:
    digest = hashlib.sha256()
    for tensor in (batch["img"], batch["gt_bboxes_3d"][0].tensor,
                   batch["gt_labels_3d"][0]):
        digest.update(tensor.numpy().tobytes())
    digest.update(pickle.dumps(batch["img_metas"]))
    digest.update(pickle.dumps((random.getstate(), np.random.get_state())))
    digest.update(torch.get_rng_state().numpy().tobytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--infos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    register()
    cfg = model_config()
    original = cv2.getNumThreads()
    records = []
    for domain in ("gt", "virtual"):
        data = FrozenFourCameraData(args.infos / f"{domain}_train.pkl", cfg)
        reference = {}
        for threads in (original, 1, 2, 4):
            cv2.setNumThreads(threads)
            times = []
            for index in (2, 37, 126, 1001, 5003, 7777):
                random.seed(index)
                np.random.seed(index)
                torch.manual_seed(index)
                begun = time.monotonic()
                batch = data.train_batch(index, "cpu")
                elapsed = time.monotonic() - begun
                signature = fingerprint(batch)
                if threads == original:
                    reference[index] = signature
                elif signature != reference[index]:
                    raise RuntimeError(f"Input/RNG mismatch: {domain}/{index}/{threads}")
                times.append(elapsed)
                del batch
            row = dict(domain=domain, threads=threads, seconds=times,
                       median_seconds=statistics.median(times), exact_input_rng_match=True)
            records.append(row)
            print(json.dumps(row), flush=True)
        del data
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(dict(status="complete", device="cpu", records=records), stream, indent=2)


if __name__ == "__main__":
    main()
