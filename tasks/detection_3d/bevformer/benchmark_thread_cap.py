"""Resume the frozen benchmark with bounded OpenCV CPU parallelism only."""

import os
import json
import sys
import time
from pathlib import Path

import cv2


def main() -> None:
    root = Path(os.environ["BEVFORMER_ROOT"])
    sys.path.insert(0, str(root / "code"))
    import benchmark

    cv2.setNumThreads(1)
    original_batch = benchmark.FrozenFourCameraData.train_batch
    original_write = benchmark.write_json
    timing = {}
    checkpoint = Path(sys.argv[sys.argv.index("--resume") + 1])
    resume_step = json.loads((checkpoint / "manifest.json").read_text())["step"]
    first_batch = True

    def timed_batch(self, index, device):
        nonlocal first_batch
        start = time.monotonic()
        batch = original_batch(self, index, device)
        timing["input_seconds"] = time.monotonic() - start
        if first_batch:
            print(json.dumps(dict(event="first_resumed_batch", step=resume_step + 1,
                                  rank=int(os.environ["RANK"]), index=index,
                                  token=self.infos[index]["token"])), flush=True)
            first_batch = False
        return batch

    def write_status(path, value):
        if path.name == "status.json" and value.get("stage") == "training":
            value = dict(value, **timing, runtime_revision="opencv_threads_1")
        original_write(path, value)

    benchmark.FrozenFourCameraData.train_batch = timed_batch
    benchmark.write_json = write_status
    print("RUNTIME_REVISION opencv_threads_1 frozen_model_data_optimizer_rng", flush=True)
    benchmark.main()


if __name__ == "__main__":
    main()
