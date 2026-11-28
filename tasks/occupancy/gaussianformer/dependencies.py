"""Build MMCV 2.0.1 for the isolated Torch 2.x HIP environment."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from ..common.compat import prepare


def half_compat(root):
    path = root / "mmcv/ops/csrc/common/cuda/carafe_cuda_kernel.cuh"
    old = "__PHALF(val) += __shfl_down(val, offset);"
    new = "__PHALF(val) += __shfl_down(static_cast<__half>(__PHALF(val)), offset);"
    before = path.read_text()
    if old not in before and before.count(new) == 1:
        return
    assert before.count(old) == 1, "Unexpected MMCV CARAFE source"
    after = before.replace(old, new)
    path.write_text(after)
    receipt = root / "compatibility.json"
    records = json.loads(receipt.read_text())
    records.append(dict(path=str(path.relative_to(root)), before=hashlib.sha256(before.encode()).hexdigest(),
                        after=hashlib.sha256(after.encode()).hexdigest()))
    receipt.write_text(json.dumps(records, indent=2))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--resume-build", action="store_true",
                        help="Reuse this task's failed private build, never an installed environment")
    args = parser.parse_args()
    if args.resume_build:
        root = args.work
        records = json.loads((root / "compatibility.json").read_text())
        assert records[0]["path"] == "setup.py"
        assert hashlib.sha256((root / "setup.py").read_bytes()).hexdigest() == records[0]["after"]
    else:
        root = prepare(args.source, args.work, {"setup.py": [
            ("-std=c++14", "-std=c++17", 5),
        ]})
    half_compat(root)
    jobs = int(os.environ.get("OCC_BUILD_JOBS", "4"))
    if not 1 <= jobs <= 16:
        raise ValueError("OCC_BUILD_JOBS must be between 1 and 16")
    environment = dict(os.environ, MMCV_WITH_OPS="1", FORCE_CUDA="1", MAX_JOBS=str(jobs))
    subprocess.run([sys.executable, "-m", "pip", "install", "-v", "--no-deps",
                    "--no-build-isolation", "."], cwd=root, env=environment, check=True)


if __name__ == "__main__":
    main()
