"""Build the native BEVPoolv2 extension against the active Torch CUDA/HIP ABI."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from torch.utils.cpp_extension import load

    package = Path(__file__).parent / "upstream/mmdet3d/ops/bev_pool_v2"
    sources = [package / "src/bev_pool.cpp", package / "src/bev_pool_cuda.cu"]
    args.build_dir.mkdir(parents=True, exist_ok=True)
    build_sources = args.build_dir.resolve() / "sources"
    build_sources.mkdir(exist_ok=True)
    for source in sources:
        shutil.copy2(source, build_sources / source.name)
    os.environ.setdefault("MAX_JOBS", "2")
    # HIP conversion creates sibling files; keep generated code out of the source manifest.
    extension = load("bev_pool_v2_ext", [str(build_sources / p.name) for p in sources],
                     build_directory=str(args.build_dir.resolve()), verbose=True)
    target = package / Path(extension.__file__).name
    shutil.copy2(extension.__file__, target)
    record = dict(torch=torch.__version__, cuda=torch.version.cuda, hip=torch.version.hip,
                  extension=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                  sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (args.build_dir / "build_receipt.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
