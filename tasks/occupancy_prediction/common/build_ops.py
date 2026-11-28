"""Build the pinned native BEVPoolv2 against this process's Torch/HIP ABI."""

import hashlib
import json
import os
import shutil
from pathlib import Path

from .distributed import rank_zero


@rank_zero
def build_bev_pool(root, build_directory, package_path="mmdet3d/ops/bev_pool_v2",
                   extension_name="bev_pool_v2_ext"):
    import torch
    from torch.utils.cpp_extension import load
    package = Path(root) / package_path
    sources = [package / "src/bev_pool.cpp", package / "src/bev_pool_cuda.cu"]
    build = Path(build_directory).resolve()
    build.mkdir(parents=True, exist_ok=False)
    source_copy = build / "sources"
    source_copy.mkdir()
    for source in sources:
        shutil.copy2(source, source_copy / source.name)
    os.environ.setdefault("MAX_JOBS", "2")
    extension = load(extension_name, [str(source_copy / p.name) for p in sources],
                     build_directory=str(build), verbose=True)
    destination = package / Path(extension.__file__).name
    shutil.copy2(extension.__file__, destination)
    receipt = dict(torch=torch.__version__, hip=torch.version.hip, cuda=torch.version.cuda,
                   extension_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                   sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (build / "build_receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt
