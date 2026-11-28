"""Build the two distinct native height-family pooling operators in an isolated cache."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from ..common.model_profiles import profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("bevheight_plus", "bevheight"), required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from torch.utils.cpp_extension import load

    if args.model == "bevheight_plus":
        package = profile(args.model).root() / "nuscense_bevheight_plus/mmdet3d/ops/bev_pool_v2"
        names, extension_name = ("bev_pool.cpp", "bev_pool_cuda.cu"), "bev_pool_v2_ext"
    else:
        package = profile(args.model).root() / "ops/voxel_pooling"
        names, extension_name = ("voxel_pooling_forward.cpp", "voxel_pooling_forward_cuda.cu"), "voxel_pooling_ext"
    sources = [package / "src" / name for name in names]
    args.build_dir.mkdir(parents=True, exist_ok=True)
    build_sources = args.build_dir.resolve() / "sources"
    build_sources.mkdir(exist_ok=True)
    for source in sources:
        shutil.copy2(source, build_sources / source.name)
    os.environ.setdefault("MAX_JOBS", "2")
    extension = load(extension_name, [str(build_sources / name) for name in names],
                     build_directory=str(args.build_dir.resolve()), verbose=True)
    target = package / Path(extension.__file__).name
    shutil.copy2(extension.__file__, target)
    record = dict(model=args.model, torch=torch.__version__, cuda=torch.version.cuda, hip=torch.version.hip,
                  extension=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                  sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (args.build_dir / "build_receipt.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
