"""Build the original GaussianFormer operators in an isolated source copy."""

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

from tasks.occupancy_prediction.common.distributed import rank_zero


def hip_source_compat(package):
    """Port obsolete CUDA headers inside a private build tree, not upstream."""
    replacements = {
        '#include "device_launch_parameters.h"': '#include <hip/hip_runtime.h>',
        '#include <THC/THCAtomics.cuh>': '#include <ATen/cuda/Atomic.cuh>',
        # These kernels use only this_grid().thread_rank(), not group reduction.
        '#include <cooperative_groups/reduce.h>': '',
        '__global__ void deformable_aggregation_kernel(': '__global__ __launch_bounds__(512) void deformable_aggregation_kernel(',
        '__global__ void deformable_aggregation_grad_kernel(': '__global__ __launch_bounds__(512) void deformable_aggregation_grad_kernel(',
    }
    changed = {}
    for path in Path(package).rglob("*"):
        if path.suffix not in {".h", ".cuh", ".cu", ".cpp"}:
            continue
        original = path.read_text()
        updated = original
        for old, new in replacements.items():
            updated = updated.replace(old, new)
        # NVCC accepts split launch tokens; HIP clang and Torch hipify require <<< >>>.
        updated = re.sub(r"<<\s+<", "<<<", updated)
        updated = re.sub(r">>\s+>", ">>>", updated)
        if updated != original:
            path.write_text(updated)
            changed[str(path.relative_to(package))] = hashlib.sha256(updated.encode()).hexdigest()
    return changed


def build(root, work):
    receipts = _build(root, work)
    sys.path.insert(0, str(Path(root) / "model/head/localagg"))
    return receipts


@rank_zero
def _build(root, work):
    import torch
    from torch.utils.cpp_extension import load

    root, work = Path(root), Path(work)
    work.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MAX_JOBS", "2")
    aggregation = root / "model/head/localagg"
    header = aggregation / "src/config.h"
    text = header.read_text()
    if text.count("#define NUM_CHANNELS 18") != 1:
        raise ValueError("Unexpected GaussianFormer aggregation ABI")
    header.write_text(text.replace("#define NUM_CHANNELS 18", "#define NUM_CHANNELS 17"))
    specs = [
        ("_C", aggregation,
         ["src/aggregator_impl.cu", "src/forward.cu", "src/backward.cu", "local_aggregate.cu", "ext.cpp"],
         aggregation / "local_aggregate"),
        ("deformable_aggregation_ext", root / "model/encoder/gaussian_encoder/ops",
         ["src/deformable_aggregation.cpp", "src/deformable_aggregation_cuda.cu"],
         root / "model/encoder/gaussian_encoder/ops"),
    ]
    receipts = []
    for name, package, names, destination in specs:
        build_dir = work / name
        build_dir.mkdir()
        sources = [package / relative for relative in names]
        identity = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        compatibility = {}
        if torch.version.hip:
            compatibility = hip_source_compat(package)
            # cpp_extension's source-only pass does not convert included headers.
            from torch.utils.hipify import hipify_python
            converted = hipify_python.hipify(project_directory=str(package), output_directory=str(package),
                                             includes=["*"], is_pytorch_extension=True, show_detailed=True)
            # Native relative includes may retain their original header names.
            # Both names must resolve to converted headers inside this private copy.
            for original, result in converted.items():
                original = Path(original)
                generated = Path(result.hipified_path) if result.hipified_path else None
                if (original.is_relative_to(package) and original.suffix in {".h", ".cuh", ".hpp"}
                        and generated and generated != original and generated.is_file()):
                    shutil.copy2(generated, original)
        extension = load(name, [str(p) for p in sources], build_directory=str(build_dir),
                         extra_cflags=["-DWITH_CUDA"], verbose=True)
        shutil.copy2(extension.__file__, destination / Path(extension.__file__).name)
        receipt = dict(name=name, torch=torch.__version__, hip=torch.version.hip,
                       cuda=torch.version.cuda, classes=17, sources=identity,
                       hip_compatibility=compatibility,
                       extension_sha256=hashlib.sha256(Path(extension.__file__).read_bytes()).hexdigest())
        (build_dir / "receipt.json").write_text(json.dumps(receipt, indent=2))
        receipts.append(receipt)
    init = aggregation / "local_aggregate/__init__.py"
    init.write_text(init.read_text() + "\nGENIEDRIVE_NUM_CHANNELS = 17\n")
    return receipts
