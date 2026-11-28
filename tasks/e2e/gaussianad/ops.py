"""Compile GaussianAD native operators in a private runtime, retaining 18 classes."""
import hashlib
import json
import os
import re
import shutil
from pathlib import Path


def hip_source_compat(package):
    replacements = {
        '#include "device_launch_parameters.h"': '#include <hip/hip_runtime.h>',
        '#include <THC/THCAtomics.cuh>': '#include <ATen/cuda/Atomic.cuh>',
        '#include <cooperative_groups/reduce.h>': '',
        '__global__ void deformable_aggregation_kernel(': '__global__ __launch_bounds__(512) void deformable_aggregation_kernel(',
        '__global__ void deformable_aggregation_grad_kernel(': '__global__ __launch_bounds__(512) void deformable_aggregation_grad_kernel(',
    }
    for path in package.rglob('*'):
        if path.suffix not in {'.h', '.hpp', '.cuh', '.cu', '.cpp'}:
            continue
        text = path.read_text()
        for before, after in replacements.items():
            text = text.replace(before, after)
        text = re.sub(r'<<\s+<', '<<<', text)
        path.write_text(re.sub(r'>>\s+>', '>>>', text))


def build(root, work, reuse=None):
    import torch
    from torch.utils.cpp_extension import load
    root, work = Path(root).resolve(), Path(work).resolve()
    work.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('MAX_JOBS', '2')
    specs = [
        ('_C', 'model/head/localagg', ['src/aggregator_impl.cu', 'src/forward.cu',
         'src/backward.cu', 'local_aggregate.cu', 'ext.cpp'], 'model/head/localagg/local_aggregate'),
        ('deformable_aggregation_ext', 'model/encoder/gaussian_encoder/ops',
         ['src/deformable_aggregation.cpp', 'src/deformable_aggregation_cuda.cu'],
         'model/encoder/gaussian_encoder/ops'),
        ('iou3d_nms_cuda', 'model/ops/iou3d_nms', ['src/iou3d_nms_api.cpp',
         'src/iou3d_nms.cpp', 'src/iou3d_cpu.cpp', 'src/iou3d_nms_kernel.cu'], 'model/ops/iou3d_nms'),
        ('roiaware_pool3d_cuda', 'model/ops/roiaware_pool3d',
         ['src/roiaware_pool3d.cpp', 'src/roiaware_pool3d_kernel.cu'], 'model/ops/roiaware_pool3d'),
    ]
    if '#define NUM_CHANNELS 18' not in (root / 'model/head/localagg/src/config.h').read_text():
        raise ValueError('GaussianAD requires the native 18-channel aggregation ABI')
    receipts = []
    for name, relative, names, destination in specs:
        package = work / (name.replace('cuda', 'device') + '_sources')
        shutil.copytree(root / relative, package)
        identity = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in package.rglob('*') if p.suffix in {'.py', '.cpp', '.cu', '.h', '.cuh', '.hpp'}}
        prior = Path(reuse) / name if reuse else None
        if prior and (prior / 'receipt.json').is_file():
            receipt = json.loads((prior / 'receipt.json').read_text())
            binary = prior / (name + '.so')
            if (receipt['sources'] == identity and receipt['torch'] == torch.__version__
                    and receipt['hip'] == torch.version.hip and receipt['num_classes'] == 18
                    and hashlib.sha256(binary.read_bytes()).hexdigest() == receipt['extension_sha256']):
                shutil.copy2(binary, root / destination / binary.name)
                directory = work / name
                directory.mkdir()
                shutil.copy2(binary, directory / binary.name)
                (directory / 'receipt.json').write_text(json.dumps(receipt, indent=2))
                receipts.append(receipt)
                continue
        if torch.version.hip:
            hip_source_compat(package)
            from torch.utils.hipify import hipify_python
            converted = hipify_python.hipify(project_directory=str(package), output_directory=str(package),
                                             includes=['*'], is_pytorch_extension=True)
            for original, result in converted.items():
                original = Path(original)
                generated = Path(result.hipified_path) if result.hipified_path else None
                if (original.is_relative_to(package) and original.suffix in {'.h', '.cuh', '.hpp'}
                        and generated and generated != original and generated.is_file()):
                    shutil.copy2(generated, original)
        directory = work / name
        directory.mkdir()
        extension = load(name, [str(package / p) for p in names], build_directory=str(directory),
                         extra_cflags=['-DWITH_CUDA'], extra_include_paths=[str(package / 'src')], verbose=True)
        shutil.copy2(extension.__file__, root / destination / Path(extension.__file__).name)
        receipt = dict(name=name, sources=identity, num_classes=18, torch=torch.__version__,
                       hip=torch.version.hip, cuda=torch.version.cuda,
                       extension_sha256=hashlib.sha256(Path(extension.__file__).read_bytes()).hexdigest())
        (directory / 'receipt.json').write_text(json.dumps(receipt, indent=2))
        receipts.append(receipt)
    (work / 'receipt.json').write_text(json.dumps(dict(status='complete', operators=receipts), indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', required=True)
    parser.add_argument('--reuse')
    args = parser.parse_args()
    build(Path(__file__).parent, args.work, args.reuse)
