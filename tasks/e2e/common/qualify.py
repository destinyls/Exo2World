"""Run bounded native eight-device qualification, never a formal experiment."""
import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .image_protocol import image_spec, runtime_protocol
from .protocol import sha256, validate_infos


def stages(root, arm):
    base = Path(root) / arm
    return [
        ('train', ['--mode', 'train', '--stop', '2']),
        ('resume', ['--mode', 'train', '--stop', '4', '--resume', str(base / 'train/full_iter_000002')]),
        ('val', ['--mode', 'evaluate', '--resume', str(base / 'resume/full_iter_000004')]),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--infos', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--master-port', type=int, default=29661)
    args = parser.parse_args()
    import torch
    if torch.cuda.device_count() != 8:
        raise ValueError('Expose exactly eight reserved devices to this isolated process')
    if not 1024 <= args.master_port <= 65535:
        raise ValueError('Invalid rendezvous port')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)

    def write(name, value):
        path = root / name
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)

    status = dict(status='running', started=time.time(), qualification_only=True,
                  formal_training_started=False, test_used=False,
                  image_protocol=runtime_protocol(), image_geometry=image_spec(runtime_protocol()),
                  runtime_sha256=sha256(Path('runtime_manifest.json')))
    write('status.json', status)
    try:
        packages = {}
        for name in ('torch', 'torchvision', 'mmcv', 'mmcv-full', 'mmengine', 'mmdet', 'mmsegmentation', 'mmdet3d'):
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = None
        write('environment.json', dict(python=sys.version, packages=packages,
              hip=torch.version.hip, cuda=torch.version.cuda,
              devices=[str(torch.cuda.get_device_properties(i)) for i in range(8)],
              runtime_manifest_sha256=sha256(Path('runtime_manifest.json'))))
        write('infos_validation.json', validate_infos(args.infos))
        for arm in ('gt_only', 'gt_virtual'):
            for phase, extra in stages(root, arm):
                output = root / arm / phase
                output.mkdir(parents=True)
                command = [sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', '--nproc_per_node=8',
                           '--master_addr=127.0.0.1', f'--master_port={args.master_port}',
                           '--module', 'e2e_common.native_qualify', '--arm', arm,
                           '--infos', str(args.infos.resolve()), '--output', str(output), *extra]
                write('status.json', dict(status, arm=arm, phase=phase, updated=time.time()))
                started = time.time()
                with (output / 'launcher.log').open('x') as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
                receipt = dict(command=command, returncode=result.returncode, started=started, finished=time.time())
                write(f'{arm}_{phase}.exit.json', receipt)
                print(json.dumps(dict(arm=arm, phase=phase, **receipt)), flush=True)
                if result.returncode:
                    raise RuntimeError(f'{arm}/{phase} failed; see {output}/launcher.log')
        status.update(status='passed', full_validation_tested=True, checkpoint_recovery_tested=True,
                      world_size=8, arms=['gt_only', 'gt_virtual'])
    except Exception as error:
        status.update(status='failed', error=f'{type(error).__name__}: {error}')
    finally:
        status['finished'] = time.time()
        write('status.json', status)
        print(json.dumps(status), flush=True)
    return 0 if status['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
