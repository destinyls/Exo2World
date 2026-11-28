"""Eight-device native-image smoke, explicitly not full validation or training.

Use native_qualify for train 2 -> resume 4; this entry adds eight causal
predictions and projection/tensor checks, not a model-quality evaluation.
"""
import argparse
import importlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .fourcam import FourCameraData
from .image_protocol import NATIVE, image_spec, runtime_protocol
from .native_qualify import seed, write
from .protocol import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--infos', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rank, world, device = (int(os.environ[k]) for k in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'))
    if world != 8 or runtime_protocol() != NATIVE:
        raise ValueError('Native-resolution probe requires eight ranks and explicit v2 runtime')
    manifest = json.loads((args.checkpoint / 'manifest.json').read_text())
    if (manifest['status'] != 'complete' or manifest['step'] != 4
            or manifest['contract']['protocol'] != NATIVE
            or manifest['contract']['runtime_sha256'] != sha256(Path('runtime_manifest.json'))):
        raise ValueError('Wrong native-resolution full-state checkpoint')
    torch.cuda.set_device(device)
    dist.init_process_group('nccl')
    seed(0)
    adapter = importlib.import_module('adapter')
    model, _ = adapter.build_model()
    model.load_state_dict(torch.load(args.checkpoint / 'model.pth', map_location='cpu', weights_only=False))
    model = model.cuda(device).eval()
    data = FourCameraData(args.infos / 'gt_val.pkl')
    frame, meta = data.frame(rank)
    assert tuple(frame.shape) == (4, 3, 704, 1280)
    for camera, projection in zip(data.rows[rank]['cams'].values(), meta['lidar2img']):
        k, extrinsic = np.eye(4), np.eye(4)
        k[:3, :3] = camera['cam_intrinsic']
        extrinsic[:3, :3] = camera['sensor2lidar_rotation']
        extrinsic[:3, 3] = camera['sensor2lidar_translation']
        np.testing.assert_array_equal(projection, (k @ np.linalg.inv(extrinsic)).astype(np.float32))
    with torch.no_grad():
        prediction = adapter.predict(model, data, rank, device)
    if prediction.shape != (6, 2) or not torch.isfinite(prediction).all():
        raise ValueError('Non-finite or incorrectly shaped native-image prediction')
    write(args.output / f'rank_{rank}.json', dict(status='passed', rank=rank,
          token=data.rows[rank]['token'], image_shape=list(frame.shape), identity_projection=True,
          prediction=prediction.tolist(), peak_allocated_bytes=torch.cuda.max_memory_allocated(device)))
    dist.barrier()
    if rank == 0:
        write(args.output / 'receipt.json', dict(status='passed', image_protocol=NATIVE,
              image_geometry=image_spec(NATIVE), world_size=world, predictions=world,
              scope='bounded tensor/projection/train/recovery/prediction smoke, not full validation',
              full_validation_tested=False, formal_training_started=False))
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
