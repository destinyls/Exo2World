"""One genuine full-graph update and causal prediction before eight-rank tests."""
import argparse
import json
import time
import traceback
from pathlib import Path

import adapter
import torch
from e2e_common.fourcam import FourCameraData
from e2e_common.native_qualify import seed, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--infos', type=Path, default=Path('/frozen_infos/gt_train.pkl'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = dict(status='running', started=time.time(), qualification_only=True, world_size=1)
    write(args.output / 'receipt.json', receipt)
    try:
        torch.cuda.set_device(0)
        from compat import check_dcn, check_voxelization
        receipt['dcn'] = check_dcn()
        receipt['voxelization'] = check_voxelization()
        seed(0)
        data = FourCameraData(args.infos)
        index = next(i for i in range(len(data.rows)) if adapter.eligible(data, i))
        print('building full model', flush=True)
        model, config = adapter.build_model()
        model.cuda().train()
        optimizer = adapter.build_optimizer(model, config)
        print('reading real labels', flush=True)
        sample = adapter.train_inputs(data, index, 0)
        print('full forward', flush=True)
        losses = model(**sample)
        if not all(torch.isfinite(v).all() for v in losses.values()):
            raise FloatingPointError('Nonfinite native objective')
        total = sum(losses.values())
        print('full backward', {k: float(v.detach()) for k, v in losses.items()}, flush=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 35, error_if_nonfinite=True)
        components = {}
        for name in ('img_backbone', 'lifter', 'encoder', 'temporal_encoder', 'decoder', 'planner_head', 'head'):
            grads = [p.grad for p in getattr(model.native, name).parameters() if p.grad is not None]
            components[name] = sum(float(g.detach().square().sum()) for g in grads) ** .5
        if not all(value > 0 for value in components.values()):
            raise RuntimeError(f'Missing full-model gradients: {components}')
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        print('causal prediction', flush=True)
        model.eval()
        with torch.no_grad():
            prediction = adapter.predict(model, data, index, 0)
        if prediction.shape != (6, 2) or not torch.isfinite(prediction).all():
            raise ValueError('Invalid planning output')
        torch.cuda.synchronize()
        receipt.update(status='passed', token=data.rows[index]['token'], image_shape=list(sample['img'].shape),
                       losses={k:float(v.detach()) for k,v in losses.items()}, gradient_norm=float(norm),
                       component_gradient_norms=components, prediction=prediction.tolist(),
                       max_memory_bytes=torch.cuda.max_memory_allocated(), torch=torch.__version__, hip=torch.version.hip)
    except Exception as error:
        receipt.update(status='failed', error=f'{type(error).__name__}: {error}')
        (args.output / 'traceback.txt').write_text(traceback.format_exc())
        traceback.print_exc()
    receipt['finished'] = time.time()
    write(args.output / 'receipt.json', receipt)
    print(json.dumps(receipt), flush=True)
    return 0 if receipt['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
