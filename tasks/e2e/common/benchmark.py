"""Eight-rank, bounded throughput comparison; never launches formal training."""
import argparse
import hashlib
import importlib
import os
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .fourcam import FourCameraData
from .native_qualify import seed, write
from .pipeline import training_batches
from .protocol import sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--infos', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['baseline', 'prefetch_bucket_view', 'prefetch'], required=True)
    parser.add_argument('--numerical-receipts', type=Path)
    parser.add_argument('--qualified-runtime', type=Path)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--measured', type=int, default=6)
    args = parser.parse_args()
    if not 2 <= args.warmup <= 4 or not 4 <= args.measured <= 12:
        raise ValueError('Only a bounded performance comparison is supported')
    rank, world, device = (int(os.environ[k]) for k in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'))
    if world != 8:
        raise ValueError('This comparison requires eight ranks')
    if (args.output / f'rank_{rank}.json').exists():
        raise FileExistsError('Preserve previous performance results')
    if bool(args.numerical_receipts) != bool(args.qualified_runtime):
        parser.error('Supply both --numerical-receipts and --qualified-runtime')
    if args.mode == 'prefetch' and not args.numerical_receipts:
        parser.error('Prefetch-only mode requires passed numerical receipts')
    if args.mode == 'prefetch_bucket_view' and args.numerical_receipts:
        parser.error('Qualified profile does not enable untested bucket views')
    stack = ExitStack()
    contract = profile = None
    if args.numerical_receipts:
        from .qualified_numerics import QualifiedNumerics, load_contract
        contract = load_contract(args.numerical_receipts, args.qualified_runtime)
        profile = stack.enter_context(QualifiedNumerics(contract))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl')
    adapter = importlib.import_module('adapter')
    data = FourCameraData(args.infos / 'mixed_train.pkl')
    virtual = set(FourCameraData(args.infos / 'virtual_train.pkl').lookup)
    want_virtual = rank >= world // 2
    pool = [i for i, row in enumerate(data.rows)
            if ((row['scene_token'], int(row['timestamp'])) in virtual) == want_virtual
            and np.asarray(row['gt_ego_fut_masks']).all() and adapter.eligible(data, i)]
    count = args.warmup + args.measured
    if len(pool) < world * count:
        raise ValueError('Insufficient eligible samples')
    indices = [pool[step * world + rank] for step in range(count)]
    # Warm identical image/target file caches before either timed mode. This also
    # records the exact input images without copying them back during timing.
    fingerprints = []
    for index in indices:
        sample = adapter.train_inputs(data, index, device)
        image = sample['img'] if 'img' in sample else sample['img_inputs'][0]
        fingerprints.append(hashlib.sha256(image.detach().cpu().contiguous().numpy().tobytes()).hexdigest())
        del sample, image
    torch.cuda.synchronize()
    seed(0)
    model, optimizer_config = adapter.build_model()
    model = model.cuda(device)
    if profile is not None:
        profile.model_ready(model, torch.device('cuda', device))
    if hasattr(adapter, 'build_optimizer'):
        build_optimizer = adapter.build_optimizer
    else:
        from mmcv.runner import build_optimizer
    optimizer = build_optimizer(model, optimizer_config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=count)
    optimized = args.mode != 'baseline'
    ddp = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[device], find_unused_parameters=True,
        gradient_as_bucket_view=args.mode == 'prefetch_bucket_view')
    ddp.train()
    seed(rank)
    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    if rank == 0:
        print(f'PERF_READY mode={args.mode} updates={count}', flush=True)
    records = []
    with training_batches(adapter, data, indices, device, prefetch=2 if optimized else 0) as batches:
        batches = iter(batches)
        for step, index in enumerate(indices):
            torch.cuda.synchronize()
            if step == args.warmup:
                dist.barrier()
                measured_start = time.perf_counter()
            started = time.perf_counter()
            sample = next(batches)
            torch.cuda.synchronize()
            prepared = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            losses = ddp(return_loss=True, **sample)
            terms = {k: (sum(v) if isinstance(v, (list, tuple)) else v).mean()
                     for k, v in losses.items() if 'loss' in k}
            loss = sum(terms.values())
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite native loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 35, error_if_nonfinite=True)
            if not norm > 0:
                raise RuntimeError('Zero gradient')
            optimizer.step()
            scheduler.step()
            torch.cuda.synchronize()
            ended = time.perf_counter()
            records.append(dict(step=step + 1, token=data.rows[index]['token'],
                                loss=float(loss.detach()), gradient_norm=float(norm),
                                lr=[g['lr'] for g in optimizer.param_groups],
                                losses={k: float(v.detach()) for k, v in terms.items()},
                                input_wait_seconds=prepared-started,
                                compute_seconds=ended-prepared, seconds=ended-started))
            if rank == 0 and (step + 1) % 2 == 0:
                print(f'PERF_STEP {step+1}/{count} loss={records[-1]["loss"]:.6f}', flush=True)
            del sample, losses, terms, loss, norm
        elapsed = time.perf_counter() - measured_start
    record = dict(status='complete', mode=args.mode, rank=rank, world_size=world,
                  global_batch=8, gt_virtual_ratio='4:4', warmup=args.warmup,
                  measured_updates=args.measured, measured_seconds=elapsed,
                  input_sha256=fingerprints, records=records,
                  peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  runtime_sha256=sha256(Path('runtime_manifest.json')),
                  infos_sha256=sha256(args.infos / 'mixed_train.pkl'),
                  torch=torch.__version__, hip=torch.version.hip,
                  accelerator=torch.cuda.get_device_name(device),
                  gradient_as_bucket_view=args.mode == 'prefetch_bucket_view', prefetch=2 if optimized else 0,
                  numerical_parent_sha256=contract['runtime_sha256'] if contract else None,
                  precision='unchanged native FP32', formal_training=False)
    write(args.output / f'rank_{rank}.json', record)
    gathered = [None] * world
    dist.all_gather_object(gathered, record)
    if rank == 0:
        slowest = max(item['measured_seconds'] for item in gathered)
        write(args.output / 'summary.json', dict(
            status='complete', mode=args.mode, world_size=world, global_batch=8,
            measured_updates=args.measured, wall_seconds=slowest,
            seconds_per_update=slowest/args.measured,
            samples_per_second=world*args.measured/slowest,
            peak_allocated_gib=max(item['peak_allocated_gib'] for item in gathered),
            scope='warm-cache short native Mixed benchmark; not convergence or formal training'))
    dist.barrier()
    dist.destroy_process_group()
    stack.close()


if __name__ == '__main__':
    main()
