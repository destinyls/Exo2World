"""Bounded, fixed-state native probes separating prefetch from DDP layout."""
import argparse
import copy
import hashlib
import importlib
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .fourcam import FourCameraData
from .native_qualify import rng, seed, write
from .pipeline import training_batches
from .protocol import sha256


def digest(value):
    result = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            result.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            result.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            result.update(str((item.dtype, item.shape)).encode())
            result.update(item.tobytes() if not item.dtype.hasobject else repr(item.tolist()).encode())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                result.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            for part in item:
                visit(part)
        elif hasattr(item, 'tensor'):
            visit(item.tensor)
        elif hasattr(item, 'features') and hasattr(item, 'indices'):
            visit((item.features, item.indices))
        else:
            result.update(repr(item).encode())

    visit(value)
    return result.hexdigest()


def difference(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError('Tensor names changed')
    failed, maximum, squared, scale, changed = [], 0., 0., 0., []
    for name, value in actual.items():
        target = expected[name]
        if value.shape != target.shape or value.dtype != target.dtype:
            raise ValueError(f'Tensor contract changed: {name}')
        if not torch.isfinite(value).all() or not torch.isfinite(target).all():
            raise FloatingPointError(f'Nonfinite comparison tensor: {name}')
        error = (value.double()-target.double()).abs()
        peak = float(error.max()) if error.numel() else 0.
        maximum = max(maximum, peak)
        if peak:
            changed.append((peak, name))
        squared += float(error.square().sum())
        scale += float(target.double().square().sum())
        if not torch.allclose(value, target, rtol=1e-4, atol=1e-5):
            failed.append(name)
    return dict(passed=not failed, failed_count=len(failed), failed_names=failed[:20],
                maximum_absolute_error=maximum, relative_l2=(squared/max(scale, 1e-30))**.5,
                largest_differences=[dict(name=name, maximum_absolute_error=error)
                                     for error, name in sorted(changed, reverse=True)[:8]])


def tensor_snapshot(value, prefix='output'):
    """Keep stage tensors on CPU; do not retain the native autograd graph."""
    if isinstance(value, torch.Tensor):
        return {prefix: value.detach().cpu().clone()}
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, (tuple, list)):
        items = enumerate(value)
    elif hasattr(value, 'features') and hasattr(value, 'indices'):
        items = [('features', value.features), ('indices', value.indices)]
    elif hasattr(value, 'tensor'):
        return tensor_snapshot(value.tensor, prefix)
    else:
        return {}
    result = {}
    for name, item in items:
        result.update(tensor_snapshot(item, f'{prefix}.{name}'))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--infos', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bucket-view', action='store_true')
    parser.add_argument('--deterministic-conv', action='store_true')
    parser.add_argument('--trace-stages', action='store_true')
    parser.add_argument('--trace-local-gradients', action='store_true')
    parser.add_argument('--strict-determinism', action='store_true')
    parser.add_argument('--ordered-coalesce', action='store_true')
    parser.add_argument('--ordered-grid', action='store_true')
    parser.add_argument('--ordered-deform', action='store_true')
    parser.add_argument('--exact-spconv', action='store_true')
    parser.add_argument('--ordered-conv-bias', action='store_true')
    parser.add_argument('--ordered-sparse', action='store_true')
    parser.add_argument('--sparse-reference-baseline', action='store_true')
    parser.add_argument('--sparse-host-plan-baseline', action='store_true')
    parser.add_argument('--ordered-cross-entropy', action='store_true')
    parser.add_argument('--ordered-dcn', action='store_true')
    parser.add_argument('--ordered-gru', action='store_true')
    parser.add_argument('--ordered-gaussian-aggregation', action='store_true')
    parser.add_argument('--aggregation-reference-baseline', action='store_true')
    parser.add_argument('--aggregation-compact-baseline', action='store_true')
    parser.add_argument('--steps', type=int, choices=[1, 2, 4, 8], default=2)
    args = parser.parse_args()
    if args.ordered_sparse and not args.exact_spconv:
        parser.error('--ordered-sparse requires --exact-spconv')
    if args.sparse_reference_baseline and not args.ordered_sparse:
        parser.error('--sparse-reference-baseline requires --ordered-sparse')
    if args.sparse_host_plan_baseline and (not args.ordered_sparse or args.sparse_reference_baseline):
        parser.error('--sparse-host-plan-baseline requires ordered sparse and excludes the older reference')
    if args.aggregation_reference_baseline and not args.ordered_gaussian_aggregation:
        parser.error('--aggregation-reference-baseline requires --ordered-gaussian-aggregation')
    if args.aggregation_compact_baseline and (not args.ordered_gaussian_aggregation or args.aggregation_reference_baseline):
        parser.error('--aggregation-compact-baseline requires ordered aggregation and excludes the older reference')
    rank, world, device = (int(os.environ[k]) for k in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'))
    if world != 8 or args.output.exists():
        # The directory can be created by another rank, but never a rank receipt.
        if world != 8 or (args.output/f'rank_{rank}.json').exists():
            raise ValueError('Use eight ranks and fresh outputs')
    torch.cuda.set_device(device)
    dist.init_process_group('nccl')
    if args.deterministic_conv:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    patches = ExitStack()
    if args.ordered_cross_entropy:
        from .ordered_loss import check, installed
        write(args.output/f'loss_operator_rank_{rank}.json', check(torch.device('cuda', device)))
        patches.enter_context(installed())
    if args.exact_spconv:
        os.environ['SPCONV_ALLOW_INEXACT_FUSED_FP32'] = '0'
        os.environ['SPCONV_USE_EXPLICIT_BWD'] = '1'
        if args.ordered_sparse:
            from .ordered_sparse import check_gather, installed
            sparse_settings = patches.enter_context(installed())
            write(args.output/f'gather_operator_rank_{rank}.json', check_gather(torch.device('cuda', device)))
        from probe_sparse import check
        sparse_check = check(torch.device('cuda', device))
        write(args.output/f'sparse_operator_rank_{rank}.json', sparse_check)
    if args.ordered_grid:
        from .ordered_grid import check, installed
        check(torch.device('cuda', device))
        patches.enter_context(installed())
    if args.ordered_coalesce:
        os.environ['GAUSSIANAD_ORDERED_COALESCE'] = '1'
        from sparse_numerics import coalesce_sum
        features = torch.arange(80, device=device, dtype=torch.float32).reshape(20, 4).requires_grad_()
        inverse = torch.arange(20, device=device) % 7
        expected = coalesce_sum(features, inverse, 7, ordered=False)
        actual = coalesce_sum(features, inverse, 7, ordered=True)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        first = torch.autograd.grad(actual.square().sum(), features)[0]
        second = torch.autograd.grad(expected.square().sum(), features)[0]
        torch.testing.assert_close(first, second, rtol=1e-4, atol=1e-5)
    adapter = importlib.import_module('adapter')
    data = FourCameraData(args.infos/'mixed_train.pkl')
    virtual = set(FourCameraData(args.infos/'virtual_train.pkl').lookup)
    pool = [i for i, row in enumerate(data.rows)
            if ((row['scene_token'], int(row['timestamp'])) in virtual) == (rank >= 4)
            and np.asarray(row['gt_ego_fut_masks']).all() and adapter.eligible(data, i)]
    indices = [pool[step*world+rank] for step in range(args.steps)]
    # Initialize optional input-side libraries before freezing model/RNG state.
    for index in indices:
        sample = adapter.train_inputs(data, index, device)
        del sample
    seed(0)
    model, config = adapter.build_model()
    model = model.cuda(device)
    if args.ordered_conv_bias:
        from .ordered_conv import check, installed
        write(args.output/f'conv_operator_rank_{rank}.json', check(torch.device('cuda', device)))
        patches.enter_context(installed(model))
    if args.exact_spconv:
        import spconv.pytorch.ops as sparse_ops
        if sparse_ops._ALLOW_INEXACT_FUSED_FP32:
            raise RuntimeError('Inexact sparse route remains active')
    if args.ordered_deform:
        from .ordered_deform import installed
        patches.enter_context(installed(torch.device('cuda', device)))
    if args.ordered_dcn:
        from .ordered_dcn import installed
        patches.enter_context(installed(torch.device('cuda', device)))
        write(args.output/f'dcn_operator_rank_{rank}.json', dict(status='passed'))
    if args.ordered_gru:
        from .ordered_gru import check, installed
        write(args.output/f'gru_operator_rank_{rank}.json', check(torch.device('cuda', device)))
        patches.enter_context(installed(model))
    if args.ordered_gaussian_aggregation:
        from .ordered_gaussian_aggregation import installed
        patches.enter_context(installed(torch.device('cuda', device)))
        write(args.output/f'aggregation_operator_rank_{rank}.json', dict(status='passed'))
    if args.aggregation_reference_baseline or args.aggregation_compact_baseline:
        from . import ordered_gaussian_aggregation as aggregation
        compact_derivatives = aggregation.derivatives
        patches.callback(setattr, aggregation, 'derivatives', compact_derivatives)
    if args.strict_determinism:
        # Native-reference preflight includes unsupported atomic operators;
        # strict mode governs the actual model, not that reference calculation.
        torch.use_deterministic_algorithms(True)
    build_optimizer = getattr(adapter, 'build_optimizer', None)
    if build_optimizer is None:
        from mmcv.runner import build_optimizer
    optimizer = build_optimizer(model, config)
    local_gradients, local_reference = {}, {}
    if args.trace_local_gradients:
        def capture(name):
            def hook(value):
                if step == 0:
                    local_gradients[name] = value.detach().cpu().clone()
            return hook
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                parameter.register_hook(capture(name))
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device],
        find_unused_parameters=True, gradient_as_bucket_view=args.bucket_view)
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    initial_buffers = {k: v.detach().cpu().clone() for k, v in model.named_buffers()}
    optimizer_initial = copy.deepcopy(optimizer.state_dict())
    result = dict(initial_model_sha256=digest(initial), initial_buffers_sha256=digest(initial_buffers),
                  bucket_view=args.bucket_view, deterministic_conv=args.deterministic_conv,
                  strict_determinism=args.strict_determinism,
                  ordered_coalesce=args.ordered_coalesce,
                  ordered_grid=args.ordered_grid,
                  ordered_deform=args.ordered_deform,
                  exact_spconv=args.exact_spconv,
                  ordered_sparse=args.ordered_sparse,
                  sparse_reference_baseline=args.sparse_reference_baseline,
                  sparse_host_plan_baseline=args.sparse_host_plan_baseline,
                  ordered_conv_bias=args.ordered_conv_bias,
                  ordered_cross_entropy=args.ordered_cross_entropy,
                  ordered_dcn=args.ordered_dcn,
                  ordered_gru=args.ordered_gru,
                  ordered_gaussian_aggregation=args.ordered_gaussian_aggregation,
                  aggregation_reference_baseline=args.aggregation_reference_baseline,
                  aggregation_compact_baseline=args.aggregation_compact_baseline,
                  runtime_sha256=sha256(Path('runtime_manifest.json')), rank=rank,
                  cudnn_benchmark=torch.backends.cudnn.benchmark,
                  cudnn_deterministic=torch.backends.cudnn.deterministic,
                  tokens=[data.rows[i]['token'] for i in indices], trials={})
    references = []
    stage_references, stage_records, stage_counts = {}, [], {}
    def trace(name):
        def hook(module, inputs, output):
            if step != 0:
                return
            position = stage_counts.get(name, 0)
            stage_counts[name] = position + 1
            key = f'{name}:{position}'
            values = tensor_snapshot(output)
            if type(module).__name__ in ('SparseConv3DBlock', 'SparseConv4D'):
                with torch.no_grad():
                    xyz = module.get_xyz(inputs[1])
                    grid = ((xyz-module.pc_range[:3])/module.grid_size).to(torch.int32)
                values['input_grid_indices'] = grid.cpu()
            record = dict(stage=key, sha256=digest(values))
            if trial == 'baseline':
                stage_references[key] = values
            else:
                try:
                    record.update(difference(values, stage_references[key]))
                except ValueError as error:
                    record.update(passed=False, contract_error=str(error))
            stage_records.append(record)
        return hook
    if args.trace_stages:
        names = {'native.img_backbone', 'native.img_neck', 'native.lifter', 'native.encoder',
                 'native.temporal_encoder', 'native.decoder', 'native.planner_head', 'native.head',
                 'native.decoder.vfe', 'native.decoder.backbone_3d', 'native.decoder.dense_head'}
        for name, module in model.named_modules():
            layer = (name.startswith(('native.encoder.layers.', 'native.temporal_encoder.layers.'))
                     and name.count('.') == 3)
            if name in names or layer:
                module.register_forward_hook(trace(name))
    # Reuse one reducer. Its normal first-step bucket rebuilding is itself
    # present in the baseline replay and recorded, not mistaken for a fix.
    for trial, prefetch in [('baseline', 0), ('baseline_replay', 0), ('prefetch', 2)]:
        if args.sparse_reference_baseline:
            sparse_settings['reference'] = trial == 'baseline'
        if args.sparse_host_plan_baseline:
            sparse_settings['host_plan'] = trial == 'baseline'
        if args.aggregation_reference_baseline or args.aggregation_compact_baseline:
            reference = (aggregation.compact_reference_derivatives if args.aggregation_compact_baseline
                         else aggregation.reference_derivatives)
            aggregation.derivatives = (reference if trial == 'baseline'
                                       else compact_derivatives)
        model.load_state_dict(initial)
        for name, value in model.named_buffers():
            value.copy_(initial_buffers[name])
        optimizer.load_state_dict(copy.deepcopy(optimizer_initial))
        ddp.train()
        seed(rank)
        records = []
        stage_records, stage_counts = [], {}
        with training_batches(adapter, data, indices, device, prefetch=prefetch) as batches:
            for step, sample in enumerate(batches):
                input_hash = digest(sample)
                rng_hash = digest(rng())
                optimizer.zero_grad(set_to_none=True)
                losses = ddp(return_loss=True, **sample)
                terms = {k: (sum(v) if isinstance(v, (tuple, list)) else v).mean()
                         for k, v in losses.items() if 'loss' in k}
                loss = sum(terms.values())
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite native loss')
                loss.backward()
                gradients = {k: p.grad.detach().cpu().clone() for k, p in model.named_parameters() if p.grad is not None}
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 35, error_if_nonfinite=True)
                optimizer.step()
                parameters = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
                values = {k: v.detach().cpu().clone() for k, v in terms.items()}
                record = dict(step=step+1, input_sha256=input_hash, rng_sha256=rng_hash,
                              loss=float(loss.detach()), losses={k: float(v) for k, v in values.items()},
                              gradient_norm=float(norm))
                if args.trace_local_gradients and step == 0:
                    if trial == 'baseline':
                        local_reference = dict(local_gradients)
                    else:
                        record['local_gradients'] = difference(local_gradients, local_reference)
                    local_gradients.clear()
                if trial == 'baseline':
                    references.append((gradients, parameters, values))
                else:
                    g, p, v = references[step]
                    record.update(gradients=difference(gradients, g),
                                  parameters=difference(parameters, p), losses_comparison=difference(values, v))
                records.append(record)
                if rank == 0:
                    print(f'NUMERICS {trial} step={step+1} loss={record["loss"]:.8f}', flush=True)
                del sample, loss, terms, losses, gradients, parameters, values
        result['trials'][trial] = records
        if args.trace_stages:
            result.setdefault('stages', {})[trial] = stage_records
        write(args.output/f'rank_{rank}.json', dict(result, status='running'))
    write(args.output/f'rank_{rank}.json', dict(result, status='complete'))
    dist.barrier()
    dist.destroy_process_group()
    patches.close()


if __name__ == '__main__':
    main()
