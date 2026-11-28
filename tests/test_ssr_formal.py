"""Only the new formal sampling, scheduling and selection contracts."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "tasks/e2e/ssr/formal_protocol.py"
SPEC = importlib.util.spec_from_file_location("ssr_formal_protocol", PATH)
formal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(formal)


def test_sampler_covers_each_pooled_epoch_without_domain_quota():
    pool = list(range(40))
    parts = [formal.sampled_indices(pool, 0, 10, rank) for rank in range(8)]
    merged = [parts[rank][step] for step in range(10) for rank in range(8)]
    assert sorted(merged[:40]) == pool
    assert sorted(merged[40:]) == pool
    assert sum(i >= 8 for i in merged) == 64


def test_sampler_resume_and_rng_independence():
    pool = [2, 9, 1, 33, 18, 88, 7, 90, 110]
    for rank in range(8):
        entire = formal.sampled_indices(pool, 0, 4000, rank)
        resumed = formal.sampled_indices(pool, 0, 2000, rank) + formal.sampled_indices(pool, 2000, 4000, rank)
        assert entire == resumed
    np.random.seed(8)
    before = np.random.get_state()
    formal.sampled_indices(pool, 2, 4, 0)
    after = np.random.get_state()
    assert np.array_equal(before[1], after[1]) and before[2:] == after[2:]


def test_lr_warmup_and_final_position():
    assert formal.lr_factor(0) == pytest.approx(1/3)
    assert formal.lr_factor(40000) == pytest.approx(0.001)
    assert formal.lr_factor(499) < formal.lr_factor(500)
    assert formal.lr_factor(500) > formal.lr_factor(20000) > formal.lr_factor(40000)
    with pytest.raises(ValueError):
        formal.lr_factor(40001)


def test_selection_requires_all_candidates_and_uses_earliest_tie():
    candidates = [(step, 1.) for step in range(2000, 40001, 2000)]
    assert formal.select_checkpoint(candidates) == 2000
    candidates[4] = (10000, .5)
    assert formal.select_checkpoint(candidates) == 10000
    with pytest.raises(ValueError):
        formal.select_checkpoint(candidates[:-1])


def test_extension_keeps_consumed_schedule_and_stretches_only_remaining_tail():
    schedule = dict(type='continued_cosine', anchor_step=2000, original_steps=40000, steps=100000)
    for step in (0, 499, 500, 1000, 1999, 2000):
        assert formal.scheduled_lr(step, schedule) == formal.lr_factor(step)
    assert formal.scheduled_lr(100000, schedule) == pytest.approx(.001)
    assert formal.scheduled_lr(2000, schedule) > formal.scheduled_lr(2001, schedule)
    assert formal.scheduled_lr(40000, schedule) > formal.lr_factor(40000)
    assert formal.scheduled_lr(51000, schedule) == pytest.approx(formal.lr_factor(21000))
    for bad in (-1, 100001):
        with pytest.raises(ValueError):
            formal.scheduled_lr(bad, schedule)
    candidates = [(step, 1.) for step in range(2000, 100001, 2000)]
    assert formal.select_checkpoint(candidates, 100000) == 2000
    with pytest.raises(ValueError):
        formal.select_checkpoint(candidates[1:], 100000)


def test_extension_restores_adam_and_scheduler_without_lr_jump():
    import torch

    parameter = torch.nn.Parameter(torch.ones(1))
    old = torch.optim.AdamW([parameter], lr=5e-5)
    scheduler = torch.optim.lr_scheduler.LambdaLR(old, formal.lr_factor)
    for _ in range(2000):
        parameter.grad = torch.ones_like(parameter)
        old.step()
        scheduler.step()
    saved = old.state_dict()
    schedule = dict(type='continued_cosine', anchor_step=2000, original_steps=40000, steps=100000)
    replacement = torch.nn.Parameter(parameter.detach().clone())
    optimizer = torch.optim.AdamW([replacement], lr=5e-5)
    resumed = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: formal.scheduled_lr(step, schedule))
    optimizer.load_state_dict(saved)
    resumed.load_state_dict(scheduler.state_dict())
    assert resumed.last_epoch == 2000
    assert optimizer.param_groups[0]['lr'] == 5e-5 * formal.lr_factor(2000)
    assert torch.equal(optimizer.state[replacement]['exp_avg'], old.state[parameter]['exp_avg'])
    replacement.grad = torch.ones_like(replacement)
    optimizer.step()
    resumed.step()
    assert resumed.last_epoch == 2001
    assert optimizer.param_groups[0]['lr'] == pytest.approx(5e-5 * formal.scheduled_lr(2001, schedule))


def test_evaluation_requires_exact_indices_and_tokens():
    parts = [[dict(index=1, token="b")], [dict(index=0, token="a")]]
    assert formal.collect_predictions(parts, ["a", "b"])[0]["token"] == "a"
    with pytest.raises(ValueError):
        formal.collect_predictions(parts + [parts[0]], ["a", "b"])
    with pytest.raises(ValueError):
        formal.collect_predictions(parts, ["b", "a"])


@pytest.fixture
def coordinator(monkeypatch):
    import tasks.e2e.common as common
    from tasks.e2e.common import image_protocol, protocol

    for name, module in {'e2e_common': common, 'e2e_common.image_protocol': image_protocol,
                         'e2e_common.protocol': protocol, 'formal_protocol': formal}.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location('isolated_ssr_formal', PATH.with_name('formal.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_separate_runner_launches_its_absolute_entrypoint(coordinator, tmp_path, monkeypatch):
    seen = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(coordinator.subprocess, 'run',
                        lambda argv, **kwargs: seen.append(argv) or SimpleNamespace(returncode=0))
    args = SimpleNamespace(port=29913, root=tmp_path, arm='gt_only', scope='startup')
    coordinator.command(args, tmp_path / 'startup', 'train_000002', ['train', '--stop', '2'])
    assert str(PATH.with_name('formal.py')) in seen[0]
    assert json.loads((tmp_path / 'startup/logs/train_000002.exit.json').read_text())['returncode'] == 0


def test_fresh_replay_preserves_original_schedule_and_rejects_changes(coordinator, tmp_path):
    source = {key: key for key in coordinator.REPLAY_KEYS}
    source.update(global_batch=8, total_steps=100000, selection='50 val candidates',
                  schedule=dict(type='continued_cosine', steps=100000, original_steps=40000, anchor_step=2000))
    template = tmp_path / 'template.json'
    template.write_text(json.dumps(source))
    protocol = {k: v for k, v in source.items() if k != 'continuation'}
    protocol['fresh_schedule_replay'] = dict(template=str(template), sha256=coordinator.sha256(template), load_checkpoint=False)
    coordinator.validate_fresh_replay(protocol)
    protocol['global_batch'] = 16
    with pytest.raises(ValueError, match='global_batch'):
        coordinator.validate_fresh_replay(protocol)
    protocol['global_batch'] = 8
    protocol['fresh_schedule_replay']['load_checkpoint'] = True
    with pytest.raises(ValueError, match='old checkpoint'):
        coordinator.validate_fresh_replay(protocol)


def test_deferred_image_qualification_requires_real_startup_receipts(coordinator):
    protocol = dict(image_qualification_at_startup=True)
    ready = dict(status='passed', protocol_sha256='frozen', restored_ranks=8)
    with pytest.raises(ValueError, match='incomplete'):
        coordinator.check_startup_ready(ready, protocol, 'frozen')
    ready.update(native_image_validation=True, validation_predictions=340, validation_eligible=220)
    coordinator.check_startup_ready(ready, protocol, 'frozen')
    with pytest.raises(ValueError, match='startup checks'):
        coordinator.check_startup_ready(ready, protocol, 'changed')


def test_separate_runner_is_frozen_in_native_protocol(coordinator, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'formal.py').write_text('runner v1')
    (tmp_path / 'formal_protocol.py').write_text('protocol v1')
    monkeypatch.setattr(coordinator, '__file__', str(tmp_path / 'formal.py'))
    monkeypatch.setattr(coordinator, 'runtime_protocol', lambda: coordinator.NATIVE)
    manifest = tmp_path / 'runtime_manifest.json'
    manifest.write_text('{"files":{}}')
    protocol = dict(total_steps=40000, world_size=8, protocol=coordinator.NATIVE,
                    model_image_wh=[1280, 704], runtime_sha256=coordinator.sha256(manifest),
                    runner_sha256=coordinator.runner_hashes())
    (tmp_path / 'protocol.json').write_text(json.dumps(protocol))
    (tmp_path / 'formal.py').write_text('runner v2')
    with pytest.raises(ValueError, match='Frozen experiment runner changed'):
        coordinator.check_protocol(tmp_path)


def test_continuation_only_accepts_declared_parent(coordinator, tmp_path):
    parent = tmp_path / 'parent'
    child = tmp_path / 'child'
    child.mkdir()
    (child / 'protocol.json').write_text('{}')
    parent.mkdir()
    files = {'model.pth': 1, **{f'rank_{rank}.pth': 1 for rank in range(8)}}
    for name in files:
        (parent / name).write_bytes(b'x')
    manifest = dict(status='complete', protocol_sha256='old', arm='gt_only', scope='formal',
                    world_size=8, files=files, step=2000)
    coordinator.write(parent / 'manifest.json', manifest)
    protocol = dict(continuation=dict(parent_protocol_sha256='old', anchor_step=2000,
                    parents=dict(gt_only=dict(path=str(parent), manifest_sha256=coordinator.sha256(parent / 'manifest.json')))))
    assert coordinator.experiment_bundle(parent, child, protocol, 'gt_only', 'formal')['step'] == 2000
    with pytest.raises(ValueError, match='Checkpoint contract differs'):
        coordinator.experiment_bundle(parent, child, protocol, 'gt_only', 'startup')
    coordinator.write(parent / 'manifest.json', dict(manifest, step=4000))
    with pytest.raises(ValueError, match='Parent checkpoint changed'):
        coordinator.experiment_bundle(parent, child, protocol, 'gt_only', 'formal')


def test_continuation_validates_all_50_candidates_and_can_select_parent(coordinator, tmp_path, monkeypatch):
    parent, child = tmp_path / 'parent', tmp_path / 'child'
    coordinator.write(parent / 'protocol.json', {})
    coordinator.write(child / 'protocol.json', {})
    for arm in formal.ARMS:
        coordinator.write(parent / 'startup' / arm / 'ready.json',
                          dict(status='passed', protocol_sha256=coordinator.sha256(parent / 'protocol.json')))
        coordinator.write(parent / 'startup' / arm / 'initialization_rank_0.json', dict(state_sha256='same'))
    checkpoint = parent / 'runs/gt_only/full_iter_002000'
    protocol = dict(total_steps=100000, selection='minimum L2', continuation=dict(
        parent_root=str(parent), anchor_step=2000, parents=dict(gt_only=dict(path=str(checkpoint)))))
    monkeypatch.setattr(coordinator, 'check_protocol', lambda root: protocol)
    monkeypatch.setattr(coordinator, 'check_bundle', lambda *args: {})
    monkeypatch.setattr(coordinator, 'experiment_bundle', lambda *args: {})
    calls = []

    def command(args, base, name, extra):
        calls.append((name, extra))
        if name.startswith('val_'):
            output = Path(extra[extra.index('--output') + 1])
            coordinator.write(output / 'planning_metrics.json',
                              dict(metrics=dict(L2=dict(average=.1 if name == 'val_002000' else 1.))))

    monkeypatch.setattr(coordinator, 'command', command)
    coordinator.run(SimpleNamespace(root=child, arm='gt_only', scope='formal'))
    trains = [name for name, _ in calls if name.startswith('train_')]
    assert len(trains) == 49 and trains[0] == 'train_004000' and trains[-1] == 'train_100000'
    assert sum(name.startswith('val_') for name, _ in calls) == 50
    assert calls[0][0] == 'val_002000'
    assert calls[-1][0] == 'test' and str(checkpoint) in calls[-1][1]
    result = coordinator.read(child / 'runs/gt_only/evaluation/selection.json')
    assert result['selected_step'] == 2000 and not result['test_used_for_selection']
