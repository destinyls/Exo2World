import ast
import copy
import json
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from tasks.detection_3d.bevheight_plus.efficiency import positive_prediction, validate_continuation
from tasks.detection_3d.bevheight_plus.inputs import HeightAdapter, native_inputs
from tasks.detection_3d.common.prepare import digest
from tasks.detection_3d.common.tests.test_additional_models import sample_for


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("world", [1, 8])
def test_grouped_height_loss_matches_native_objective_and_gradients(monkeypatch, empty, world):
    from tasks.detection_3d.bevheight.efficiency import grouped_height_loss

    def clip(x):
        return x.sigmoid().clamp(1e-4, 1 - 1e-4)

    monkeypatch.setitem(sys.modules, "mmdet3d.models.utils", types.SimpleNamespace(clip_sigmoid=clip))
    reductions = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: world > 1)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world)

    def all_reduce(tensor):
        reductions.append(tuple(tensor.shape))
        tensor.mul_(world)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    source = Path("tasks/detection_3d/bevheight/upstream/layers/heads/bev_height_head.py")
    cls = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "loss")
    namespace = dict(torch=torch, clip_sigmoid=clip, reduce_mean=lambda x: x)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)

    class Head:
        train_cfg = dict(code_weights=[1.] * 10)

        def loss_cls(self, x, y, avg_factor):
            return (x - y).square().sum() / avg_factor

        def loss_bbox(self, x, y, weights, avg_factor):
            return ((x - y).abs() * weights).sum() / avg_factor

        def _gather_feat(self, x, indices):
            return x.gather(1, indices[..., None].expand(-1, -1, x.size(-1)))

    torch.manual_seed(0)
    dimensions = dict(heatmap=1, reg=2, height=1, dim=3, rot=2, vel=2)
    raw = [{k: torch.randn(1, c, 2, 2, requires_grad=True) for k, c in dimensions.items()} for _ in range(3)]
    inputs = [v for task in raw for v in task.values()]
    targets = ([torch.zeros(1, 1, 2, 2) for _ in raw], [torch.randn(1, 2, 10) for _ in raw],
               [torch.tensor([[0, 2]]) for _ in raw], [torch.tensor([[not empty, False]]) for _ in raw])
    if not empty:
        targets[0][0][0, 0, 0, 0] = 1
    native = namespace["loss"](Head(), targets, [[{k: v.clone() for k, v in task.items()}] for task in raw])
    optimized = grouped_height_loss(Head(), targets, [[{k: v.clone() for k, v in task.items()}] for task in raw])
    torch.testing.assert_close(native, optimized, rtol=0, atol=0)
    old_gradients = torch.autograd.grad(native, inputs, retain_graph=True)
    new_gradients = torch.autograd.grad(optimized, inputs)
    for old, new in zip(old_gradients, new_gradients):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
    assert reductions == ([(3, 2)] if world > 1 else [])


def test_compact_input_skips_unused_images_and_keeps_targets(tmp_path, monkeypatch):
    import cv2

    sample, targets = sample_for(tmp_path, "bevheight_plus")
    lidar = tmp_path / "points.bin"
    np.array([[0, 0, 10, 1, 0]], dtype=np.float32).tofile(lidar)
    # Common native-to-model rotation preserves Z; synthetic cameras face +Z.
    sample = replace(sample, frames=tuple(replace(f, lidar_path=str(lidar)) for f in sample.frames))
    adapter = HeightAdapter("bevheight_plus", sample.policy, training=True)
    original = adapter.encode(sample, targets)
    reads = []
    imread = cv2.imread
    monkeypatch.setattr(cv2, "imread", lambda *a, **kw: (reads.append(a[0]), imread(*a, **kw))[1])
    compact = adapter.encode(sample, targets, current_only=True)
    assert len(reads) == 4
    assert compact["images"].shape[1] == 1
    assert torch.equal(compact["images"][:, 0], original["images"][:, -1])
    for name in ("gt_depth", "gt_height", "height_valid", "camera_to_reference", "boxes", "labels"):
        assert torch.equal(compact[name], original[name])
    full_inputs, compact_inputs = native_inputs(original), native_inputs(compact)
    assert torch.equal(full_inputs[0], compact_inputs[0])  # Fixture RGB is constant across frames.
    assert all(torch.equal(a, b) for a, b in zip(full_inputs[1:], compact_inputs[1:]))
    reads.clear()
    adapter.encode(sample, targets)
    assert len(reads) == 4 * len(sample.frames)  # No sticky compact mode after 10K.


def test_positive_dimensions_preserves_candidates():
    value = dict(boxes=[[1., 2., 3., 0., 1e-40, 2., 0., 0., 0.]], scores=[.9], labels=[1])
    original = copy.deepcopy(value)
    result = positive_prediction(value)
    assert result["boxes"][0][3] == float(np.finfo(np.float32).tiny)
    assert result["boxes"][0][4:] == original["boxes"][0][4:]
    assert result["scores"] == original["scores"] and result["labels"] == original["labels"]
    result["boxes"][0][3] = -1.
    with pytest.raises(ValueError):
        positive_prediction(result)
    result["boxes"][0][3] = float("nan")
    with pytest.raises(ValueError):
        positive_prediction(result)


def test_continuation_preserves_training_contract(tmp_path):
    parent = tmp_path / 'old/checkpoint_002000'
    parent.mkdir(parents=True)
    (parent / 'full_state.pth').write_bytes(b'checkpoint')
    for r in range(8):
        (parent / f'rank_{r}.pth').write_bytes(b'rng-and-coverage')
    sha = digest(parent / 'full_state.pth')
    (parent / 'manifest.json').write_text(json.dumps(dict(status='complete', world_size=8, step=2000,
                                                       full_state_sha256=sha)))
    old = dict(model='bevheight_plus', world_size=8, seed=0, workers=1, height_training={'lr': .00005},
               code_sha256={'common/runner_data.py': 'old'})
    new = dict(old, workers=4, height_execution={'version': 'height_efficiency_v1'},
               code_sha256={'common/runner_data.py': 'new'})
    evidence = tmp_path / 'acceptance.json'
    evidence.write_text(json.dumps(dict(status='complete', world_size=8, model='bevheight_plus',
        output_gradient_equivalent=True, resumed_eight_rank_qualification=True, test_used=False)))
    output = tmp_path / 'new/depth'
    transition = dict(schema='height-efficiency-continuation-v1', parent_checkpoint=str(parent), output=str(output),
        step=2000, parent_sha256=sha, parent_code_sha256=old['code_sha256'], qualified_code_sha256=new['code_sha256'],
        acceptance_receipt=str(evidence), acceptance_sha256=digest(evidence))
    state = dict(step=2000, protocol=old)
    validate_continuation(state, parent, output, new, transition)
    for key, value in [('seed', 1), ('height_training', {'lr': .0001})]:
        with pytest.raises(ValueError, match='protocol changed'):
            validate_continuation(state, parent, output, dict(new, **{key: value}), transition)
    bad = dict(new, code_sha256={'common/sampling.py': 'changed'})
    with pytest.raises(ValueError, match='Unrelated source'):
        validate_continuation(state, parent, output, bad,
                              dict(transition, qualified_code_sha256=bad['code_sha256']))
