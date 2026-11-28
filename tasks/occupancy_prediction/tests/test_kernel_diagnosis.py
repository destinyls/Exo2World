import hashlib
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from tasks.occupancy_prediction.common import kernel_diagnosis as diagnosis


@pytest.mark.parametrize("values,volume", [([], 0), ([], 7), ([4, 4, 4], 4),
                                          ([3, 0, 5, 3, 1, 0, 5, 3], 5)])
def test_fixed_segments_keep_stable_edges_holes_and_exclude_sentinel(values, volume):
    keys = torch.tensor(values, dtype=torch.int32)
    order, offsets, unique = diagnosis.fixed_segment_plan(keys, volume)
    assert unique.tolist() == list(range(volume))
    assert offsets.numel() == volume + 1
    for key in range(volume):
        edges = order[offsets[key]:offsets[key + 1]].tolist()
        assert edges == [i for i, value in enumerate(values) if value == key]
    assert offsets[-1].item() == sum(v < volume for v in values)


def test_fixed_segments_preserve_chunk16_arithmetic():
    gen = torch.Generator().manual_seed(56)
    keys = torch.randint(0, 18, (1024,), generator=gen, dtype=torch.int32)
    values = torch.randn((1024, 8), generator=gen)
    order, offsets, _ = diagnosis.fixed_segment_plan(keys, 17)
    old_order = keys.argsort(stable=True)
    unique, lengths = keys[old_order].unique_consecutive(return_counts=True)
    old_offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))

    def reduce(edges):
        out = values.new_zeros(8)
        for start in range(0, edges.numel(), 16):
            chunk = values.new_zeros((16, 8))
            part = values[edges[start:start + 16]]
            chunk[:len(part)] = part
            out += chunk.sum(0)
        return out

    for segment, key in enumerate(unique.tolist()):
        if key < 17:
            assert torch.equal(reduce(old_order[old_offsets[segment]:old_offsets[segment + 1]]),
                               reduce(order[offsets[key]:offsets[key + 1]]))


def test_fixed_segments_reject_invalid_range_and_dtype():
    with pytest.raises(ValueError):
        diagnosis.fixed_segment_plan(torch.ones(1, dtype=torch.int64), 3)
    with pytest.raises(ValueError):
        diagnosis.fixed_segment_plan(torch.ones(1, dtype=torch.int32), 2 ** 31)


def test_reference_must_match_manifest(tmp_path):
    path = tmp_path / diagnosis.KERNEL_PATH
    path.parent.mkdir(parents=True)
    path.write_text("value = 1\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "source_manifest.json").write_text(json.dumps(dict(files={diagnosis.KERNEL_PATH: digest})))
    assert diagnosis.reference_identity(tmp_path)["kernel_sha256"] == digest
    module, identity = diagnosis.load_reference(tmp_path)
    assert module.value == 1
    assert identity["kernel_sha256"] == digest
    path.write_text("value = 2\n")
    with pytest.raises(ValueError, match="frozen manifest"):
        diagnosis.load_reference(tmp_path)


def test_cpu_state_is_detached_and_independent():
    state = dict(p=torch.ones(3, requires_grad=True), rng=np.arange(5), groups=[dict(lr=1e-5)])
    result = diagnosis.cpu_tree(state)
    result["p"].zero_()
    result["rng"][0] = 99
    result["groups"][0]["lr"] = 0
    assert state["p"].sum() == 3 and not result["p"].requires_grad
    assert state["rng"][0] == 0 and state["groups"][0]["lr"] == 1e-5


def test_candidate_restores_hooks_and_records_only_first_difference(monkeypatch):
    from tasks.occupancy_prediction import common
    installed = ModuleType("tasks.occupancy_prediction.common.fused_resampling")
    installed.coordinate_gradient = lambda *args: torch.tensor([0.])
    installed.segment_input_gradient = lambda *args: None
    original = installed.coordinate_gradient
    monkeypatch.setitem(sys.modules, installed.__name__, installed)
    monkeypatch.setattr(common, "fused_resampling", installed, raising=False)
    monkeypatch.setattr(diagnosis, "load_reference", lambda root: (
        SimpleNamespace(coordinate_gradient=lambda *args: torch.tensor([2e-5 if root == "candidate" else 0.])), {}))
    trace = {"step": 2}
    with pytest.raises(RuntimeError, match="restore"):
        with diagnosis.kernel_candidate("stride", "candidate", "reference", trace):
            args = (torch.ones(1), torch.ones(1), torch.ones(1), "zeros", False)
            installed.coordinate_gradient(*args)
            installed.coordinate_gradient(*args)
            raise RuntimeError("restore")
    assert installed.coordinate_gradient is original
    assert trace["calls_checked"] == 1
    assert trace["first_difference"]["step"] == 2
    assert not trace["first_difference"]["comparison"]["passed"]


def test_default_candidate_does_not_import_hardware_modules(monkeypatch):
    monkeypatch.setitem(sys.modules, "tasks.occupancy_prediction.common.fused_resampling", None)
    with diagnosis.kernel_candidate():
        pass
    with pytest.raises(ValueError):
        with diagnosis.kernel_candidate("stride"):
            pass


def test_stride_tree_is_scoped_and_rejects_external_kernel_root(monkeypatch):
    from tasks.occupancy_prediction import common
    installed = ModuleType("tasks.occupancy_prediction.common.fused_resampling")
    candidate = ModuleType("tasks.occupancy_prediction.common.stride_coordinates")
    installed.coordinate_gradient = lambda *args: torch.tensor([1.])
    installed.segment_input_gradient = lambda *args: None
    candidate.coordinate_gradient = lambda *args: torch.tensor([2.])
    original = installed.coordinate_gradient
    monkeypatch.setitem(sys.modules, installed.__name__, installed)
    monkeypatch.setitem(sys.modules, candidate.__name__, candidate)
    monkeypatch.setattr(common, "fused_resampling", installed, raising=False)
    with diagnosis.kernel_candidate("stride-tree"):
        assert installed.coordinate_gradient(None, None, None, "zeros", False).item() == 2
    assert installed.coordinate_gradient is original
    with pytest.raises(ValueError):
        with diagnosis.kernel_candidate("stride-tree", "unexpected-root"):
            pass


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip,
                    reason="Requires the isolated HCU runtime")
@pytest.mark.parametrize("padding", ["zeros", "border"])
@pytest.mark.parametrize("align", [False, True])
def test_stride_tree_exact_installed_coordinate_vjp(padding, align):
    from tasks.occupancy_prediction.common.fused_resampling import coordinate_gradient
    from tasks.occupancy_prediction.common.stride_coordinates import coordinate_gradient as candidate
    torch.manual_seed(43)
    image = torch.randn(2, 64, 3, 7, 9, device="cuda")
    grid = torch.rand(2, 19, 1, 1, 3, device="cuda") * 3 - 1.5
    incoming = torch.randn(2, 64, 19, 1, 1, device="cuda") * 1e-4
    args = incoming, image, grid, padding, align
    expected = coordinate_gradient(*args)
    assert torch.equal(expected, candidate(*args))
    assert torch.equal(candidate(*args), candidate(*args))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the isolated GPU/HCU runtime")
@pytest.mark.parametrize("dims", [2, 3])
def test_fixed_segment_kernel_matches_installed_and_repeats(dims):
    from tasks.occupancy_prediction.common.fused_resampling import segment_input_gradient
    from tasks.occupancy_prediction.common.kernel_candidates import fixed_segment_input_gradient
    shape = (2, 8) + (5,) * dims
    volume = 2 * 5 ** dims
    grad = torch.randn((2, 8) + (7,) * dims, device="cuda")
    count = 2 * 7 ** dims * 2 ** dims
    keys = torch.randint(0, volume + 1, (count,), device="cuda", dtype=torch.int32)
    weights = torch.randn(count, device="cuda")
    expected = segment_input_gradient(grad, keys, weights, shape)
    values = [fixed_segment_input_gradient(grad, keys, weights, shape) for _ in range(3)]
    assert all(torch.equal(expected, value) for value in values)
