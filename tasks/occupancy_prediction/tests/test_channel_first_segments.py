import ast
import math
from pathlib import Path
from types import ModuleType

import pytest
import torch

from tasks.occupancy_prediction.common import kernel_diagnosis as diagnosis
from tasks.occupancy_prediction.tools.benchmark_channel_first_segments import make_case


@pytest.mark.parametrize("shape", [(2, 3, 5, 7), (3, 17, 2, 5, 7), (1, 64, 1, 1)])
def test_channel_first_addresses_preserve_batch_and_channels(shape):
    spatial, channels = math.prod(shape[2:]), shape[1]
    key = torch.arange(shape[0] * spatial)[:, None]
    c = torch.arange(channels)[None, :]
    address = (key // spatial * channels + c) * spatial + key % spatial
    values = torch.arange(address.numel()).reshape(address.shape)
    output = torch.zeros(shape, dtype=torch.int64)
    output.flatten()[address] = values
    expected = values.reshape(shape[0], *shape[2:], channels).movedim(-1, 1).contiguous()
    assert torch.equal(output, expected)
    assert address.unique().numel() == output.numel()
    assert output.is_contiguous()


def test_candidate_reduction_ast_is_identical_to_installed():
    root = Path(diagnosis.__file__).parent
    before = ast.parse((root / "fused_resampling.py").read_text())
    after = ast.parse((root / "channel_first_segments.py").read_text())
    old = next(f for f in before.body if isinstance(f, ast.FunctionDef) and f.name == "_segments")
    new = next(f for f in after.body if isinstance(f, ast.FunctionDef) and f.name == "_segments_channel_first")
    # Only the last store address changes; even the sentinel bypass stays identical.
    assert [ast.dump(s) for s in old.body[:-1]] == [ast.dump(s) for s in new.body[:-2]]


def test_channel_first_profile_is_opt_in_scoped_and_traced(monkeypatch):
    import sys

    from tasks.occupancy_prediction import common
    installed = ModuleType("tasks.occupancy_prediction.common.fused_resampling")
    coord = ModuleType("tasks.occupancy_prediction.common.stride_coordinates")
    segment = ModuleType("tasks.occupancy_prediction.common.channel_first_segments")
    installed.coordinate_gradient = lambda *args: torch.ones(1)
    installed.segment_input_gradient = lambda *args: torch.ones(1)
    coord.coordinate_gradient = installed.coordinate_gradient
    segment.segment_input_gradient = lambda *args: torch.zeros(1)
    original = installed.segment_input_gradient
    for module in (installed, coord, segment):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(common, "fused_resampling", installed, raising=False)
    monkeypatch.setattr(diagnosis, "load_reference", lambda root: (installed, {}))
    trace = {"step": 1}
    with pytest.raises(RuntimeError, match="restore"):
        with diagnosis.kernel_candidate("stride-tree-cf", reference_root="reference", trace=trace):
            installed.segment_input_gradient(torch.ones(1), None, None, (1, 1, 1, 1))
            raise RuntimeError("restore")
    assert installed.segment_input_gradient is original
    assert trace["segment_calls_checked"] == 1
    assert not trace["first_segment_difference"]["comparison"]["passed"]
    with pytest.raises(ValueError):
        with diagnosis.kernel_candidate("stride-tree-cf", kernel_root="forbidden"):
            pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires isolated GPU/HCU")
@pytest.mark.parametrize("shape", [(2, 3, 5, 7), (2, 17, 3, 5, 7)])
@pytest.mark.parametrize("points,mode", [(0, "random"), (19, "random"), (19, "sentinel"), (19, "long-segment")])
def test_layout_kernel_is_bitwise_identical_and_contiguous(shape, points, mode):
    from tasks.occupancy_prediction.common.channel_first_segments import segment_input_gradient as candidate
    from tasks.occupancy_prediction.common.fused_resampling import segment_input_gradient as installed
    call = make_case(shape, points, mode, "cuda")
    expected = installed(*call)
    for _ in range(2):
        actual = candidate(*call)
        assert actual.is_contiguous() and torch.equal(expected, actual)
