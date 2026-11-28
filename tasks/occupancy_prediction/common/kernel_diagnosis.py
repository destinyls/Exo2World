"""Scoped kernel candidates and state capture for bounded diagnostics only."""

import copy
import hashlib
import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

KERNEL_PATH = "tasks/occupancy_prediction/common/fused_resampling.py"


def reference_identity(root):
    root = Path(root).resolve()
    manifest_bytes = (root / "source_manifest.json").read_bytes()
    expected = json.loads(manifest_bytes)["files"][KERNEL_PATH]
    actual = hashlib.sha256((root / KERNEL_PATH).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("Reference kernel does not match its frozen manifest")
    return dict(root=str(root), manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                kernel_sha256=actual)


def load_reference(root):
    identity = reference_identity(root)
    name = "tasks.occupancy_prediction.common._reference_" + identity["kernel_sha256"][:16]
    spec = importlib.util.spec_from_file_location(name, Path(root) / KERNEL_PATH)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module, identity


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)
    return copy.deepcopy(value)


def fixed_segment_plan(keys, volume):
    """Bounds for _edges keys in [0, volume]; the volume sentinel is excluded."""
    if keys.ndim != 1 or keys.dtype != torch.int32 or not 0 <= volume < 2 ** 31:
        raise ValueError("Expected one-dimensional int32 keys and an int32 volume")
    if keys.numel() >= 2 ** 31:
        raise ValueError("Segment offsets exceed the int32 range")
    ordered, order = keys.sort(stable=True)
    boundaries = torch.arange(volume + 1, device=keys.device, dtype=keys.dtype)
    offsets = torch.searchsorted(ordered, boundaries, out_int32=True)
    return order, offsets, boundaries[:-1]


@contextmanager
def kernel_candidate(profile="installed", kernel_root=None, reference_root=None, trace=None):
    """Never change formal defaults; restore all process-local hooks on exit."""
    if profile not in {"installed", "stride", "stride-tree", "stride-tree-cf", "fixed-segments"}:
        raise ValueError("Unknown diagnostic kernel profile")
    if (profile == "stride") != (kernel_root is not None):
        raise ValueError("Stride diagnosis requires exactly one frozen kernel root")
    if profile == "installed" and reference_root is None:
        yield
        return
    from . import fused_resampling as installed

    saved_coordinate = installed.coordinate_gradient
    saved_segments = installed.segment_input_gradient
    coordinate = load_reference(kernel_root)[0].coordinate_gradient if kernel_root else saved_coordinate
    if profile in {"stride-tree", "stride-tree-cf"}:
        from .stride_coordinates import coordinate_gradient
        coordinate = coordinate_gradient
    reference = load_reference(reference_root)[0].coordinate_gradient if reference_root else None
    segment = saved_segments
    if profile == "fixed-segments":
        from .kernel_candidates import fixed_segment_input_gradient
        segment = fixed_segment_input_gradient
    if profile == "stride-tree-cf":
        from .channel_first_segments import segment_input_gradient
        segment = segment_input_gradient

    def observed_segment(grad, keys, weights, shape):
        result = segment(grad, keys, weights, shape)
        if trace is not None and reference_root and "first_segment_difference" not in trace:
            from tasks.occupancy_prediction.tools.diagnose_prepared_replay import compare_trees
            trace["segment_calls_checked"] = trace.get("segment_calls_checked", 0) + 1
            expected = saved_segments(grad, keys, weights, shape)
            if not torch.equal(expected, result) or not result.is_contiguous():
                trace["first_segment_difference"] = dict(
                    call=trace["segment_calls_checked"], step=trace.get("step"),
                    shape=list(shape), incoming_shape=list(grad.shape),
                    contiguous=result.is_contiguous(), comparison=compare_trees(expected, result))
        return result

    def observed_coordinate(grad, image, grid, padding, align):
        result = coordinate(grad, image, grid, padding, align)
        if reference is not None and trace is not None and "first_difference" not in trace:
            from tasks.occupancy_prediction.tools.diagnose_prepared_replay import compare_trees
            trace["calls_checked"] = trace.get("calls_checked", 0) + 1
            expected = reference(grad, image, grid, padding, align)
            if not torch.equal(expected, result):
                trace["first_difference"] = dict(
                    call=trace["calls_checked"], step=trace.get("step"),
                    inputs={name: dict(shape=list(t.shape), stride=list(t.stride()))
                            for name, t in (("image", image), ("incoming", grad), ("grid", grid))},
                    comparison=compare_trees(expected, result))
        return result

    installed.coordinate_gradient = observed_coordinate
    installed.segment_input_gradient = observed_segment if profile == "stride-tree-cf" else segment
    try:
        yield
    finally:
        installed.coordinate_gradient = saved_coordinate
        installed.segment_input_gradient = saved_segments
