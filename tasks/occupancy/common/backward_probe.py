"""Bounded, opt-in native backward repeat probes; never used by formal training."""

from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map


def _cpu(value):
    return value.detach().cpu() if torch.is_tensor(value) else value


def _clone(value):
    return value.detach().clone() if torch.is_tensor(value) else value


class BackwardProbe(TorchDispatchMode):
    """Repeat pure native backward calls on their real inputs, preserving first output."""

    def __init__(self, output: Path):
        super().__init__()
        self.output = output
        self.calls = Counter()
        self.first = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        name = str(func)
        if self.first is not None or "backward" not in name or func._schema.is_mutable:
            return result
        self.calls[name] += 1
        first, spec = tree_flatten(result)
        for repeat in range(2):
            again, again_spec = tree_flatten(func(*args, **kwargs))
            if spec != again_spec:
                raise RuntimeError("Native backward changed its output structure")
            differences = []
            for index, (a, b) in enumerate(zip(first, again)):
                if torch.is_tensor(a) and not torch.equal(a, b):
                    differences.append(dict(index=index, shape=list(a.shape),
                                            max_absolute=float((a - b).abs().max())))
            if differences:
                self.first = dict(operator=name, occurrence=self.calls[name], repeat=repeat + 1,
                                  differences=differences)
                self.output.parent.mkdir(parents=True, exist_ok=True)
                torch.save(dict(args=tree_map(_cpu, args), kwargs=tree_map(_cpu, kwargs),
                                outputs=tree_map(_cpu, result), repeated=tree_map(_cpu, again),
                                evidence=self.first), self.output)
                break
        return result


@contextmanager
def extension_probe(output: Path):
    """Cover legacy pybind attention/DCN backwards invisible to TorchDispatchMode."""
    from mmcv import _ext
    rows, originals = [], {}
    names = ("deform_conv_backward_input", "deform_conv_backward_parameters",
             "modulated_deform_conv_backward", "ms_deform_attn_backward")
    for name in names:
        native = getattr(_ext, name, None)
        if native is None:
            continue
        originals[name] = native

        def wrapped(*args, _native=native, _name=name, **kwargs):
            if any(row["differences"] for row in rows):
                return _native(*args, **kwargs)
            before = tree_map(_clone, args)
            replay = tree_map(_clone, args)
            result = _native(*args, **kwargs)
            _native(*replay, **kwargs)
            deltas = []
            for index, (a, b) in enumerate(zip(args, replay)):
                if torch.is_tensor(a) and not torch.equal(a, b):
                    deltas.append(dict(index=index, shape=list(a.shape),
                                       max_absolute=float((a - b).abs().max())))
            evidence = dict(operator=_name, differences=deltas)
            rows.append(evidence)
            if deltas:
                path = output.with_name(output.stem + f"_{_name}_{len(rows)}.pt")
                torch.save(dict(args=tree_map(_cpu, before), kwargs=kwargs,
                                outputs=tree_map(_cpu, args), repeated=tree_map(_cpu, replay),
                                evidence=evidence), path)
            return result

        setattr(_ext, name, wrapped)
    try:
        yield rows
    finally:
        for name, native in originals.items():
            setattr(_ext, name, native)
