"""Bounded, opt-in real COTR matching checks, never a formal model patch."""

from contextlib import contextmanager

import torch
from torch.overrides import TorchFunctionMode

from .matching_dot import matching_dot


class _CostMode(TorchFunctionMode):
    def __init__(self, dot, matrices, dots, capture_failure=None):
        self.dot, self.matrices, self.dots = dot, matrices, dots
        self.capture_failure = capture_failure

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.einsum and len(args) == 3 and args[0] == 'nc,mc->nm':
            if self.dot is not None:
                expected = func(*args, **kwargs)
                actual = self.dot(args[1], args[2])
                close = bool(torch.allclose(actual, expected, rtol=2e-4, atol=1e-5))
                error = (actual - expected).abs()
                limits = 1e-5 + 2e-4 * expected.abs()
                row = dict(shape=[*args[1].shape, args[2].shape[0]], close=close,
                           strides=[list(args[1].stride()), list(args[2].stride())],
                           max_absolute_error=float(error.max()),
                           outside_tolerance=int((error > limits).sum()),
                           max_tolerance_ratio=float((error / limits).max()))
                self.dots.append(row)
                if not close:
                    if self.capture_failure is not None:
                        # Save one trusted local diagnostic input, not all matching tensors.
                        with self.capture_failure.open('xb') as stream:
                            torch.save(dict(left=args[1].detach().cpu(), right=args[2].detach().cpu(),
                                            expected=expected.detach().cpu(), actual=actual.detach().cpu(),
                                            metadata=row,
                                            matmul_precision=torch.get_float32_matmul_precision(),
                                            allow_tf32=torch.backends.cuda.matmul.allow_tf32), stream)
                    raise RuntimeError('Real matching dot exceeds the original tolerance')
                return actual
        if func is torch.Tensor.detach and args[0].ndim == 2:
            self.matrices.append(args[0].detach().cpu().clone())
        return func(*args, **kwargs)


@contextmanager
def matching_assignment_diagnosis(model, enabled, record, *, dot=matching_dot, capture_failure=None):
    """Compare both matching paths on identical logits, returning the candidate.

    The upstream matcher already detaches the cost before Hungarian assignment.
    Scope no_grad and the einsum interception to that discrete operation only;
    the actual mask/classification losses keep their original gradient path.
    """
    if not enabled:
        yield
        return
    assigners = {}
    for module in model.modules():
        obj = getattr(module, 'assigner', None)
        if obj is not None and type(obj).__name__ == 'MaskHungarianAssigner3D':
            assigners[id(obj)] = obj
    if not assigners:
        raise RuntimeError('No COTR MaskHungarianAssigner3D found')
    originals = []
    record.update(assigners=len(assigners), calls=[], throughput_usable=False)

    def wrap(original):
        def checked(*args, **kwargs):
            if len(record['calls']) >= 1024:
                raise RuntimeError('Matching trace exceeds bounded diagnosis')
            reference_costs, candidate_costs, dots = [], [], []
            row = dict(passed=False, dots=dots)
            record['calls'].append(row)
            with torch.no_grad(), _CostMode(None, reference_costs, []):
                expected = original(*args, **kwargs)
            with torch.no_grad(), _CostMode(dot, candidate_costs, dots, capture_failure):
                actual = original(*args, **kwargs)
            expected_count = 1 if expected.num_gts and expected.gt_inds.numel() else 0
            cost_count_ok = len(reference_costs) == len(candidate_costs) == expected_count
            cost_close = cost_count_ok and all(
                torch.allclose(a, b, rtol=2e-4, atol=1e-5)
                for a, b in zip(candidate_costs, reference_costs))
            assignment_equal = (actual.num_gts == expected.num_gts
                                and torch.equal(actual.gt_inds, expected.gt_inds)
                                and torch.equal(actual.labels, expected.labels))
            row.update(cost_count=len(reference_costs), cost_close=cost_close,
                       assignment_equal=assignment_equal,
                       cost_max_absolute_error=max(
                           (float((a - b).abs().max()) for a, b in zip(candidate_costs, reference_costs)),
                           default=0.0),
                       passed=bool(cost_close and assignment_equal))
            if not row['passed']:
                raise RuntimeError('Real matching cost or exact Hungarian assignment changed')
            return actual
        return checked

    try:
        for obj in assigners.values():
            old = obj.__dict__.get('assign')
            had_override = 'assign' in obj.__dict__
            originals.append((obj, old, had_override))
            obj.assign = wrap(obj.assign)
        yield
        if not record['calls'] or not any(row['dots'] for row in record['calls']):
            raise RuntimeError('No real matching dots were checked')
    finally:
        for obj, old, had_override in originals:
            if had_override:
                obj.assign = old
            else:
                del obj.assign
