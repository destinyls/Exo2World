"""Native 18-channel aggregation value/gradient check on the actual device."""
import importlib
import json
import sys
import types
from pathlib import Path

import torch


def run():
    root = Path(__file__).parent
    for name in ('model', 'model.head', 'model.head.localagg'):
        package = types.ModuleType(name)
        package.__path__ = [str(root / name.replace('.', '/'))]
        sys.modules[name] = package
    aggregator = importlib.import_module('model.head.localagg.local_aggregate').LocalAggregator(
        5, 8, 8, 8, [-2., -2., -2.], .5).cuda()
    torch.manual_seed(0)
    points = torch.tensor([[[.25, .25, .25], [.75, .25, .25], [.25, .75, .25]]], device='cuda')
    means = (torch.rand(1, 4, 3, device='cuda') * .2).requires_grad_()
    opacity = torch.rand(1, 4, device='cuda', requires_grad=True)
    semantic = torch.rand(1, 4, 18, device='cuda', requires_grad=True)
    scale = torch.full((1, 4, 3), .6, device='cuda', requires_grad=True)
    covariance = torch.diag_embed(scale.reciprocal().square())
    actual = aggregator(points, means, opacity, semantic, scale, covariance)
    delta = points[:, :, None] - means[:, None]
    power = -.5 * (delta.square() / scale[:, None].square()).sum(-1)
    expected = torch.einsum('bng,bgc->bnc', power.exp() * opacity[:, None], semantic)[0]
    weight = torch.randn_like(actual)
    variables = (means, opacity, semantic, scale)
    actual_grads = torch.autograd.grad((actual * weight).sum(), variables, retain_graph=True)
    expected_grads = torch.autograd.grad((expected * weight).sum(), variables)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    errors = {}
    for name, first, second in zip(('mean', 'opacity', 'semantic', 'scale'), actual_grads, expected_grads):
        torch.testing.assert_close(first, second, rtol=2e-3, atol=1e-4)
        errors[name] = float((first - second).abs().max())
    result = dict(status='passed', classes=18, shape=list(actual.shape),
                  output_max_error=float((actual - expected).abs().max()),
                  gradient_max_errors=errors, hip=torch.version.hip, torch=torch.__version__)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    run()
