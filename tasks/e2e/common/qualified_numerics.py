"""Reuse a passed short numerical contract in the bounded performance driver."""
import json
import os
from contextlib import ExitStack
from pathlib import Path

import torch

from .performance import numerical_gate
from .protocol import sha256


def load_contract(receipts, parent, current=Path('.')):
    if not numerical_gate(receipts)['passed']:
        raise ValueError('Numerical qualification did not pass; prefetch remains disabled')
    receipt = json.loads((receipts/'rank_0.json').read_text())
    manifest_path = parent/'runtime_manifest.json'
    if sha256(manifest_path) != receipt['runtime_sha256']:
        raise ValueError('Qualification/runtime identity mismatch')
    previous = json.loads(manifest_path.read_text())
    manifest = json.loads((current/'runtime_manifest.json').read_text())
    if manifest['model'] != previous['model']:
        raise ValueError('Qualification model changed')
    # The early two-update GenAD pass did not survive later updates. Require
    # the GRU repair and the extended check, rather than accepting that receipt.
    if manifest['model'] == 'genad':
        if not receipt.get('ordered_gru') or any(len(rows) < 8 for rows in receipt['trials'].values()):
            raise ValueError('This model has no approved extended numerical profile; prefetch remains disabled')
    elif manifest['model'] == 'gaussianad':
        required = ('ordered_grid', 'ordered_coalesce', 'exact_spconv', 'ordered_sparse',
                    'ordered_cross_entropy', 'ordered_dcn', 'ordered_gaussian_aggregation')
        if not all(receipt.get(key) for key in required) or any(len(rows) < 4 for rows in receipt['trials'].values()):
            raise ValueError('This model has no approved extended numerical profile; prefetch remains disabled')
    elif manifest['model'] != 'bev_planner':
        raise ValueError('This model has no approved extended numerical profile; prefetch remains disabled')
    # Drivers/reporting may evolve; all model, input and operator sources must
    # still match the already tested runtime. Compare small source manifests.
    drivers = {'e2e_common/benchmark.py', 'e2e_common/performance.py',
               'e2e_common/qualified_numerics.py', 'e2e_common/numerics.py'}
    optional = {'ordered_conv_bias': 'ordered_conv.py', 'ordered_sparse': 'ordered_sparse.py',
                'ordered_cross_entropy': 'ordered_loss.py', 'ordered_deform': 'ordered_deform.py',
                'ordered_dcn': 'ordered_dcn.py', 'ordered_gru': 'ordered_gru.py',
                'ordered_gaussian_aggregation': 'ordered_gaussian_aggregation.py'}
    drivers.update(f'e2e_common/{path}' for flag, path in optional.items() if not receipt.get(flag))
    if not receipt.get('ordered_gaussian_aggregation'):
        drivers.add('e2e_common/gaussian_level_vjp.py')
    if not receipt.get('ordered_sparse'):
        drivers.add('e2e_common/sparse_indexed_add.py')
        drivers.add('e2e_common/sparse_pair_plan.py')
    for path in previous['files'].keys() | manifest['files'].keys():
        if path in drivers or path.endswith('.md'):
            continue
        if previous['files'].get(path) != manifest['files'].get(path):
            raise ValueError(f'Qualified source changed: {path}')
    if not receipt.get('strict_determinism') or not receipt.get('deterministic_conv'):
        raise ValueError('This profile requires the strict, deterministic-convolution qualification')
    if receipt['bucket_view']:
        raise ValueError('Only the qualified prefetch-only profile is supported')
    return receipt


class QualifiedNumerics(ExitStack):
    """Scoped backend/operator settings, identical in both timed modes."""
    def __init__(self, receipt):
        super().__init__()
        self.receipt = receipt

    def __enter__(self):
        super().__enter__()
        benchmark, deterministic = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
        strict = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        self.callback(setattr, torch.backends.cudnn, 'benchmark', benchmark)
        self.callback(setattr, torch.backends.cudnn, 'deterministic', deterministic)
        self.callback(torch.use_deterministic_algorithms, strict, warn_only=warn)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if self.receipt.get('ordered_grid'):
            from .ordered_grid import installed
            self.enter_context(installed())
        if self.receipt.get('ordered_cross_entropy'):
            from .ordered_loss import installed
            self.enter_context(installed())
        if self.receipt.get('exact_spconv'):
            self.environment('SPCONV_ALLOW_INEXACT_FUSED_FP32', '0')
            self.environment('SPCONV_USE_EXPLICIT_BWD', '1')
        if self.receipt.get('ordered_coalesce'):
            self.environment('GAUSSIANAD_ORDERED_COALESCE', '1')
        if self.receipt.get('ordered_sparse'):
            from .ordered_sparse import installed
            self.enter_context(installed())
        return self

    def environment(self, name, value):
        old = os.environ.get(name)
        if old is None:
            self.callback(os.environ.pop, name, None)
        else:
            self.callback(os.environ.__setitem__, name, old)
        os.environ[name] = value

    def model_ready(self, model, device):
        if self.receipt.get('ordered_conv_bias'):
            from .ordered_conv import installed
            self.enter_context(installed(model))
        if self.receipt.get('ordered_deform'):
            from .ordered_deform import installed
            self.enter_context(installed(device))
        if self.receipt.get('ordered_gru'):
            from .ordered_gru import installed
            self.enter_context(installed(model))
        if self.receipt.get('exact_spconv'):
            import spconv.pytorch.ops as sparse_ops
            if sparse_ops._ALLOW_INEXACT_FUSED_FP32:
                raise ValueError('Inexact sparse route remains active')
        if self.receipt.get('ordered_dcn'):
            from .ordered_dcn import installed
            self.enter_context(installed(device))
        if self.receipt.get('ordered_gaussian_aggregation'):
            from .ordered_gaussian_aggregation import installed
            self.enter_context(installed(device))
        torch.use_deterministic_algorithms(True)
