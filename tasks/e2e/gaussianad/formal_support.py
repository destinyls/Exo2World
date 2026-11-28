"""Reuse the accepted GaussianAD operator profile, without requalifying other models."""
import json
import shutil
from pathlib import Path

from e2e_common.protocol import sha256


def freeze_numerics(assets):
    source = Path('numerical_profile.json')
    profile = json.loads(source.read_text())
    if profile['status'] != 'passed' or profile['full_gradient_parameter_updates'] < 4:
        raise ValueError('Missing accepted eight-rank numerical profile')
    for name, digest in profile['operator_sources'].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f'Previously qualified operator changed: {name}')
    target = assets / source.name
    shutil.copy2(source, target)
    return dict(profile=source.name, sha256=sha256(target), prefetch=0, bucket_views=False,
                source='n27 eight-rank four-update numerical comparison',
                scope='operator evidence reused; native image train/recovery/full-val required separately')


def numerical_context(root, protocol):
    from e2e_common.qualified_numerics import QualifiedNumerics
    path = root / 'assets' / protocol['numerics']['profile']
    if sha256(path) != protocol['numerics']['sha256']:
        raise ValueError('Frozen numerical profile changed')
    profile = json.loads(path.read_text())
    for name, digest in profile['operator_sources'].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f'Numerical operator changed: {name}')
    return QualifiedNumerics(profile['settings'])
