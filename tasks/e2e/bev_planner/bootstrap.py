"""Register the native camera-only model atop an installed legacy framework.

The upstream checkout also vendors a complete MMDetection3D fork. Import only
the components used by this baseline; unused LiDAR/map registries stay unloaded.
Native BEV pooling is compiled in a task-private Torch extension cache.
"""
import hashlib
import importlib
import importlib.util
import sys
import types
from pathlib import Path


def register():
    root = Path(__file__).resolve().parent
    original = sys.path[:]
    sys.path[:] = [p for p in sys.path if Path(p or '.').resolve() != root]
    try:
        import mmdet3d.models
        import mmdet3d.ops
    finally:
        sys.path[:] = original
    if Path(mmdet3d.models.__file__).is_relative_to(root):
        raise RuntimeError('Use a separate installed legacy MMDetection3D framework')
    native = root / 'mmdet3d'

    def namespace(name, directory):
        if name in sys.modules:
            raise RuntimeError(f'Unexpected pre-registered native package: {name}')
        module = types.ModuleType(name)
        module.__path__ = [str(directory)]
        sys.modules[name] = module
        return module

    def load(name, relative):
        spec = importlib.util.spec_from_file_location(name, native / relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    fb = 'mmdet3d.models.fbbev'
    for part in ('', '.modules', '.utils', '.streampetr', '.planner_head', '.detectors',
                 '.view_transformation', '.view_transformation.forward_projection'):
        namespace(fb + part, native / 'models/fbbev' / part.lstrip('.').replace('.', '/'))
    utils = sys.modules[fb + '.utils']
    utils.save_tensor = importlib.import_module(fb + '.utils.bricks').save_tensor
    pool = 'mmdet3d.ops.bev_pool_v2'
    namespace(pool, native / 'ops/bev_pool_v2')
    sources = [native / 'ops/bev_pool_v2/src' / name for name in ('bev_pool.cpp', 'bev_pool_cuda.cu')]
    digest = hashlib.sha256(b''.join(p.read_bytes() for p in sources)).hexdigest()[:12]
    from torch.utils.cpp_extension import load as compile_extension
    extension = compile_extension('e2e_bevpool_' + digest, [str(p) for p in sources], verbose=False)
    sys.modules[pool + '.bev_pool_v2_ext'] = extension
    for name, path in (
        ('mmdet3d.models.backbones.e2e_native_resnet', 'models/backbones/resnet.py'),
        ('mmdet3d.models.necks.e2e_native_fpn', 'models/necks/fpn.py'),
        ('mmdet3d.models.necks.e2e_native_lss', 'models/necks/lss_fpn.py'),
    ):
        load(name, path)
    for suffix in ('streampetr.petr_transformer', 'modules.depth_net', 'view_transformation.forward_projection.view_transformer',
                   'planner_head.plan_loss', 'planner_head.naive_planner', 'detectors.bev_planner'):
        importlib.import_module(fb + '.' + suffix)
