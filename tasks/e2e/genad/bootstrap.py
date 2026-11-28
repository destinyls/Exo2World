"""Register native GenAD model components without dataset or runner imports."""
import importlib
import sys
import types
from pathlib import Path


def register():
    root = Path(__file__).resolve().parent
    for name in ('projects', 'projects.mmdet3d_plugin',
                 'projects.mmdet3d_plugin.core', 'projects.mmdet3d_plugin.core.bbox',
                 'projects.mmdet3d_plugin.core.bbox.assigners',
                 'projects.mmdet3d_plugin.models', 'projects.mmdet3d_plugin.GenAD'):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(root / name.replace('.', '/'))]
            sys.modules[name] = package
    for suffix in ('core.bbox.match_costs', 'core.bbox.assigners.hungarian_assigner_3d',
                   'core.bbox.assigners.map_hungarian_assigner_3d', 'core.bbox.coders',
                   'GenAD.modules', 'GenAD.generator', 'GenAD.GenAD_transformer',
                   'GenAD.GenAD_head', 'GenAD.GenAD'):
        importlib.import_module('projects.mmdet3d_plugin.' + suffix)
