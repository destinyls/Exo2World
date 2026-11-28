"""Load native LAW components without the unrelated nuScenes dataset plugin."""
import importlib
import sys
import types
from pathlib import Path


def register():
    root = Path(__file__).resolve().parent
    for name in ('projects', 'projects.mmdet3d_plugin',
                 'projects.mmdet3d_plugin.models', 'projects.mmdet3d_plugin.models.backbones',
                 'projects.mmdet3d_plugin.VAD', 'projects.mmdet3d_plugin.LAW'):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(root / name.replace('.', '/'))]
            sys.modules[name] = package
    base = importlib.import_module('projects.mmdet3d_plugin.VAD.VAD')
    sys.modules['projects.mmdet3d_plugin'].VAD = base.VAD
    for suffix in ('models.backbones.swin_3d', 'LAW.dense_heads', 'LAW.LAW'):
        importlib.import_module('projects.mmdet3d_plugin.' + suffix)
