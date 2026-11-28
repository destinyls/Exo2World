"""Register the native map-free graph without importing unused map/point heads."""
import importlib
import sys
import types
from pathlib import Path


def namespace(name, root):
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__path__ = [str(root / name.replace('.', '/'))]
        sys.modules[name] = module
        if '.' in name:
            parent, child = name.rsplit('.', 1)
            setattr(sys.modules[parent], child, module)
    return sys.modules[name]


def register():
    root = Path(__file__).parent
    import mmdet.models  # noqa: F401
    import mmseg.models  # noqa: F401
    from compat import enable_ddp_checkpoint, enable_hcu_dcn, enable_mmcv_logging
    from mmdet.models.necks import FPN
    from mmengine.registry import Registry
    from mmseg.registry import MODELS
    enable_hcu_dcn()
    enable_ddp_checkpoint()
    enable_mmcv_logging()
    if MODELS.get('FPN') is None:
        MODELS.register_module(module=FPN)
    for name in ('model', 'model.utils', 'model.segmentor', 'model.lifter',
                 'model.encoder', 'model.encoder.gaussian_encoder', 'model.encoder.temporal_encoder',
                 'model.head', 'model.head.localagg', 'model.detectors', 'model.ops',
                 'model.backbones_2d', 'model.backbones_2d.map_to_bev', 'model.backbones_3d',
                 'model.backbones_3d.pfe', 'model.backbones_3d.vfe', 'model.dense_heads',
                 'model.roi_heads', 'model.model_utils', 'model.planner', 'model.planner.modules', 'loss'):
        namespace(name, root)
    losses = sys.modules['loss']
    losses.OPENOCC_LOSS = Registry('gaussianad_map_free_loss')
    for name in ('model.lifter.gaussian_lifter', 'model.encoder.gaussian_encoder.anchor_encoder_module',
                 'model.encoder.gaussian_encoder.deformable_module', 'model.encoder.gaussian_encoder.refine_module',
                 'model.encoder.gaussian_encoder.spconv3d_module', 'model.encoder.gaussian_encoder.ffn_module',
                 'model.encoder.gaussian_encoder.gaussian_encoder',
                 'model.encoder.temporal_encoder.gaussian_temporal_encoder',
                 'model.head.gaussian_head', 'model.backbones_3d.spconv_backbone_voxelnext',
                 'model.dense_heads.voxelnext_head', 'model.backbones_3d.vfe.mean_vfe',
                 'model.detectors.voxelnext', 'model.planner.modules.custom_base_transformer_layer',
                 'model.planner.VAD_transformer', 'model.planner.planner',
                 'model.segmentor.bev_segmentor', 'loss.occupancy_loss', 'loss.occupancy_loss_flow',
                 'loss.detection_loss', 'loss.plan_loss'):
        importlib.import_module(name)
    from model.backbones_3d.vfe.mean_vfe import MeanVFE
    sys.modules['model.backbones_3d.vfe'].__all__ = {'MeanVFE': MeanVFE}
    return losses.OPENOCC_LOSS
