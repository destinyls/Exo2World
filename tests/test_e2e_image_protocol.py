"""Native-resolution pixels, projection, configuration and resume contracts."""
import copy
import importlib.util
import json
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from tasks.e2e.common.fourcam import FourCameraData, image_geometry
from tasks.e2e.common.image_protocol import (
    LEGACY,
    NATIVE,
    check_model_images,
    configure_images,
    freeze_image_protocol,
    image_spec,
    install_evaluation_contract,
    require_checkpoint_protocol,
    stage_config_helpers,
    validate_images,
)
from tasks.e2e.common.protocol import CAMERAS, SPEC


class Fields(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    __setattr__ = dict.__setitem__


def configuration():
    aug = dict(H=704, W=1280, final_dim=(256, 704), resize_lim=(.57, .63),
               bot_pct_lim=(0., 0.), rot_lim=(-5., 5.), rand_flip=True)
    return Fields(data=Fields({s: Fields(data_aug_conf=copy.deepcopy(aug)) for s in ('train', 'val', 'test')}),
                  custom_imports=dict(imports=[]), custom_hooks=[dict(type='ModelHook'), dict(type='SaveHook')],
                  load_from=None, data_aug_conf=copy.deepcopy(aug))


@pytest.fixture
def infos(tmp_path):
    # A row/column pattern catches both resampling and silent top cropping.
    y, x = np.indices((704, 1280))
    pixels = np.stack((x % 251, y % 251, (x + y) % 251), axis=-1).astype(np.uint8)
    path = tmp_path / 'rgb.png'
    Image.fromarray(pixels).save(path)
    intrinsic = np.array([[700., 0., 640.], [0., 710., 352.], [0., 0., 1.]])
    cam = dict(data_path=str(path), cam_intrinsic=intrinsic,
               sensor2lidar_rotation=np.eye(3), sensor2lidar_translation=np.zeros(3))
    row = dict(cams={c: copy.deepcopy(cam) for c in CAMERAS}, token='anchor', scene_token='scene',
               timestamp=1000000, ego2global_rotation=[1., 0., 0., 0.], ego2global_translation=[0., 0., 0.],
               lidar2ego_rotation=[1., 0., 0., 0.], lidar2ego_translation=[0., 0., 0.],
               gt_ego_fut_cmd=[1., 0., 0.])
    target = tmp_path / 'infos.pkl'
    target.write_bytes(pickle.dumps(dict(infos=[row], metadata=dict(coordinate_system=SPEC['coordinates']))))
    return target, pixels, intrinsic


@pytest.mark.parametrize('protocol,size', [(LEGACY, (704, 256)), (NATIVE, (1280, 704))])
def test_pixels_and_projected_points_use_same_geometry(infos, protocol, size):
    path, original, intrinsic = infos
    data = FourCameraData(path, image_protocol=protocol)
    tensor, meta = data.frame(0)
    assert tensor.shape == (4, 3, size[1], size[0])
    resized, crop, affine = image_geometry(protocol)
    expected = original if protocol == NATIVE else np.array(
        Image.fromarray(original).resize(resized, Image.Resampling.BILINEAR).crop(crop))
    normalized = ((expected.astype(np.float32) - [123.675, 116.28, 103.53]) /
                  [58.395, 57.12, 57.375]).astype(np.float32).transpose(2, 0, 1)
    np.testing.assert_array_equal(tensor[0].numpy(), normalized)
    assert meta['img_shape'] == [(size[1], size[0], 3)] * 4
    assert meta['pad_shape'] == meta['img_shape']
    point = np.array([2., -1., 10., 1.])
    k = np.eye(4)
    k[:3, :3] = intrinsic
    np.testing.assert_array_equal(meta['lidar2img'][0] @ point, (affine @ k).astype(np.float32) @ point)
    if protocol == NATIVE:
        np.testing.assert_array_equal(affine, np.eye(4))
        np.testing.assert_array_equal(meta['lidar2img'][0], k)


def test_legacy_default_remains_unchanged(infos):
    assert image_spec(LEGACY)['model_size'] == [704, 256]
    assert image_geometry()[1] == (0, 131, 704, 387)
    a = FourCameraData(infos[0])
    b = FourCameraData(infos[0], image_protocol=LEGACY)
    assert torch.equal(a.images(0), b.images(0))
    cfg = configuration()
    old = copy.deepcopy(cfg)
    configure_images(cfg, LEGACY)
    assert cfg.data == old.data
    assert cfg.custom_hooks == old.custom_hooks


def test_native_configuration_all_splits_and_hook_order():
    cfg = configuration()
    configure_images(cfg, NATIVE)
    assert validate_images(cfg) == NATIVE
    for split in ('train', 'val', 'test'):
        assert cfg.data[split].data_aug_conf['final_dim'] == (704, 1280)
    assert cfg.custom_hooks[0]['type'] == 'ModelHook'
    assert cfg.custom_hooks[1]['type'] == 'ImageProtocolContractHook'
    assert cfg.custom_hooks[-1]['type'] == 'SaveHook'
    assert cfg.custom_imports['imports'] == ['image_contract_hook']


@pytest.mark.parametrize('field,value', [('final_dim', (256, 704)), ('resize_lim', (.99, 1.)),
                                        ('bot_pct_lim', (.1, .1)), ('rot_lim', (-5., 5.)), ('rand_flip', True)])
def test_native_rejects_silent_augmentation(field, value):
    cfg = configuration()
    configure_images(cfg, NATIVE)
    cfg.data.val.data_aug_conf[field] = value
    with pytest.raises(ValueError):
        validate_images(cfg)


def test_no_cross_protocol_resume():
    require_checkpoint_protocol({'e2e_image_protocol': NATIVE}, NATIVE)
    for meta in ({}, {'e2e_image_protocol': LEGACY}):
        with pytest.raises(ValueError, match='Checkpoint image protocol differs'):
            require_checkpoint_protocol(meta, NATIVE)


def test_actual_image_guard_handles_test_augmentation_list():
    native = torch.empty(1, 4, 3, 704, 1280, device='meta')
    check_model_images(native, NATIVE)
    check_model_images([native], NATIVE)
    for image in (None, [], torch.empty(1, 4, 3, 256, 704, device='meta')):
        with pytest.raises(ValueError, match='Actual model tensor'):
            check_model_images(image, NATIVE)


def test_eval_contract_checks_loaded_checkpoint_without_second_load(monkeypatch):
    from tasks.e2e.common import image_protocol
    cfg = configuration()
    configure_images(cfg, NATIVE)
    calls = []
    state = {'meta': {'e2e_image_protocol': NATIVE}}
    runner = types.SimpleNamespace(load_checkpoint=lambda *a, **kw: calls.append(a) or state)
    mmcv = types.ModuleType('mmcv')
    mmcv.Config = types.SimpleNamespace(fromfile=lambda path: cfg)
    mmcv.runner = runner
    monkeypatch.setitem(sys.modules, 'mmcv', mmcv)
    monkeypatch.setattr(image_protocol, 'runtime_protocol', lambda: NATIVE)
    install_evaluation_contract('native.py')
    model = torch.nn.Module()
    assert runner.load_checkpoint(model, 'model.pth') is state
    assert len(calls) == 1 and len(model._forward_pre_hooks) == 1
    state['meta'] = {'e2e_image_protocol': LEGACY}
    with pytest.raises(ValueError, match='Checkpoint image protocol'):
        runner.load_checkpoint(torch.nn.Module(), 'legacy.pth')


def test_frozen_runtime_profile_is_portable_and_fails_closed(tmp_path):
    stage_config_helpers(tmp_path, NATIVE)
    spec = importlib.util.spec_from_file_location('isolated_image_profile', tmp_path / 'e2e_image_protocol.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.runtime_protocol() == NATIVE
    with pytest.raises(FileExistsError):
        freeze_image_protocol(tmp_path, LEGACY)
    (tmp_path / 'image_protocol.json').write_text(json.dumps(dict(id=NATIVE, model_size=[704, 256])))
    with pytest.raises(ValueError):
        module.runtime_protocol()


def test_unknown_profile_cannot_fall_back():
    with pytest.raises(ValueError):
        image_geometry('typo')


def test_prefetch_preserves_native_profile(infos):
    from tasks.e2e.common.pipeline import prepare_images
    data = FourCameraData(infos[0], image_protocol=NATIVE)
    prepared = prepare_images(data, 0, (0,))
    assert prepared.image_protocol == NATIVE and prepared.image_wh == (1280, 704)
    assert torch.equal(prepared.images(0), data.images(0))


def test_gaussian_image_metadata_follows_tensor_not_literal():
    source = (Path(__file__).resolve().parents[1] / 'tasks/e2e/gaussianad/adapter.py').read_text()
    assert 'torch.tensor(data.image_wh' in source
    assert 'torch.tensor([704., 256.]' not in source


def test_bev_projection_frustum_uses_native_size():
    source = (Path(__file__).resolve().parents[1] / 'tasks/e2e/bev_planner/adapter.py').read_text()
    assert 'cfg.model.forward_projection.input_size = (704, 1280)' in source
    assert 'image_geometry(data.image_protocol)' in source
