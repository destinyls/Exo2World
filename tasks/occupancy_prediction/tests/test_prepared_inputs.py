import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from tasks.occupancy_prediction.common.prepared_inputs import prepare_training_sample
from tasks.occupancy_prediction.common.qualification import state_digest


@pytest.mark.parametrize("name", ["occformer", "panoocc", "cotr", "opus"])
def test_prepared_native_inputs_are_exact_and_do_not_change_rng(name, monkeypatch):
    torch = pytest.importorskip("torch")
    module = importlib.import_module(f"tasks.occupancy_prediction.{name}.adapter")
    instance = module.Adapter.__new__(module.Adapter)
    instance.device = "cpu"
    instance.model = SimpleNamespace(forward_train=lambda **kwargs: kwargs)
    if hasattr(module, "depth_target"):
        monkeypatch.setattr(module, "depth_target", lambda sensor: np.ones((4, 704, 1280), np.float32))
    images = np.broadcast_to(np.arange(24, dtype=np.float32).reshape(2, 4, 3, 1, 1),
                              (2, 4, 3, 704, 1280))
    sensor = dict(frame_id="gt:sample", scene_token="scene", images=images,
                  ego2img=np.tile(np.eye(4), (2, 4, 1, 1)),
                  intrinsics=np.tile(np.eye(4), (2, 4, 1, 1)),
                  camera_to_reference=np.tile(np.eye(4), (2, 4, 1, 1)),
                  ego_to_global=np.tile(np.eye(4), (2, 1, 1)), timestamps=np.array([-.5, 0.]),
                  filenames=[["a", "b", "c", "d"]]*2, timestamp=1.)
    target = np.array([0, 1, 16, 255, 3, 5, 0, 16], np.uint8).reshape(2, 2, 2)
    before = state_digest(sensor)
    rng = state_digest((np.random.get_state(), torch.get_rng_state()))
    expected = state_digest(instance.loss(sensor, target))
    prepared = prepare_training_sample(instance, sensor, target, pin_memory=False)
    assert state_digest(instance.loss(prepared, target)) == expected
    assert state_digest(sensor) == before
    assert state_digest((np.random.get_state(), torch.get_rng_state())) == rng
    with pytest.raises(ValueError, match="already prepared"):
        prepare_training_sample(instance, prepared, target, pin_memory=False)
    with pytest.raises(ValueError, match="identity"):
        instance.loss(dict(prepared, frame_id="other"), target)
    changed = target.copy()
    changed[0, 0, 0] = 1
    with pytest.raises(ValueError, match="identity"):
        instance.loss(prepared, changed)


def test_host_preparation_rejects_gradient_inputs():
    torch = pytest.importorskip("torch")
    adapter = SimpleNamespace(loss_inputs=lambda *args: {"img": torch.ones(1, requires_grad=True)})
    with pytest.raises(ValueError, match="Host preparation"):
        prepare_training_sample(adapter, {"frame_id": "a"}, np.zeros(1), pin_memory=False)
