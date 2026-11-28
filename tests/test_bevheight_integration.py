from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tasks.detection_3d.bevheight.runtime import configuration as height_config
from tasks.detection_3d.bevheight_plus.geometry import height_calibration, lift_height, project_supervision
from tasks.detection_3d.bevheight_plus.losses import height_loss
from tasks.detection_3d.bevheight_plus.runtime import configuration, initialize_fusion
from tasks.detection_3d.common.image_geometry import ImageGeometry


def camera(height=-.4, pitch=0., yaw=0.):
    # Camera right/down/forward to model right/forward/up.
    base = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    c, s = np.cos(pitch), np.sin(pitch)
    rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    matrix = np.eye(4)
    matrix[:3, :3] = rz @ rx @ base
    matrix[:3, 3] = [1., 2., height]
    return matrix


@pytest.mark.parametrize("height", [-.4, 0., 1.7])
@pytest.mark.parametrize("pitch,yaw", [(0., 0.), (.12, 1.4), (-.21, 3.14)])
def test_signed_height_roundtrip(height, pitch, yaw):
    matrix = camera(height, pitch, yaw)
    virtual, reference = height_calibration(matrix)
    np.testing.assert_allclose(reference, [height], atol=1e-7)
    np.testing.assert_allclose(virtual[:3, :3] @ -matrix[2, :3], [0, 1, 0], atol=1e-6)
    k = np.array([[800., 0, 640], [0, 800, 352], [0, 0, 1]])
    cam_points = np.array([[1, 2, 10.], [-2, -1, 30.]])
    xyz = cam_points @ matrix[:3, :3].T + matrix[:3, 3]
    uv = cam_points @ k.T
    uzh = np.c_[uv[:, :2] / uv[:, 2:3], xyz[:, 2]]
    result, valid = lift_height(torch.tensor(uzh), torch.tensor(matrix), torch.tensor(k))
    assert valid.all()
    np.testing.assert_allclose(result.numpy(), xyz, atol=1e-8)


def test_parallel_antiparallel_horizon_and_backward_are_finite():
    for rotation in (np.eye(3), np.diag([1., -1., -1.])):
        m = np.eye(4)
        m[:3, :3] = rotation @ camera()[:3, :3]
        v, _ = height_calibration(m)
        assert np.isfinite(v).all()
        assert np.linalg.det(v[:3, :3]) == pytest.approx(1.)
    points = torch.tensor([[0., 0., 1.], [0., 1., 1.], [0., 1., -1.]], requires_grad=True)
    xyz, valid = lift_height(points, torch.tensor(camera(), dtype=torch.float32), torch.eye(3))
    assert valid.tolist() == [False, False, True]
    xyz.sum().backward()
    assert torch.isfinite(xyz).all() and torch.isfinite(points.grad).all()


def test_supervision_pairs_visibility_and_zero_height():
    m = camera(height=0.)
    points = np.array([[0., 10., 0.], [0., 20., 0.], [1., -5., 0.]]) + [1., 2., 0.]
    k = np.array([[800., 0, 640], [0, 800, 352], [0, 0, 1]])
    depth, height, valid = project_supervision(points, m, k, ImageGeometry("original"))
    assert valid.sum() == 1
    assert depth[352, 640] == 10 and height[352, 640] == 0 and valid[352, 640]


@pytest.mark.parametrize("value,index", [(-4., 0), (0., 4), (1.9, 5)])
def test_height_target_no_shift_or_zero_mask(value, index):
    view = SimpleNamespace(downsample=2, grid_config={"height": [-4., 2., 6]}, loss_depth_weight=1.)
    labels = torch.tensor([[[[value, -3.], [-3., -3.]]]])
    depth = torch.tensor([[[[2., 5.], [0., 0.]]]])
    valid = depth > 0
    p = torch.full((1, 6, 1, 1), .1)
    p[:, index] = .9
    p.requires_grad_(True)
    loss = height_loss(view, labels, depth, valid, p)
    assert loss.item() == pytest.approx(float(-6 * np.log(.9)), abs=1e-5)
    loss.backward()
    assert p.grad[0, index] < 0


def test_empty_height_has_finite_zero_gradient():
    view = SimpleNamespace(downsample=2, grid_config={"height": [-4., 2., 6]}, loss_depth_weight=1.)
    p = torch.full((1, 6, 1, 1), .2, requires_grad=True)
    empty = torch.zeros(1, 1, 2, 2)
    loss = height_loss(view, empty, empty, empty.bool(), p)
    loss.backward()
    assert loss.item() == 0 and torch.equal(p.grad, torch.zeros_like(p))


def test_profiles_remain_distinct_and_original_resolution():
    geometry = ImageGeometry("original")
    height = height_config(geometry)
    fusion = configuration(geometry, "fusion")
    depth = configuration(geometry, "depth")
    assert height["model"]["backbone_conf"]["d_bound"] == [-4., 2., 90]
    assert height["model"]["backbone_conf"]["final_dim"] == [704, 1280]
    assert fusion["model"]["img_view_transformer"]["input_size"] == [704, 1280]
    assert fusion["model"]["use_height"] == 2 and depth["model"]["use_height"] == 0
    assert fusion["model"]["num_adj"] == 8
    assert fusion["model"]["img_bev_encoder_backbone"]["numC_input"] == 160 * 9
    assert not fusion["cbgs"] and not fusion["profile"]["formal_ready"]


def test_stage_transfer_rejects_partial_and_freezes_only_transfer():
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.img_backbone = torch.nn.Linear(2, 2)
            self.img_neck = torch.nn.Linear(2, 2)
            self.img_view_transformer = torch.nn.Module()
            self.img_view_transformer.depth_net = torch.nn.Module()
            self.img_view_transformer.depth_net.depth_conv = torch.nn.Linear(2, 2)
            self.img_view_transformer.depth_net.height_layer = torch.nn.Linear(2, 2)
            self.fusion = torch.nn.Linear(2, 2)
    model = Fake()
    source = {k: torch.ones_like(v) for k, v in model.state_dict().items()
              if not k.startswith("fusion") and ".height_layer." not in k}
    with pytest.raises(ValueError, match="mismatch"):
        initialize_fusion(model, {})
    initialize_fusion(model, source)
    assert not model.img_backbone.weight.requires_grad
    assert model.img_view_transformer.depth_net.height_layer.weight.requires_grad
    assert model.fusion.weight.requires_grad


@pytest.mark.parametrize("name", ["bevheight_plus", "bevheight"])
def test_inference_adapter_never_opens_lidar_or_targets(tmp_path, name):
    from tasks.detection_3d.bevheight_plus.inputs import HeightAdapter, native_inputs
    from tasks.detection_3d.common.tests.test_additional_models import sample_for

    sample, _ = sample_for(tmp_path, name)
    batch = HeightAdapter(name, sample.policy, training=False).encode(sample)
    assert not {"boxes", "labels", "gt_depth", "gt_height", "height_valid"}.intersection(batch)
    assert batch["reference_heights"].shape == (len(sample.frames), 4, 1)
    if name == "bevheight_plus":
        inputs = native_inputs(batch)
        assert inputs[0].shape == (1, 36, 3, 448, 800)
        assert inputs[6].shape == (1, 36, 4, 4)
