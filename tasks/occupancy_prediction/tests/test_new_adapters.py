"""Input geometry and pinned native transformations; not accelerator qualification."""

import ast
import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tasks.occupancy_prediction.common.bevdet_inputs import bevdet_inputs
from tasks.occupancy_prediction.tests.test_sparse_sampling import function_from_source

UPSTREAM = Path(os.environ.get("OCC_UPSTREAM", "temp/occupancy-upstream"))


@pytest.mark.parametrize("model", ["occformer", "panoocc", "cotr", "opus"])
def test_pinned_transformations_compile(model):
    root = UPSTREAM / model
    if not root.exists():
        pytest.skip("Fetch the pinned upstream for source tests")
    adapter = importlib.import_module(f"tasks.occupancy_prediction.{model}.adapter")
    for relative, edits in getattr(adapter, "PATCHES", {}).items():
        source = (root / relative).read_text(encoding="utf-8")
        for before, after, count in edits:
            assert source.count(before) == count
            source = source.replace(before, after)
        compile(source, relative, "exec")


def test_bevdet_temporal_pose_and_camera_order():
    pytest.importorskip("torch")
    images = np.zeros((3, 4, 3, 704, 1280), np.float32)
    for t in range(3):
        for c in range(4):
            images[t, c] = 10*t+c
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, 0, 3] = [0, 2, 4]
    local = np.tile(np.eye(4), (3, 4, 1, 1))
    local[:, :, 1, 3] = np.arange(4)
    cams = np.linalg.inv(poses[-1]) @ poses[:, None] @ local
    sensor = dict(images=images, ego_to_global=poses, camera_to_reference=cams,
                  intrinsics=np.tile(np.eye(4), (3, 4, 1, 1)))
    inputs = bevdet_inputs(sensor, "cpu", temporal=True)
    np.testing.assert_allclose(inputs[0][0, :, 0, 0, 0]*58.395+123.675,
                               [20, 10, 0, 21, 11, 1, 22, 12, 2, 23, 13, 3], atol=1e-5)
    np.testing.assert_allclose(inputs[1][0].numpy(), local[::-1].reshape(12, 4, 4))
    recovered = np.linalg.inv(inputs[2][0, 0].numpy()) @ inputs[2][0].numpy() @ inputs[1][0].numpy()
    np.testing.assert_allclose(recovered, cams[::-1].reshape(12, 4, 4))
    assert tuple(inputs[3].shape) == (1, 12, 3, 3)
    assert tuple(inputs[-1].shape) == (1, 3, 3)


def test_occformer_supervision_centers_exclude_unknown():
    from tasks.occupancy_prediction.occformer.adapter import labeled_centers

    labels = np.full((2, 2, 2), 255, dtype=np.uint8)
    labels[0, 1, 0] = 0
    labels[1, 0, 1] = 16
    points = labeled_centers(labels)
    np.testing.assert_allclose(points[:, :3], [[-39.8, -39.4, -3.8], [-39.4, -39.8, -3.4]])
    assert points[:, 3].tolist() == [0, 16]
    with pytest.raises(ValueError):
        labeled_centers(np.full((1, 1, 1), 255))


def test_new_models_keep_formal_configuration_guards(tmp_path):
    from tasks.occupancy_prediction.common.formal import validate_config
    from tasks.occupancy_prediction.tests.test_formal import config

    for model in ("flashocc", "unknown"):
        with pytest.raises(ValueError, match="authorized"):
            validate_config(dict(config.__wrapped__(tmp_path), model=model))
    base = config.__wrapped__(tmp_path)
    validate_config(dict(base, model="cotr", backbone_lr_mult=1))
    validate_config(dict(base, model="opus"))
    with pytest.raises(ValueError, match="uniform"):
        validate_config(dict(base, model="cotr", backbone_lr_mult=0.1))


def test_occformer_camera_only_voxel_prediction_preserves_native_output():
    torch = pytest.importorskip("torch")
    from tasks.occupancy_prediction.occformer.adapter import HEAD, PATCHES

    path = UPSTREAM / "occformer" / HEAD / "mask2former_nusc_occ.py"
    if not path.exists():
        pytest.skip("Fetch pinned OccFormer for prediction regression")
    source = path.read_text()
    for before, after, count in PATCHES[HEAD + "mask2former_nusc_occ.py"]:
        assert source.count(before) == count
        source = source.replace(before, after)
    method = next(n for n in ast.walk(ast.parse(source))
                  if isinstance(n, ast.FunctionDef) and n.name == "simple_test")
    scope = {"F": torch.nn.functional}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    predict = scope["simple_test"]
    scores, masks = torch.ones(1, 2, 18), torch.ones(1, 2, 2, 2, 2)

    class Head:
        align_corners = True

        def __call__(self, *args):
            return [scores], [masks]

        def format_results(self, cls, mask):
            return torch.einsum("bqc,bqxyz->bcxyz", cls.softmax(-1)[..., :-1], mask.sigmoid())

        def forward_lidarseg(self, **kwargs):
            assert kwargs["points"] is not None
            return "point-output"

    head = Head()
    metadata = [{"occ_size": (4, 4, 4)}]
    camera_only = predict(head, None, metadata)
    with_points = predict(head, None, metadata, points=[torch.ones(1, 4)])
    torch.testing.assert_close(camera_only["output_voxels"][0], with_points["output_voxels"][0])
    assert camera_only["output_points"] is None
    assert with_points["output_points"] == "point-output"


def test_legacy_overlay_does_not_modify_shared_cache(tmp_path, monkeypatch):
    from tasks.occupancy_prediction.tools.prepare_legacy_env import main

    base, root = tmp_path / "base", tmp_path / "isolated"
    for name in ("yapf", "yapf_third_party"):
        package = base / "python_deps" / name
        package.mkdir(parents=True)
        (package / "__init__.py").write_text('__version__ = "test"\n')
        (package / "corrupt.pickle").write_bytes(b"")
    monkeypatch.setattr("sys.argv", ["prepare", "--root", str(root), "--base-runtime", str(base)])
    main()
    assert (root / "env/yapf_prepared.json").exists()
    for name in ("yapf", "yapf_third_party"):
        assert (base / "python_deps" / name / "corrupt.pickle").exists()
        assert not (root / "env" / name / "corrupt.pickle").exists()
    main()


def test_cotr_prediction_unwraps_native_dictionary(monkeypatch):
    from tasks.occupancy_prediction.cotr import adapter

    native = np.array([[[[16, 0], [1, 15]]]], dtype=np.uint8)
    instance = adapter.Adapter.__new__(adapter.Adapter)
    instance.device = "cpu"
    instance.model = SimpleNamespace(simple_test=lambda **kwargs: [{"occ": native}])
    monkeypatch.setattr(adapter, "bevdet_inputs", lambda *args, **kwargs: None)
    monkeypatch.setattr(adapter, "current_metadata", lambda sensor: [{}])
    np.testing.assert_array_equal(instance.predict({}), np.array([[[0, 1], [2, 16]]]))


def test_opus_temporal_group_sampler_values_and_gradients():
    torch = pytest.importorskip("torch")
    from tasks.occupancy_prediction.opus.adapter import PATCHES

    root = UPSTREAM / "opus"
    if not root.exists():
        pytest.skip("Fetch pinned OPUS for sampler regression")
    scope = dict(torch=torch, F=torch.nn.functional, DUMP=SimpleNamespace(enabled=False))
    scope["msmv_sampling"] = function_from_source(root / "models/csrc/wrapper.py", "msmv_sampling_pytorch", scope)
    sampler = function_from_source(root / "models/opusv1/opus_sampling.py", "sampling_4d", scope,
                                   PATCHES["models/opusv1/opus_sampling.py"])
    b, q, t, g, p, levels = 2, 3, 2, 4, 2, 2
    points = torch.ones(b, q, t, g, p, 3)
    projection = torch.eye(4).repeat(b, t*4, 1, 1)
    projection[:, :, 0, 3] = 100
    projection[:, 2::4, 0, 3] = 0
    features = [torch.arange(b*t*g, dtype=torch.float32)[:, None, None, None, None]
                .expand(-1, 1, 4, 2, 2).clone() + 10*(level+1) for level in range(levels)]
    weights = torch.arange(b*q*g*t*p*levels, dtype=torch.float32).reshape(b, q, g, t, p, levels).requires_grad_()
    got = sampler(points, features, weights, projection, 4, 4, num_views=4)
    expected = torch.zeros(b, q, g, t, p, 1)
    for bi in range(b):
        for ti in range(t):
            for gi in range(g):
                row = (bi*t+ti)*g+gi
                expected[bi, :, gi, ti, :, 0] = sum(
                    weights[bi, :, gi, ti, :, level]*(row+10*(level+1)) for level in range(levels))
    expected = expected.flatten(3, 4)
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(torch.autograd.grad(got.square().sum(), weights, retain_graph=True)[0],
                               torch.autograd.grad(expected.square().sum(), weights)[0])
