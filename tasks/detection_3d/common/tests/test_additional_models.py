import ast
import copy
import importlib
import json
import math
import sys
import types
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from tasks.detection_3d.common.model_profiles import PROFILES, profile
from tasks.detection_3d.common.model_runtime import NativeDetector, bevdet_inputs
from tasks.detection_3d.common.multiview_inputs import IMAGE_AFFINE, MultiViewAdapter, project_targets
from tasks.detection_3d.common.schema import CAMERAS, Anchor, DetectionTargets, SensorFrame, TemporalSample
from tasks.detection_3d.common.upstream_runtime import configuration, namespace


def sample_for(tmp_path, name):
    policy = profile(name).policy()
    image = np.full((704, 1280, 3), [10, 40, 90], dtype=np.uint8)
    path = tmp_path / "image.png"
    assert cv2.imwrite(str(path), image)
    frames = []
    for i, offset in enumerate(policy.offsets_us):
        pose = np.eye(4)
        pose[0, 3] = i * .25
        cameras = {c: dict(path=str(path), intrinsic=[[800, 0, 640], [0, 800, 352], [0, 0, 1]],
                          camera_to_global=pose.tolist()) for c in CAMERAS}
        frames.append(SensorFrame(frame_id=f"gt:{i}", token=str(i), domain="gt", source_scene="scene",
                                  split="train", frame_index=35 + offset // 100000,
                                  timestamp_us=1_700_000_000_000_000 + offset, lidar_path="not-used",
                                  model_to_global=pose.tolist(), ego_rotation=[1, 0, 0, 0],
                                  ego_translation=pose[:3, 3].tolist(), cameras=cameras))
    anchor = Anchor(frames[-1].frame_id, 0, "gt:scene:p0")
    sample = TemporalSample(anchor, tuple(frames), (True,) * len(frames), policy)
    target = DetectionTargets(frames[-1].frame_id, [[0, 0, 2, 1, .5, .5, .2]], ["car"], [[1, 0]], [True])
    return sample, target


@pytest.mark.parametrize("name", PROFILES)
def test_configs_are_complete_json_stable_and_four_camera(name):
    cfg = configuration(name)
    assert cfg == json.loads(json.dumps(cfg))
    backbone = (cfg["model"]["backbone_conf"]["img_backbone_conf"] if name == "bevheight"
                else cfg["model"]["img_backbone"])
    assert backbone["depth"] == 50
    assert cfg["model"].get("pretrained") is None
    assert backbone.get("pretrained") is None
    assert cfg["profile"]["runtime_qualified"] is False
    assert cfg["profile"]["history_labels"] is False
    assert len(cfg["class_names"]) == 10
    assert not cfg["cbgs"] and not cfg["ema"]
    backbone["depth"] = 999
    fresh = configuration(name)["model"]
    assert (fresh["backbone_conf"]["img_backbone_conf"] if name == "bevheight"
            else fresh["img_backbone"])["depth"] == 50


@pytest.mark.parametrize("name", [name for name in PROFILES if not name.startswith("bevheight")])
def test_native_builder_receives_attribute_config(monkeypatch, tmp_path, name):
    from tasks.detection_3d.common import upstream_runtime

    def attributes(value):
        if isinstance(value, dict):
            return types.SimpleNamespace(**{k: attributes(v) for k, v in value.items()})
        if isinstance(value, list):
            return [attributes(v) for v in value]
        return value

    detector = torch.nn.Module()
    detector.img_backbone = torch.nn.Linear(1, 1)
    detector.init_weights = lambda: None

    def build_model(config):
        assert config.type == configuration(name)["model"]["type"]
        assert config.img_backbone.depth == 50
        return detector

    monkeypatch.setattr(upstream_runtime, "register", lambda selected: None)
    modules = {
        "mmcv": dict(Config=attributes),
        "mmcv.runner": dict(build_optimizer=lambda model, cfg: cfg),
        "mmdet3d": dict(__version__="1.0.0rc4" if name == "bevdet4d" else "1.0.0rc6"),
        "mmdet3d.models": dict(build_model=build_model),
    }
    for module_name, values in modules.items():
        module = types.ModuleType(module_name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, module_name, module)
    weights = tmp_path / "backbone.pth"
    torch.save(dict(weight=torch.ones(1, 1), bias=torch.zeros(1)), weights)
    model, optimizer = upstream_runtime.build(name, weights, torch.device("cpu"))
    assert isinstance(model, NativeDetector)
    assert torch.equal(model.detector.img_backbone.weight, torch.ones(1, 1))
    assert optimizer["type"] == "AdamW"


@pytest.mark.parametrize("name", ["bevheight", "bevheight_plus"])
def test_height_builder_is_model_local(monkeypatch, name):
    from tasks.detection_3d.common import upstream_runtime

    runtime = importlib.import_module(f"tasks.detection_3d.{name}.runtime")
    received = []
    monkeypatch.setattr(runtime, "build", lambda *a, **kw: received.append((a, kw)) or ("model", "optimizer"))
    assert upstream_runtime.build(name, "weights", "cpu") == ("model", "optimizer")
    assert received[0][0][:2] == ("weights", "cpu")


def test_native_recipe_specifics():
    assert configuration("polarformer")["model"]["img_neck"]["calibrated_visibility"]
    sparse = configuration("sparsebev")["model"]
    assert sparse["num_cams"] == 4 and sparse["pts_bbox_head"]["transformer"]["num_frames"] == 8
    assert sparse["img_backbone"]["with_cp"] is False
    stream = configuration("streampetr")["model"]
    assert stream["img_backbone"]["with_cp"] is False
    assert stream["num_frame_losses"] == stream["num_frame_head_grads"] == 1
    assert all(a["type"] == "PETRMultiheadAttention" for a in
               stream["pts_bbox_head"]["transformer"]["decoder"]["transformerlayers"]["attn_cfgs"])
    bevdet = configuration("bevdet4d")["model"]
    assert bevdet["img_backbone"]["with_cp"] is False
    assert bevdet["num_adj"] == 1 and bevdet["with_prev"]
    assert bevdet["img_view_transformer"]["input_size"] == [448, 800]
    v2 = configuration("bevformer_v2")["model"]
    assert v2["pts_bbox_head"]["transformer"]["num_cams"] == 4
    assert v2["fcos3d_bbox_head"]["type"] == "NuscenesDD3D"
    # Car priors must not accidentally receive the original barrier dimensions.
    assert v2["fcos3d_bbox_head"]["fcos3d_loss_cfg"]["canon_box_sizes"][0][1] > 4
    assert v2["fcos3d_bbox_head"]["nusc_loss_weight"]["attr_loss_weight"] == 0


def test_polar_registration_includes_native_sampler(monkeypatch):
    from tasks.detection_3d.common import upstream_runtime

    imported = []
    monkeypatch.setattr(upstream_runtime, "_REGISTERED", None)
    monkeypatch.setattr(upstream_runtime, "namespace", lambda name, directory: None)
    monkeypatch.setattr(upstream_runtime, "importlib", types.SimpleNamespace(import_module=imported.append))
    upstream_runtime.register("polarformer")
    sampler = "projects.mmdet3d_plugin.core.bbox.samplers.pseudo_sampler"
    head = "projects.mmdet3d_plugin.models.dense_heads.polarformer_head"
    assert imported.index(sampler) < imported.index(head)


def test_polar_training_is_headless_and_noninteractive():
    base = profile("polarformer").root() / "projects/mmdet3d_plugin/models"
    position = ast.parse((base / "utils/positional_encoding.py").read_text())
    assert not any(isinstance(node, ast.ImportFrom) and node.module in ("turtle", "tkinter")
                   for node in position.body)
    detector = ast.parse((base / "detectors/polarformer.py").read_text())
    train = next(node for node in ast.walk(detector) if isinstance(node, ast.FunctionDef)
                 and node.name == "forward_train")
    assert not any(isinstance(node, ast.Call) and
                   (getattr(node.func, "attr", None) == "set_trace" or getattr(node.func, "id", None) == "breakpoint")
                   for node in ast.walk(train))


def test_polar_empty_encoder_preserves_normalization_and_state():
    path = profile("polarformer").root() / "projects/mmdet3d_plugin/models/utils/empty_encoder.py"
    spec = importlib.util.spec_from_file_location("polar_empty_encoder_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    encoder = module.EmptyTransformerEncoder(8)
    reference = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(8, 2), 0,
                                             norm=torch.nn.LayerNorm(8), enable_nested_tensor=False)
    encoder.load_state_dict(reference.state_dict(), strict=True)
    src = torch.randn(5, 2, 8, requires_grad=True)
    assert torch.equal(encoder(src), reference.norm(src))
    transformer = torch.nn.Transformer(8, 2, num_encoder_layers=0, num_decoder_layers=1,
                                       custom_encoder=encoder, dropout=0)
    result = transformer(src, torch.randn(3, 2, 8))
    result.square().mean().backward()
    assert src.grad is not None and torch.isfinite(src.grad).all()


@pytest.mark.parametrize("different_resolution", [False, True])
def test_polar_grid_uses_feature_device_and_preserves_projection(monkeypatch, different_resolution):
    path = profile("polarformer").root() / "projects/mmdet3d_plugin/models/necks/fpn_trans.py"
    tree = ast.parse(path.read_text())
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                 and node.name in ("perspective", "_interpolate_by_image_column")]
    scope = {"torch": torch, "math": math, "F": torch.nn.functional}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    ray = torch.randn(1, 2, 2, 8, requires_grad=True)
    arange, devices, corners_seen = torch.arange, [], []

    def device_arange(*args, **kwargs):
        devices.append(kwargs.get("device"))
        return arange(*args, **kwargs)

    perspective = scope["perspective"]

    def capture(matrix, corners):
        corners_seen.append(corners)
        return perspective(matrix, corners)

    monkeypatch.setattr(torch, "arange", device_arange)
    scope["perspective"] = capture
    neck = types.SimpleNamespace(output_multi_scale=True, use_different_res=different_resolution,
                                 output_size=[8, 2, 2], radius_range=[1., 3., 1.],
                                 pc_range=[-4., -4., 0., 4., 4., 2.], grid_res=1., radius=2,
                                 calibrated_visibility=True)
    calib = torch.tensor([[[3., 0., 0., 4.], [0., 0., 3., 4.], [0., 1., 0., 5.]]])
    result, mask = scope["_interpolate_by_image_column"](
        neck, (8, 8), 1., "FRONT", ray, calib, torch.eye(4)[None], 0)
    assert devices == [ray.device] * 3 and torch.isfinite(result).all()
    theta, radius, z = np.meshgrid(np.arange(8) / 8 * 2 * math.pi + 1 / 16,
                                 np.array([1.5, 2.5]), np.array([.5, 1.5]), indexing="ij")
    expected = np.stack([np.sin(theta) * radius, np.cos(theta) * radius, z], axis=-1)
    np.testing.assert_allclose(corners_seen[0][0], expected, atol=2e-6)
    assert mask.any()
    result.square().sum().backward()
    assert ray.grad is not None and torch.isfinite(ray.grad).all() and ray.grad.abs().sum() > 0


@pytest.mark.parametrize("name", PROFILES)
def test_real_image_adapter_current_targets_and_causal_geometry(tmp_path, name):
    sample, targets = sample_for(tmp_path, name)
    adapter = MultiViewAdapter(name, sample.policy, training=True)
    batch = adapter.encode(sample, targets)
    assert batch["images"].shape == (1, len(sample.frames), 4, 3, 448, 800)
    assert batch["images"].dtype == torch.float32
    assert not torch.count_nonzero(batch["images"][..., 440:, :])
    np.testing.assert_allclose(batch["images"][0, -1, 0, :, 0, 0],
                               (np.array([90, 40, 10]) - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375], atol=1e-6)
    assert batch["boxes"].shape == (1, 9) and batch["labels"].tolist() == [0]
    assert batch["times"].tolist() == [n / 1e6 for n in profile(name).offsets_us]
    assert batch["metas"][-1]["img_shape"] == [(448, 800, 3)] * 4
    assert batch["metas"][-1]["valid_shape"] == [(440, 800, 3)] * 4
    # Project a world point via either the direct camera or the model reference.
    p = np.array([1, 0, 3, 1.])
    for frame, meta in zip(sample.frames, batch["metas"]):
        reference = frame if name == "streampetr" else sample.current
        camera = frame.cameras[CAMERAS[0]]
        expected = IMAGE_AFFINE @ np.asarray(camera["intrinsic"]) @ (
            np.linalg.solve(np.asarray(camera["camera_to_global"]), np.asarray(reference.model_to_global)) @ p)[:3]
        np.testing.assert_allclose((meta["lidar2img"][0] @ p)[:3], expected, atol=1e-5)
    sensor = MultiViewAdapter(name, sample.policy, training=False).encode(sample)
    assert not {"boxes", "labels", "perspective"}.intersection(sensor)
    with pytest.raises(ValueError):
        adapter.encode(sample)
    with pytest.raises(ValueError):
        MultiViewAdapter(name, sample.policy, training=False).encode(sample, targets)
    with pytest.raises(ValueError, match="current-anchor"):
        adapter.encode(sample, replace(targets, frame_id="different"))


def test_projection_sizes_near_plane_and_empty_targets():
    k = np.array([[100, 0, 400], [0, 100, 220], [0, 0, 1.]])
    boxes = np.array([[0, 0, 10, 4, 2, 2, 0], [0, 0, .5, 2, 2, 2, 0], [0, 0, -10, 2, 2, 2, 0.]])
    result = project_targets(boxes, np.array([0, 1, 2]), k, np.eye(4))
    assert result["indices"].tolist() == [0, 1]
    np.testing.assert_allclose(result["boxes2d"][0], [400 - 200 / 9, 220 - 100 / 9, 400 + 200 / 9, 220 + 100 / 9])
    np.testing.assert_allclose(result["sizes"][0], [2, 4, 2])
    np.testing.assert_allclose(result["rotations"][0], np.eye(3))
    assert np.isfinite(result["boxes2d"]).all()
    assert project_targets(boxes[:0], np.array([], dtype=int), k, np.eye(4))["boxes2d"].shape == (0, 4)


def test_bevdet_native_image_vs_calibration_order(tmp_path):
    sample, _ = sample_for(tmp_path, "bevdet4d")
    batch = MultiViewAdapter("bevdet4d", sample.policy, training=False).encode(sample)
    for t in range(2):
        for c in range(4):
            batch["images"][0, t, c].fill_(t * 10 + c)
            batch["camera_to_model"][t, c, 0, 3] = t * 10 + c
    images, cameras, poses, intrinsic, post_r, post_t, bda = bevdet_inputs(batch)
    assert images[0, :, 0, 0, 0].tolist() == [10, 0, 11, 1, 12, 2, 13, 3]
    assert cameras[0, :, 0, 3].tolist() == [10, 11, 12, 13, 0, 1, 2, 3]
    assert poses.shape == (1, 8, 4, 4) and intrinsic.shape == (1, 8, 3, 3)
    assert post_r[0, 0, 0, 0] == .625 and post_t.count_nonzero() == 0
    torch.testing.assert_close(bda[0], torch.eye(4))
    assert bda[:, :3, 3].count_nonzero() == 0


@pytest.mark.parametrize("name", ["bevdet4d", "bevformer_v2"])
def test_original_resolution_has_identity_geometry(tmp_path, name):
    from tasks.detection_3d.common.image_geometry import ImageGeometry

    sample, targets = sample_for(tmp_path, name)
    batch = MultiViewAdapter(name, sample.policy, training=True, geometry=ImageGeometry("original")).encode(sample, targets)
    assert batch["images"].shape == (1, len(sample.frames), 4, 3, 704, 1280)
    meta = batch["metas"][-1]
    np.testing.assert_array_equal(meta["scale_factor"], np.ones(4))
    np.testing.assert_allclose(meta["cam_intrinsic"][0], sample.current.cameras[CAMERAS[0]]["intrinsic"])
    np.testing.assert_allclose(batch["images"][0, -1, 0, :, -1, -1],
                               (np.array([90, 40, 10]) - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375], atol=1e-6)
    if name == "bevdet4d":
        images, _, _, _, post_r, post_t, _ = bevdet_inputs(batch)
        assert images.shape[-2:] == (704, 1280)
        torch.testing.assert_close(post_r[0, 0], torch.eye(3))
        assert post_t.count_nonzero() == 0
        assert configuration(name, ImageGeometry("original"))["model"]["img_view_transformer"]["input_size"] == [704, 1280]


def test_bevdet_native_build_keeps_generated_sources_outside_manifest(tmp_path, monkeypatch):
    from torch.utils import cpp_extension

    from tasks.detection_3d.bevdet4d import build_ops

    package = tmp_path / "upstream/mmdet3d/ops/bev_pool_v2"
    (package / "src").mkdir(parents=True)
    for name in ("bev_pool.cpp", "bev_pool_cuda.cu"):
        (package / "src" / name).write_text("// native input\n")
    build_dir = tmp_path / "build"

    def fake_load(name, sources, build_directory, verbose):
        assert all(str(build_dir / "sources") in source for source in sources)
        assert all(Path(source).read_text() == "// native input\n" for source in sources)
        binary = build_dir / (name + ".so")
        binary.write_bytes(b"test-extension")
        return types.SimpleNamespace(__file__=str(binary))

    monkeypatch.setattr(build_ops, "__file__", str(tmp_path / "build_ops.py"))
    monkeypatch.setattr(cpp_extension, "load", fake_load)
    monkeypatch.setattr(sys, "argv", ["build_ops", "--build-dir", str(build_dir)])
    build_ops.main()
    assert (package / "bev_pool_v2_ext.so").read_bytes() == b"test-extension"
    assert sorted(p.name for p in (package / "src").iterdir()) == ["bev_pool.cpp", "bev_pool_cuda.cu"]
    assert set(json.loads((build_dir / "build_receipt.json").read_text())["sources"]) == {
        "bev_pool.cpp", "bev_pool_cuda.cu"}


def test_sparse_and_v2_history_order_without_model_dependencies(tmp_path, monkeypatch):
    for name in ("sparsebev", "bevformer_v2"):
        sample, _ = sample_for(tmp_path, name)
        batch = MultiViewAdapter(name, sample.policy, training=False).encode(sample)
        wrapper = NativeDetector(name, torch.nn.Identity())
        monkeypatch.setattr(wrapper, "metas", lambda b: copy.deepcopy(b["metas"]))
        if name == "sparsebev":
            images, metas = wrapper.sparse_input(batch)
            assert images.shape[:2] == (1, 32)
            assert metas[0]["img_timestamp"] == [o / 1e6 for o in reversed(profile(name).offsets_us) for _ in range(4)]
        else:
            metas = wrapper.v2_metas(batch)
            assert list(metas[0]) == [-1, 0]
            np.testing.assert_allclose(metas[0][-1]["lidaradj2lidarcurr"],
                                      np.linalg.solve(sample.current.model_to_global, sample.frames[0].model_to_global))
        assert "lidaradj2lidarcurr" not in batch["metas"][0]


@pytest.mark.parametrize("cameras", [4, 6])
def test_real_sparse_sampling_cpu_backward(cameras):
    root = profile("sparsebev").root() / "models"
    prefix = "geniedrive_sparse_cpu_test"
    namespace(prefix, root)
    namespace(prefix + ".bbox", root / "bbox")
    module = importlib.import_module(prefix + ".sparsebev_sampling")
    points = torch.tensor([1., 1., 2.]).reshape(1, 1, 1, 1, 1, 3).repeat(1, 2, 2, 1, 2, 1).requires_grad_()
    features = torch.randn(2, 3, cameras, 4, 4, requires_grad=True)
    projections = torch.eye(4).repeat(1, 2 * cameras, 1, 1)
    weights = torch.ones(1, 2, 1, 2, 2, 1, requires_grad=True)
    result = module.sampling_4d(points, [features], weights, projections, 2, 2)
    assert result.shape == (1, 2, 1, 4, 3)
    result.square().mean().backward()
    for tensor in (points, features, weights):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
    with pytest.raises(ValueError, match="Projection count"):
        module.sampling_4d(points, [features], weights, projections[:, :-1], 2, 2)


def test_wrong_policy_and_namespace_collision_rejected(tmp_path):
    with pytest.raises(ValueError, match="History policy"):
        MultiViewAdapter("sparsebev", profile("bevdet4d").policy(), training=True)
    namespace("geniedrive_namespace_test", tmp_path / "one")
    with pytest.raises(RuntimeError, match="fresh process"):
        namespace("geniedrive_namespace_test", tmp_path / "two")


@pytest.mark.parametrize("name", PROFILES)
def test_source_provenance_and_public_module(name):
    from tasks.detection_3d.common.models import verify_source

    record = verify_source(name)
    assert record["status"] == "source_verified" and not record["runtime_qualified"]
    module = importlib.import_module("tasks.detection_3d." + name)
    assert module.model_config() == configuration(name)
    assert module.adapter().policy == profile(name).policy()


def test_stream_memory_isolation_current_only_loss_and_exception_cleanup(tmp_path, monkeypatch):
    # Test the actual window driver with a small native-interface double, not a detector accuracy claim.
    container = types.SimpleNamespace(DataContainer=lambda value: types.SimpleNamespace(_data=value))
    monkeypatch.setitem(sys.modules, "mmcv", types.ModuleType("mmcv"))
    monkeypatch.setitem(sys.modules, "mmcv.parallel", container)
    sample, targets = sample_for(tmp_path, "streampetr")
    batch = MultiViewAdapter("streampetr", sample.policy, training=True).encode(sample, targets)

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))
            self.resets, self.calls = 0, []

        def reset_memory(self):
            self.resets += 1

        def forward(self, location, metas, topk, **data):
            self.calls.append((self.training, torch.is_grad_enabled(), "gt_bboxes_3d" in metas[0],
                               float(data["timestamp"][0]), float(data["prev_exists"][0])))
            return {"all_bbox_preds": data["img_feats"].mean() * self.weight}

        def loss(self, boxes, labels, output):
            assert len(boxes) == len(labels) == 1
            return {"loss_3d": output["all_bbox_preds"].square()}

    class Roi(torch.nn.Module):
        def loss(self, boxes, labels, centers, depths, roi, metas):
            assert all(len(value) == 1 and len(value[0]) == 4 for value in (boxes, labels, centers, depths))
            return {"loss_aux": roi["loss"]}

    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pts_bbox_head, self.img_roi_head = Head(), Roi()
            self.prev_scene_token = "stale-other-domain"

        def extract_img_feat(self, image, queue):
            feature = image.mean((-1, -2), keepdim=True)
            return feature[:, None] if self.training else feature

        def prepare_location(self, metas, **data):
            return data["img_feats"].new_zeros(1)

        def forward_roi_head(self, location, **data):
            return {"topk_indexes": None, "loss": self.pts_bbox_head.weight.square()}

    detector = Detector()
    model = NativeDetector("streampetr", detector)
    monkeypatch.setattr(model, "metas", lambda b: copy.deepcopy(b["metas"]))
    monkeypatch.setattr(model, "native_boxes", lambda b: b["boxes"])
    losses = model(return_loss=True, **batch)
    sum(losses.values()).backward()
    assert detector.pts_bbox_head.weight.grad is not None
    assert detector.pts_bbox_head.calls == [(False, False, False, -.5, 0.),
                                          (False, False, False, -.1, 1.), (True, True, True, 0., 1.)]
    assert detector.pts_bbox_head.resets == 2 and detector.prev_scene_token is None
    assert detector.training
    assert all("gt_bboxes_3d" not in m for m in batch["metas"])
    model(return_loss=True, **batch)
    assert detector.pts_bbox_head.resets == 4  # No cross-anchor memory persistence.

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic native failure")

    monkeypatch.setattr(detector, "prepare_location", fail)
    with pytest.raises(RuntimeError, match="synthetic native failure"):
        model(return_loss=True, **batch)
    assert detector.pts_bbox_head.resets == 6 and detector.training
