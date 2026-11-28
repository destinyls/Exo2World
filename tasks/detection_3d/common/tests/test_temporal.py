import copy
import json
import subprocess
import sys
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from tasks.detection_3d.common import HistoryPolicy, TemporalIndex
from tasks.detection_3d.common.geometry import MODEL_FROM_NATIVE, camera_in_reference, rotation
from tasks.detection_3d.common.prepare import digest, prepare
from tasks.detection_3d.common.schema import CAMERAS, DetectionTargets, check_sample
from tasks.detection_3d.common.targets import target_arrays


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def source(root, splits):
    # Shared physical tokens across domains are deliberate: domain identity must isolate them.
    tables = {key: [] for key in ("scene", "sample", "sample_data", "calibrated_sensor", "ego_pose",
                                  "sample_annotation", "instance", "category")}
    tables["category"] = [dict(token="cat", name="vehicle.car")]
    tables["instance"] = [dict(token="object", category_token="cat")]
    tables["calibrated_sensor"] = [dict(token="calib", rotation=[1, 0, 0, 0], translation=[0, 0, 0],
                                         camera_intrinsic=[[800, 0, 640], [0, 800, 352], [0, 0, 1]])]
    root.mkdir(parents=True)
    (root / "image.jpg").write_bytes(b"source-image-placeholder")
    np.array([[1, 1, 10, 1, 0]], dtype=np.float32).tofile(root / "lidar.bin")
    for split in splits:
        scene = f"scene-{split}"
        tables["scene"].append(dict(token=scene, name=scene, split_name=split))
        for i in range(81):
            token = f"{scene}-{i}"
            timestamp = 1_000_000 + i * 100_000
            tables["ego_pose"].append(dict(token=token, rotation=[1, 0, 0, 0], translation=[i * .1, 0, 0]))
            data = {}
            for channel in (*CAMERAS, "LIDAR_TOP"):
                sd_token = f"{token}-{channel}"
                data[channel] = sd_token
                tables["sample_data"].append(dict(token=sd_token, sample_token=token, ego_pose_token=token,
                                                  calibrated_sensor_token="calib", timestamp=timestamp,
                                                  filename="lidar.bin" if channel == "LIDAR_TOP" else "image.jpg",
                                                  width=1280, height=704, is_key_frame=True))
            ann = dict(token=token, sample_token=token, instance_token="object", rotation=[1, 0, 0, 0],
                       size=[2, 4, 1.5], translation=[2 + i * .2, 0, 10])
            tables["sample_annotation"].append(ann)
            tables["sample"].append(dict(token=token, scene_token=scene, timestamp=timestamp, data=data, anns=[token]))
    for name, rows in tables.items():
        write_json(root / "v1.0-trainval" / f"{name}.json", rows)
    return tables


@pytest.fixture
def inputs(tmp_path):
    gt, virtual, frozen = (tmp_path / name for name in ("gt", "virtual", "frozen"))
    source(gt, ("train", "val", "test"))
    source(virtual, ("train",))
    contract = dict(gt_train_scene_tokens=["scene-train"], virtual_train_scene_tokens=["scene-train"],
                    source_scene_table_sha256={d: digest(r / "v1.0-trainval/scene.json")
                                               for d, r in (("gt", gt), ("virtual", virtual))})
    write_json(frozen / "split_contract.json", contract)
    write_json(frozen / "preparation_receipt.json", dict(counts=dict(gt_train=81, gt_val=17, gt_test=17, virtual_train=81)))
    for domain, root in (("gt", gt), ("virtual", virtual)):
        write_json(frozen / f"{domain}_native/conversion_receipt.json",
                   dict(source=str(root), source_json_sha256={p.stem: digest(p) for p in (root / "v1.0-trainval").glob("*.json")}))
    return gt, virtual, frozen, tmp_path / "infos"


@pytest.fixture
def built(inputs):
    before = {str(p): digest(p) for root in inputs[:3] for p in root.rglob("*") if p.is_file()}
    prepare(*inputs)
    assert before == {str(p): digest(p) for root in inputs[:3] for p in root.rglob("*") if p.is_file()}
    return inputs


def test_phase_coverage_and_domain_isolation(built):
    root = built[-1]
    for domain, split in (("gt", "train"), ("gt", "val"), ("gt", "test"), ("virtual", "train")):
        index = TemporalIndex(root, domain, split)
        assert len(index) == 81
        assert Counter(a.phase for a in index.anchors) == {0: 17, 1: 16, 2: 16, 3: 16, 4: 16}
        assert len({a.frame_id for a in index.anchors}) == 81
        assert len(TemporalIndex(root, domain, split, phases=(0,))) == 17
    assert TemporalIndex(root, "gt", "train")[0].current.frame_id != TemporalIndex(root, "virtual", "train")[0].current.frame_id


def test_causal_offsets_padding_and_label_isolation(built):
    index = TemporalIndex(built[-1], "gt", "train", allow_targets=True)
    first, fifth = index[0], index[5]
    assert first.valid_history == (False, False, True)
    assert [f.frame_index for f in first.frames] == [0, 0, 0]
    assert [f.frame_index for f in fifth.frames] == [0, 4, 5]
    assert fifth.valid_history == (True, True, True)
    assert all(not hasattr(f, "boxes") for f in fifth.frames)
    target = index.targets(fifth)
    assert target.frame_id == fifth.current.frame_id
    np.testing.assert_allclose(target.velocities, [[0, 2]], atol=1e-6)
    np.testing.assert_allclose(target.boxes[0][:3], [0, 2.5, 10])
    with pytest.raises(ValueError, match="current-anchor"):
        check_sample(fifth, index.targets(first))
    with pytest.raises(ValueError, match="Missing history"):
        TemporalIndex(built[-1], "gt", "train", policy=HistoryPolicy(missing="error"))[0]
    del index.scenes["scene-train"][1_400_000]
    with pytest.raises(ValueError, match="Missing history"):
        index[5]  # An interior gap must not silently pad or use a future frame.


def test_eval_never_opens_targets(built):
    root = built[-1]
    (root / "gt_val.targets.jsonl").unlink()
    (root / "gt_val.target_offsets.json").unlink()
    index = TemporalIndex(root, "gt", "val")
    assert index[10].current.frame_index == 10
    with pytest.raises(PermissionError):
        index.targets(index[10])


def test_only_requested_annotation_is_decoded(built):
    root = built[-1]
    path = root / "gt_train.targets.jsonl"
    data = path.read_bytes()
    first_end = data.index(b"\n")
    path.write_bytes(b"!" * first_end + data[first_end:])
    index = TemporalIndex(root, "gt", "train", allow_targets=True)
    assert index.targets(index[5]).frame_id == index[5].current.frame_id


@pytest.mark.parametrize("offsets", [(0, -100000), (-100000, -100000, 0), (-100000,), (100000, 0), (-.1, 0)])
def test_invalid_policy(offsets):
    with pytest.raises(ValueError):
        HistoryPolicy(offsets_us=offsets)


def test_geometry_matches_world_coordinates(built):
    index = TemporalIndex(built[-1], "gt", "train")
    sample = index[5]
    current = sample.current
    camera = sample.frames[0].cameras[CAMERAS[0]]
    relative = camera_in_reference(camera, current)
    points = np.array([[1, 2, 10], [4, -3, 8.]])
    model_points = points @ relative["sensor2lidar_rotation"].T + relative["sensor2lidar_translation"]
    world = np.asarray(current.model_to_global)
    original = np.asarray(camera["camera_to_global"])
    np.testing.assert_allclose(model_points @ world[:3, :3].T + world[:3, 3],
                               points @ original[:3, :3].T + original[:3, 3])
    rotated = world.copy()
    rotated[:3, :3] = rotation([2**-.5, 0, 0, 2**-.5]) @ world[:3, :3]
    other = replace(current, model_to_global=rotated.tolist())
    new = camera_in_reference(camera, other)
    converted = points @ new["sensor2lidar_rotation"].T + new["sensor2lidar_translation"]
    np.testing.assert_allclose(converted @ rotated[:3, :3].T + rotated[:3, 3], points, atol=1e-12)


def test_cross_scene_or_domain_rejected(built):
    sample = TemporalIndex(built[-1], "gt", "train")[5]
    for update in (dict(domain="virtual"), dict(split="test"), dict(source_scene="other"),
                   dict(timestamp_us=sample.current.timestamp_us + 1)):
        with pytest.raises(ValueError, match="boundary"):
            check_sample(replace(sample, frames=(replace(sample.frames[0], **update), *sample.frames[1:])))


def test_builder_refuses_overwrite_and_input_mutation(built):
    with pytest.raises(FileExistsError):
        prepare(*built)
    with pytest.raises(ValueError, match="outside"):
        prepare(*built[:3], built[0] / "infos")
    path = built[0] / "v1.0-trainval/ego_pose.json"
    path.write_text(path.read_text() + "\n")
    output = built[-1].with_name("new-infos")
    with pytest.raises(ValueError, match="differ"):
        prepare(*built[:3], output)
    assert not (output / "manifest.json").exists()


def test_missing_velocity_is_explicit():
    target = DetectionTargets("gt:a", [[0, 0, 0, 4, 2, 1, 0]], ["car"], [[0, 0]], [False])
    with pytest.raises(ValueError, match="velocity"):
        target_arrays(target)
    boxes, labels = target_arrays(target, "zero")
    assert boxes.shape == (1, 9) and labels.tolist() == [0]
    empty = DetectionTargets("gt:b", [], [], [], [])
    assert target_arrays(empty)[0].shape == (0, 9)


def test_common_import_does_not_load_model_frameworks():
    subprocess.run([sys.executable, "-c", "import sys; import tasks.detection_3d.common; "
                    "assert not {'torch', 'mmcv', 'mmdet3d'} & sys.modules.keys()"], check=True)


@pytest.mark.parametrize("image_input,hw", [("scaled", (448, 800)), ("original", (704, 1280))])
def test_bevdepth_temporal_tensor_and_current_depth(built, image_input, hw):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from tasks.detection_3d.bevdepth.geometry import project_depth
    from tasks.detection_3d.bevdepth.temporal_adapter import BEVDepthAdapter
    from tasks.detection_3d.common.image_geometry import ImageGeometry

    cv2.imwrite(str(built[0] / "image.jpg"), np.zeros((704, 1280, 3), dtype=np.uint8))
    index = TemporalIndex(built[-1], "gt", "train", allow_targets=True)
    sample = index[5]
    geometry = ImageGeometry(image_input)
    adapter = BEVDepthAdapter(num_frames=3, geometry=geometry)
    result = adapter.encode(sample, index.targets(sample))
    assert result["images"].shape == (1, 3, 4, 3, *hw)
    assert result["images"].dtype.is_floating_point
    assert result["mats"]["sensor2ego_mats"].shape == (1, 3, 4, 4, 4)
    assert result["depth"].shape == (1, 4, *hw)
    assert result["timestamps_us"] == (1_500_000, 1_000_000, 1_400_000)
    expected = project_depth(np.array([[1, 1, 10.]]), camera_in_reference(sample.current.cameras[CAMERAS[0]], sample.current), MODEL_FROM_NATIVE, geometry=geometry)
    np.testing.assert_array_equal(result["depth"][0, 0], expected)
    assert "boxes" not in adapter.encode(sample)
    assert "depth" not in adapter.encode(sample)
    with pytest.raises(ValueError, match="channel"):
        BEVDepthAdapter(1).encode(sample)


def test_bevformer_label_free_history_pipeline():
    from tasks.detection_3d.bevformer.temporal_adapter import history_pipeline_config

    pipeline = [dict(type="LoadMultiViewImageFromFiles"), dict(type="LoadAnnotations3D"),
                dict(type="ObjectRangeFilter"), dict(type="ObjectNameFilter"),
                dict(type="RandomScaleImageMultiViewImage", scales=[.625]),
                dict(type="DefaultFormatBundle3D", class_names=["car"]),
                dict(type="CustomCollect3D", keys=["img", "gt_labels_3d", "gt_bboxes_3d"])]
    before = copy.deepcopy(pipeline)
    history = history_pipeline_config(pipeline)
    assert pipeline == before
    assert all("Annotations" not in x["type"] for x in history)
    assert history[-1]["keys"] == ["img"]
    assert history[-2]["with_label"] is False
    with pytest.raises(ValueError, match="Unqualified"):
        history_pipeline_config([dict(type="LoadHistoryLabels")])


def test_bevformer_fixed_windows_have_no_state_leak():
    torch = pytest.importorskip("torch")
    from tasks.detection_3d.bevformer.temporal_adapter import predict_fixed_window

    class Detector:
        training = False
        prev_frame_info = {"sentinel": 123}

        def extract_feat(self, img, img_metas):
            assert not torch.is_grad_enabled()
            return img

        def pts_bbox_head(self, features, info, previous, only_bev):
            assert only_bev
            return features.sum() + (previous if previous is not None else 0)

        def simple_test(self, info, image, prev_bev):
            return None, image.sum() + prev_bev

    model = Detector()
    batch = dict(img=torch.ones(1, 3, 4, 3, 2, 2),
                 img_metas=[{i: {"prev_bev_exists": i > 0} for i in range(3)}])
    assert predict_fixed_window(model, batch) == predict_fixed_window(model, batch)
    assert model.prev_frame_info == {"sentinel": 123} and not model.training
    model.training = True
    with pytest.raises(ValueError, match="eval"):
        predict_fixed_window(model, batch)


def test_bevformer_padding_resets_history(built):
    from tasks.detection_3d.bevformer.temporal_adapter import frame_metadata, window_metas

    index = TemporalIndex(built[-1], "gt", "train")
    for number, expected in ((0, [False, False, False]), (1, [False, False, True]), (5, [False, True, True])):
        sample = index[number]
        metas = window_metas([frame_metadata(f, sample.anchor.sequence_id) for f in sample.frames], sample.valid_history)
        assert [m["prev_bev_exists"] for m in metas] == expected


def test_bevdepth_head_channels_and_legacy_default(monkeypatch):
    pytest.importorskip("torch")
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    def constructor(backbone, head, is_train_depth):
        return SimpleNamespace(config=head, head=SimpleNamespace(task_heads=[]))

    monkeypatch.setitem(sys.modules, "bevdepth.models.base_bev_depth", SimpleNamespace(BaseBEVDepth=constructor))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    path = Path(__file__).resolve().parents[2] / "bevdepth/model.py"
    spec = importlib.util.spec_from_file_location("temporal_depth_model_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for frames in (1, 3):
        model = module.build_model(num_frames=frames)
        assert model.config["bev_backbone_conf"]["in_channels"] == frames * 80
        assert model.config["bev_neck_conf"]["in_channels"][0] == frames * 80
    assert module.build_model().config["bev_backbone_conf"]["in_channels"] == 80


def test_velocity_excludes_dense_intermediate_annotations(inputs):
    path = inputs[0] / "v1.0-trainval/sample_annotation.json"
    annotations = json.loads(path.read_text())
    for ann in annotations:
        if ann["sample_token"] in ("scene-train-4", "scene-train-6"):
            ann["translation"] = [999, 999, 10]
    write_json(path, annotations)
    receipt_path = inputs[2] / "gt_native/conversion_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["source_json_sha256"]["sample_annotation"] = digest(path)
    write_json(receipt_path, receipt)
    prepare(*inputs)
    index = TemporalIndex(inputs[-1], "gt", "train", allow_targets=True)
    np.testing.assert_allclose(index.targets(index[5]).velocities, [[0, 2]], atol=1e-6)


def test_bevformer_encodes_only_current_labels(built, monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from tasks.detection_3d.bevformer.temporal_adapter import BEVFormerAdapter

    observed = []

    def compose(pipeline):
        def run(data):
            observed.append(data)
            result = dict(img=SimpleNamespace(data=torch.zeros(4, 3, 2, 2)), img_metas=SimpleNamespace(data=data))
            if "ann_info" in data:
                result.update({key: SimpleNamespace(data=value) for key, value in data["ann_info"].items()})
            return result
        return run

    class Boxes:
        def __init__(self, boxes, box_dim, origin):
            self.boxes = boxes
            assert box_dim == 9 and origin == (.5, .5, .5)

    monkeypatch.setitem(sys.modules, "mmdet3d.datasets.pipelines", SimpleNamespace(Compose=compose))
    monkeypatch.setitem(sys.modules, "mmdet3d.core.bbox", SimpleNamespace(
        Box3DMode=SimpleNamespace(LIDAR="lidar"), LiDARInstance3DBoxes=Boxes))
    cfg = SimpleNamespace(queue_length=3, train_pipeline=[dict(type="LoadMultiViewImageFromFiles"),
                                                        dict(type="LoadAnnotations3D")])
    index = TemporalIndex(built[-1], "gt", "train", allow_targets=True)
    sample = index[5]
    batch = BEVFormerAdapter(cfg, training=True).encode(sample, index.targets(sample))
    assert ["ann_info" in frame for frame in observed] == [False, False, True]
    assert [frame["timestamp"] for frame in observed] == [1., 1.4, 1.5]
    assert batch["img"].shape == (1, 3, 4, 3, 2, 2)
    assert len(batch["gt_bboxes_3d"]) == len(batch["gt_labels_3d"]) == 1
