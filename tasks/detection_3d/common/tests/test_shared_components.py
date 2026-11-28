"""Shared ownership, legacy imports and unchanged sampling/evaluation semantics."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tasks.detection_3d.common.evaluation import evaluate
from tasks.detection_3d.common.sampling import CycleSampler

ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("mixed,policy,expected", [
    (False, "balanced", "121c29ff0a5ddf3ef3e5c93408cc6a6bc20144d76540ae82dac1c4181ca40e1d"),
    (False, "dataset_proportional", "121c29ff0a5ddf3ef3e5c93408cc6a6bc20144d76540ae82dac1c4181ca40e1d"),
    (True, "balanced", "de3f72fc97ed0a879eef04334f8ccbffdb863f63c858aafcdeea6f6728ee2185"),
    (True, "dataset_proportional", "9fd67f7003bf2a1281feb008e918a0fd87ad3a5e50d066bcb989727688d5b0f7"),
])
def test_sampling_matches_pre_extraction_sequences(mixed, policy, expected):
    # Recorded before extraction, including several cycle boundaries in both domains.
    sizes = {"gt": 13, **({"virtual": 31} if mixed else {})}
    sampler = CycleSampler(sizes, 43, 8, 1, mixed, policy)
    sequence = [sampler.sample(step, rank) for step in range(40) for rank in range(8)]
    assert hashlib.sha256(json.dumps(sequence).encode()).hexdigest() == expected
    resumed = CycleSampler(sizes, 43, 8, 1, mixed, policy)
    assert sequence[23 * 8:] == [resumed.sample(step, rank) for step in range(23, 40) for rank in range(8)]


def test_legacy_package_paths_are_aliases_not_copies():
    from tasks.detection_3d.bevdepth import sampling as old_sampling
    from tasks.detection_3d.bevformer import evaluation as old_evaluation
    from tasks.detection_3d.common import evaluation, sampling

    assert old_sampling.CycleSampler is sampling.CycleSampler
    assert old_sampling.phase_indices is sampling.phase_indices
    assert old_evaluation.evaluate is evaluation.evaluate
    assert old_evaluation.global_box is evaluation.global_box


@pytest.mark.parametrize("directory,module,symbol", [
    ("bevdepth", "sampling", "CycleSampler"),
    ("bevformer", "evaluation", "evaluate"),
])
def test_legacy_standalone_imports_without_pythonpath(tmp_path, directory, module, symbol):
    script_dir = ROOT / "tasks/detection_3d" / directory
    subprocess.run([sys.executable, "-I", "-B", "-c",
                    f"import sys; sys.path.insert(0, {str(script_dir)!r}); "
                    f"from {module} import {symbol}; "
                    f"assert {symbol}.__module__ == 'tasks.detection_3d.common.{module}'"],
                   cwd=tmp_path, check=True, capture_output=True, text=True)


def test_shared_components_do_not_import_any_detector_or_native_framework():
    subprocess.run([sys.executable, "-I", "-B", "-c",
                    f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
                    "from tasks.detection_3d.common import sampling, evaluation; "
                    "assert not any(k.startswith('tasks.detection_3d.') "
                    "and not k.startswith('tasks.detection_3d.common') for k in sys.modules); "
                    "assert not {'torch', 'mmcv', 'mmdet3d', 'nuscenes'} & sys.modules.keys()"],
                   check=True, capture_output=True, text=True)


@pytest.fixture
def detection_case():
    def info(token, boxes, valid):
        return dict(token=token, lidar2ego_rotation=[1., 0., 0., 0.],
                    lidar2ego_translation=[1., 2., 0.], ego2global_rotation=[1., 0., 0., 0.],
                    ego2global_translation=[100., 200., 0.], gt_boxes=boxes,
                    gt_velocity=[[1., 0.] for _ in boxes], gt_names=["car"] * len(boxes), valid_flag=valid)

    infos = [info("frame0", [[5., 0., 0., 4., 2., 2., 0.],
                              [15., 0., 0., 4., 2., 2., 0.],
                              [60., 0., 0., 4., 2., 2., 0.]], [True, False, True]),
             info("frame1", [], [])]
    predictions = {"frame0": dict(boxes=[[5.75, 0., 0., 4., 2., 2., 0., 1., 0.],
                                        [60., 0., 0., 4., 2., 2., 0., 1., 0.]],
                                   scores=[.9, .5], labels=[0, 0]),
                   "frame1": dict(boxes=[], scores=[], labels=[])}
    return infos, predictions


def test_shared_metrics_keep_distance_matching_filters_and_missing_attributes(detection_case):
    infos, predictions = detection_case
    metrics = evaluate(infos, predictions)
    assert metrics["status"] == "complete" and metrics["samples"] == 2
    assert metrics["gt_boxes"] == 1
    assert metrics["per_class"]["car"]["ap_by_distance"] == pytest.approx({"0.5": 0., "1.0": 1., "2.0": 1., "4.0": 1.})
    assert metrics["mAP_10class"] == pytest.approx(.075)
    assert metrics["mAP_supported_classes"] == pytest.approx(.75)
    assert metrics["trans_err"] == pytest.approx(.75)
    assert metrics["scale_err"] == metrics["orient_err"] == metrics["vel_err"] == 0.
    assert metrics["attributes_available"] is False
    assert metrics["NDS"] is metrics["mAAE"] is None
    assert evaluate(infos, {}, oracle=True)["mAP_10class"] == pytest.approx(.1)


@pytest.mark.parametrize("change", ["missing", "duplicate", "zero_size", "nan", "count"])
def test_shared_metrics_still_reject_invalid_predictions(detection_case, change):
    infos, predictions = detection_case
    if change == "missing":
        del predictions["frame1"]
    elif change == "duplicate":
        infos.append(infos[0])
    elif change == "count":
        predictions["frame0"]["scores"].pop()
    else:
        predictions["frame0"]["boxes"][0][3] = 0. if change == "zero_size" else float("nan")
    with pytest.raises(ValueError):
        evaluate(infos, predictions)
