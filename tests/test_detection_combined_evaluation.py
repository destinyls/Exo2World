import json

import pytest

from tasks.detection_3d.combined_evaluation import collect_parts, compare_prediction_sets


def write(path, data):
    path.write_text(json.dumps(data))


def parts_fixture(tmp_path):
    parts = {}
    for split in ("val", "test"):
        path = tmp_path / split
        path.mkdir()
        parts[split] = path
        ids = [f"{split}{i}" for i in range(8)]
        write(path / "identity.json", dict(split=split, infos_sha256="infos", limit=None,
              world_size=8, checkpoint_sha256="checkpoint", evaluation="fixed_window"))
        write(path / "detection_metrics.json", dict(status="complete", samples=8, mAP_10class=.1))
        write(path / "collection.json", dict(status="complete", world_size=8, missing=0, duplicates=0,
              frame_ids=ids, indices=list(range(8))))
        for rank in range(8):
            write(path / f"rank_{rank}.json", dict(status="complete", world_size=8, rank=rank,
                  indices=[rank], predictions={ids[rank]: dict(boxes=[], scores=[], labels=[])}))
    return parts


def test_combines_predictions_not_metric_averages(tmp_path):
    predictions, identities, counts = collect_parts(parts_fixture(tmp_path), "infos")
    assert len(predictions) == 16
    assert counts == dict(val=8, test=8)
    assert identities["val"]["checkpoint_sha256"] == "checkpoint"


@pytest.mark.parametrize("key,value", [("checkpoint_sha256", "different"), ("world_size", 1),
                                       ("infos_sha256", "other"), ("limit", 16)])
def test_rejects_different_evaluation_identity(tmp_path, key, value):
    parts = parts_fixture(tmp_path)
    file = parts["test"] / "identity.json"
    record = json.loads(file.read_text())
    record[key] = value
    write(file, record)
    with pytest.raises(ValueError):
        collect_parts(parts, "infos")


def test_rejects_missing_rank_predictions(tmp_path):
    parts = parts_fixture(tmp_path)
    file = parts["val"] / "rank_0.json"
    record = json.loads(file.read_text())
    record["predictions"] = {}
    write(file, record)
    with pytest.raises(ValueError):
        collect_parts(parts, "infos")


def test_rejects_overlapping_splits(tmp_path):
    parts = parts_fixture(tmp_path)
    for path in parts["test"].glob("*.json"):
        original = parts["val"] / path.name
        record = json.loads(original.read_text())
        if path.name == "identity.json":
            record["split"] = "test"
        write(path, record)
    with pytest.raises(ValueError, match="Overlapping"):
        collect_parts(parts, "infos")


def test_near_tied_scores_may_reorder_same_boxes():
    expected = {"frame": dict(boxes=[[1., 2., 3.], [4., 5., 6.]], scores=[.5, .5], labels=[0, 0])}
    actual = {"frame": dict(boxes=[[4., 5., 6.], [1., 2., 3.]], scores=[.5000001, .5], labels=[0, 0])}
    result = compare_prediction_sets(actual, expected)
    assert result["reordered_boxes"] == 2
    assert result["max_box_error"] == 0


@pytest.mark.parametrize("field,value", [("boxes", [[1., 2., 3.1]]), ("labels", [1]), ("scores", [.6])])
def test_reordered_comparison_does_not_hide_changed_predictions(field, value):
    expected = {"frame": dict(boxes=[[1., 2., 3.]], scores=[.5], labels=[0])}
    actual = {"frame": {**expected["frame"], field: value}}
    with pytest.raises(ValueError):
        compare_prediction_sets(actual, expected)
