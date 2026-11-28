"""Default descriptive val+test reporting, independent of checkpoint selection."""

import argparse
import json
from pathlib import Path

from tasks.detection_3d.common.experiment import merge_predictions
from tasks.detection_3d.common.prepare import digest

DEFAULT_REPORT_SPLITS = ("val", "test")


def compare_prediction_sets(actual, expected):
    """Match boxes before comparison: near-tied scores can permute detections."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    if actual.keys() != expected.keys():
        raise ValueError("Prediction tokens differ")
    reordered, max_box_error, max_score_error = 0, 0.0, 0.0
    for token, prediction in actual.items():
        reference = expected[token]
        boxes, target = np.asarray(prediction["boxes"]), np.asarray(reference["boxes"])
        labels, target_labels = np.asarray(prediction["labels"]), np.asarray(reference["labels"])
        if boxes.shape != target.shape or labels.shape != target_labels.shape:
            raise ValueError(f"Prediction shapes differ: {token}")
        if not len(boxes):
            continue
        cost = np.max(np.abs(boxes[:, None] - target[None, :]), axis=2)
        cost[labels[:, None] != target_labels[None, :]] = np.inf
        rows, cols = linear_sum_assignment(cost)
        if not np.array_equal(labels[rows], target_labels[cols]):
            raise ValueError(f"Prediction labels differ: {token}")
        scores, target_scores = np.asarray(prediction["scores"])[rows], np.asarray(reference["scores"])[cols]
        if (not np.allclose(boxes[rows], target[cols], rtol=1e-5, atol=1e-5)
                or not np.allclose(scores, target_scores, rtol=1e-5, atol=1e-5)):
            raise ValueError(f"Prediction values differ: {token}")
        reordered += int(np.count_nonzero(rows != cols))
        max_box_error = max(max_box_error, float(np.max(np.abs(boxes[rows] - target[cols]))))
        max_score_error = max(max_score_error, float(np.max(np.abs(scores - target_scores))))
    return dict(status="complete", reordered_boxes=reordered, max_box_error=max_box_error,
                max_score_error=max_score_error, rtol=1e-5, atol=1e-5)


def collect_parts(parts, infos_hash, *, limit=None):
    """Require identical inference identity and disjoint, complete split coverage."""
    if set(parts) != set(DEFAULT_REPORT_SPLITS):
        raise ValueError("Combined reporting requires both val and test")
    predictions, identities, counts = {}, {}, {}
    common = None
    for split in DEFAULT_REPORT_SPLITS:
        path = Path(parts[split])
        identity = json.loads((path / "identity.json").read_text())
        metrics = json.loads((path / "detection_metrics.json").read_text())
        collection = json.loads((path / "collection.json").read_text())
        if (identity["split"] != split or identity["infos_sha256"] != infos_hash
                or identity["limit"] != limit or identity["world_size"] != 8
                or metrics["status"] != "complete" or collection["status"] != "complete"
                or collection["world_size"] != 8 or collection["missing"] or collection["duplicates"]):
            raise ValueError("Incomplete or mismatched split evaluation")
        comparable = {k: v for k, v in identity.items() if k != "split"}
        if common is not None and comparable != common:
            raise ValueError("Cannot combine different checkpoints or inference protocols")
        common = comparable
        frame_ids = collection["frame_ids"]
        if metrics["samples"] != len(frame_ids) or collection["indices"] != list(range(len(frame_ids))):
            raise ValueError("Invalid split coverage")
        records = [json.loads((path / f"rank_{rank}.json").read_text()) for rank in range(8)]
        merged = merge_predictions(records, frame_ids)
        if set(merged) & predictions.keys():
            raise ValueError("Overlapping validation and test tokens")
        predictions.update(merged)
        identities[split], counts[split] = identity, len(frame_ids)
    return predictions, identities, counts


def combine(infos, parts, output, *, limit=None):
    from tasks.detection_3d.common.evaluation import evaluate
    from tasks.detection_3d.common.runner_data import evaluation_infos
    from tasks.detection_3d.common.schema import HistoryPolicy
    from tasks.detection_3d.common.temporal import TemporalIndex

    infos, output = Path(infos), Path(output)
    predictions, identities, counts = collect_parts(parts, digest(infos / "manifest.json"), limit=limit)
    truth = []
    for split in DEFAULT_REPORT_SPLITS:
        index = TemporalIndex(infos, "gt", split, policy=HistoryPolicy(offsets_us=(0,)), allow_targets=True)
        if limit is not None:
            index.anchors = index.anchors[:limit]
        truth.extend(evaluation_infos(index))
    metrics = evaluate(truth, predictions)
    metrics.update(report_split="val_test", split_counts=counts, evaluation_world_size=8,
                   checkpoint_sha256=identities["val"]["checkpoint_sha256"],
                   selection_split="val", used_for_checkpoint_selection=False,
                   independent_test=False, qualification_only=limit is not None,
                   interpretation="Descriptive combined evaluation; validation participates in checkpoint selection")
    output.mkdir(exist_ok=False, parents=True)
    (output / "identity.json").write_text(json.dumps(dict(source_identities=identities,
        sources={k: str(v) for k, v in parts.items()}, method="recompute_from_union_predictions_and_annotations",
        implementation_sha256=digest(Path(__file__))), indent=2) + "\n")
    (output / "detection_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infos", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = combine(args.infos, {"val": args.val, "test": args.test}, args.output)
    print(json.dumps({k: metrics[k] for k in ("status", "samples", "report_split", "mAP_10class")}))


if __name__ == "__main__":
    main()
