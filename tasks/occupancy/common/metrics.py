"""Coverage-strict, streaming voxel metrics shared by all six models."""

import numpy as np

from .grid import CLASSES, IGNORE


class OccupancyMetrics:
    def __init__(self, expected_ids):
        ids = list(expected_ids)
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Expected unique, nonempty evaluation identities")
        self.expected = set(ids)
        self.seen = set()
        self.matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
        self.valid_voxels = 0

    def update(self, frame_id, prediction, target):
        if frame_id not in self.expected or frame_id in self.seen:
            raise ValueError(f"Unexpected or repeated prediction: {frame_id}")
        prediction, target = np.asarray(prediction), np.asarray(target)
        if prediction.shape != target.shape or prediction.ndim != 3:
            raise ValueError("Prediction and target must have matching XYZ grids")
        if not all(np.issubdtype(a.dtype, np.integer) for a in (prediction, target)):
            raise ValueError("Predictions and targets must be integer semantic labels")
        if np.any((prediction < 0) | (prediction >= len(CLASSES))):
            raise ValueError("Predictions must cover every voxel with a mapped class")
        valid = target != IGNORE
        if np.any((target[valid] < 0) | (target[valid] >= len(CLASSES))) or not valid.any():
            raise ValueError("Invalid or entirely ignored target")
        n = len(CLASSES)
        self.matrix += np.bincount(n * target[valid].astype(np.int64) + prediction[valid],
                                   minlength=n * n).reshape(n, n)
        self.valid_voxels += int(valid.sum())
        self.seen.add(frame_id)

    def result(self):
        if self.seen != self.expected:
            raise ValueError(f"Missing {len(self.expected - self.seen)} predictions")
        m = self.matrix
        union = m.sum(0) + m.sum(1) - m.diagonal()
        iou = np.divide(m.diagonal(), union, out=np.full(len(CLASSES), np.nan), where=union > 0)
        occupied_tp = int(m[1:, 1:].sum())
        occupied_union = int(m.sum() - m[0, 0])
        return dict(status="complete", samples=len(self.seen), valid_voxels=self.valid_voxels,
                    semantic_miou=float(np.nanmean(iou[1:])) if np.isfinite(iou[1:]).any() else None,
                    occupied_iou=occupied_tp / occupied_union if occupied_union else None,
                    per_class_iou={k: float(v) if np.isfinite(v) else None for k, v in zip(CLASSES, iou)},
                    missing_classes=[CLASSES[i] for i in range(1, len(CLASSES)) if union[i] == 0],
                    mean_policy="occupied classes with nonzero union; absent classes reported as null",
                    metric_scope="derived-label-valid voxels, not official Occ3D visibility protocol",
                    confusion_matrix=m.tolist(), frame_ids=sorted(self.seen))
