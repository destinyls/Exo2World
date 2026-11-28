"""Real 0.1 m ego OCC to GaussianAD's 0.5 m canonical-LiDAR target grid.

This is label preparation, not fabricated sensor visibility. Unknown remains
ignored; only a fully observed free cell is assigned free. Future targets must
come from actual half-second neighbors in the same phase sequence.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion

LOWER = (-30., -30., -2.)
SHAPE = (120, 120, 8)
RESOLUTION = 0.5


def calibration(row):
    matrix = np.eye(4)
    matrix[:3, :3] = Quaternion(row['lidar2ego_rotation']).rotation_matrix
    matrix[:3, 3] = row['lidar2ego_translation']
    return matrix


def flow_transform(anchor, future, displacement):
    """Future ego labels into current-axis, translated-origin flow coordinates.

    The native flow head translates by the predicted XY trajectory, without
    predicting future yaw. Future poses are supervision only, never model input.
    """
    try:
        from ..common.fourcam import pose
    except ImportError:
        from e2e_common.fourcam import pose
    translated = pose(anchor).copy()
    translated[:3, 3] += translated[:3, :2] @ np.asarray(displacement)
    return calibration(future) @ np.linalg.inv(pose(future)) @ translated


def centers(lower=LOWER, shape=SHAPE, resolution=RESOLUTION):
    return np.stack(np.meshgrid(*[(np.arange(n) + .5) * resolution + start
                                 for n, start in zip(shape, lower)], indexing='ij'), -1)


def resample(semantics, lidar_to_ego, *, origin=(-64., -64., -6.), voxel=0.1,
             lower=LOWER, shape=SHAPE, resolution=RESOLUTION):
    """Occupied-majority subcell sampling with the full rigid calibration."""
    semantics = np.asarray(semantics)
    matrix = np.asarray(lidar_to_ego, dtype=np.float64)
    if semantics.ndim != 3 or not np.issubdtype(semantics.dtype, np.integer):
        raise ValueError('Expected integer XYZ occupancy')
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1.)):
        raise ValueError('Expected a proper canonical-LiDAR-to-ego rigid transform')
    factor = resolution / voxel
    if factor < 1 or not np.isclose(factor, round(factor)):
        raise ValueError('Target subcells must be an integer multiple of source resolution')
    factor = int(round(factor))
    axis = (np.arange(factor) + .5) * voxel - resolution / 2
    offsets = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
    xyz = centers(lower, shape, resolution).reshape(-1, 3)
    output = np.full(len(xyz), 255, dtype=np.uint8)
    for begin in range(0, len(xyz), 1024):
        points = xyz[begin:begin + 1024, None] + offsets[None]
        points = points @ matrix[:3, :3].T + matrix[:3, 3]
        indices = np.floor((points - origin) / voxel + 1e-8).astype(np.int64)
        valid = ((indices >= 0) & (indices < semantics.shape)).all(-1)
        labels = np.full(valid.shape, 255, dtype=np.int64)
        labels[valid] = semantics[tuple(indices[valid].T)]
        if ((labels < 0) | ((labels > 17) & (labels != 255))).any():
            raise ValueError('Unmapped occupancy class')
        labels[labels == 255] = 0
        encoded = labels + np.arange(len(labels))[:, None] * 18
        counts = np.bincount(encoded.ravel(), minlength=len(labels) * 18).reshape(-1, 18)
        chunk = output[begin:begin + len(labels)]
        chunk[counts[:, 17] == factor ** 3] = 17
        occupied = counts[:, 1:17]
        present = occupied.max(-1) > 0
        chunk[present] = occupied[present].argmax(-1) + 1
    return output.reshape(shape)


class OccupancyTargets:
    def __init__(self, data, cache):
        self.data = data
        self.cache = Path(cache)
        self.roots = {}

    def source(self, row):
        image = Path(next(iter(row['cams'].values()))['data_path'])
        if image.parents[1].name != 'samples':
            raise ValueError('Expected dataset/samples/CAM/file image layout')
        root = image.parents[2]
        if root not in self.roots:
            metadata = json.loads((root / 'gts/occ_meta.json').read_text())
            expected = dict(axis_order='xyz', semantics_key='semantics', free_label=17,
                            grid_shape=[1280, 1280, 128], origin=[-64., -64., -6.],
                            voxel_size=[.1, .1, .1])
            if any(metadata.get(key) != value for key, value in expected.items()):
                raise ValueError('Unsupported native OCC metadata')
            if metadata.get('occ_frame') not in ('vehicle', 'virtual_ego'):
                raise ValueError('Occupancy is not in the native ego frame')
            scenes = {s['token']: s['name'] for s in json.loads((root / 'v1.0-trainval/scene.json').read_text())}
            self.roots[root] = scenes
        return root / 'gts' / self.roots[root][row['source_scene_token']] / row['token'] / 'labels.npz'

    def target(self, index, matrix=None):
        row = self.data.rows[index]
        path = self.source(row)
        matrix = calibration(row) if matrix is None else np.asarray(matrix)
        stat = path.stat()
        identity = dict(version='gaussianad_canonical_subcell_v1', source=str(path),
                        size=stat.st_size, mtime_ns=stat.st_mtime_ns, transform=matrix.tolist(),
                        lower=LOWER, shape=SHAPE, resolution=RESOLUTION)
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        cached = self.cache / (digest + '.npz')
        if cached.is_file():
            with np.load(cached, allow_pickle=False) as archive:
                labels = archive['labels']
            if labels.shape != SHAPE or labels.dtype != np.uint8:
                raise ValueError('Invalid private target cache')
            return labels
        with np.load(path, allow_pickle=False) as archive:
            semantics = archive['semantics']
            if semantics.shape != (1280, 1280, 128):
                raise ValueError('Native target shape differs from metadata')
            labels = resample(semantics, matrix)
        self.cache.mkdir(parents=True, exist_ok=True)
        temporary = cached.with_name(f'.{digest}.{os.getpid()}.tmp')
        with temporary.open('xb') as stream:
            np.savez_compressed(stream, labels=labels, identity=json.dumps(identity, sort_keys=True))
        temporary.replace(cached)
        return labels

    def future(self, index):
        anchor = self.data.rows[index]
        trajectory = np.asarray(anchor['gt_ego_fut_trajs']).cumsum(0)
        result = []
        for step in range(1, 7):
            future = self.data.neighbor(index, step, required=True)
            matrix = flow_transform(anchor, self.data.rows[future], trajectory[step - 1])
            result.append(dict(occ_label=self.target(future, matrix), flow_valid_flag=1))
        return result
