"""Column-vector transforms, metres and radians. Model axes: right X, forward Y."""

import numpy as np

MODEL_FROM_NATIVE = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def rotation(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("Invalid wxyz quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def transform(record):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation(record["rotation"])
    matrix[:3, 3] = record["translation"]
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite pose")
    return matrix


def camera_in_reference(camera, reference):
    matrix = np.linalg.solve(np.asarray(reference.model_to_global), np.asarray(camera["camera_to_global"]))
    return dict(data_path=camera["path"], cam_intrinsic=camera["intrinsic"],
                sensor2lidar_rotation=matrix[:3, :3], sensor2lidar_translation=matrix[:3, 3])
