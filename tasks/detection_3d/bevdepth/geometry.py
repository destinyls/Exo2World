"""Four-camera metric depth in the same canonical frame as the frozen boxes."""

import numpy as np

CAMERAS = ("CAM_FRONT", "CAM_RIGHT", "CAM_LEFT", "CAM_BACK")
CLASSES = (
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
)
SCALE = 0.625
HEIGHT, WIDTH = 448, 800


def project_depth(points, camera, native_to_model, scale=SCALE, *, geometry=None):
    """Camera Z, nearest positive point per pixel; zero means no observation."""
    points = np.asarray(points, dtype=np.float64)[:, :3] @ np.asarray(native_to_model).T
    cam = (points - np.asarray(camera["sensor2lidar_translation"])) @ np.asarray(camera["sensor2lidar_rotation"])
    cam = cam[np.isfinite(cam).all(axis=1) & (cam[:, 2] > 0)]
    projected = cam @ np.asarray(camera["cam_intrinsic"]).T
    if geometry is not None:
        projected = projected @ geometry.affine.T
    uv = projected[:, :2] / projected[:, 2:3]
    if geometry is None:
        uv *= scale
    width, height = geometry.resize_wh if geometry is not None else (800, 440)
    output_wh = geometry.pad_wh if geometry is not None else (WIDTH, HEIGHT)
    valid = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    uv = np.floor(uv[valid]).astype(np.int64)
    depth = np.full(output_wh[::-1], np.inf, dtype=np.float32)
    np.minimum.at(depth, (uv[:, 1], uv[:, 0]), cam[valid, 2])
    depth[~np.isfinite(depth)] = 0
    return depth


def camera_matrices(camera, *, geometry=None):
    sensor = np.eye(4, dtype=np.float32)
    sensor[:3, :3] = camera["sensor2lidar_rotation"]
    sensor[:3, 3] = camera["sensor2lidar_translation"]
    intrinsic = np.eye(4, dtype=np.float32)
    intrinsic[:3, :3] = camera["cam_intrinsic"]
    ida = np.eye(4, dtype=np.float32)
    if geometry is None:
        ida[0, 0] = ida[1, 1] = SCALE
    else:
        ida[:3, :3] = geometry.affine
    return sensor, intrinsic, ida
