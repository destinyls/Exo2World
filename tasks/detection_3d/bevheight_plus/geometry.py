"""Height relative to current model-LiDAR z=0, not an estimated road surface.

The camera may lie below this plane. Signed reference heights are essential;
the roadside assumption abs(camera_height) is not valid for this frame.
"""

import numpy as np


def height_calibration(camera_to_reference):
    matrix = np.asarray(camera_to_reference, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected finite camera-to-reference 4x4")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5):
        raise ValueError("Camera calibration must be a proper rigid rotation")
    down = -rotation[2]
    target = np.array([0., 1., 0.])
    cross = np.cross(down, target)
    cosine = np.clip(np.dot(down, target), -1., 1.)
    if cosine < -1 + 1e-10:
        aligned = np.diag([1., -1., -1.])
    else:
        x, y, z = cross
        skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        aligned = np.eye(3) + skew + skew @ skew / (1. + cosine)
    virtual = np.eye(4)
    virtual[:3, :3] = aligned
    return virtual.astype(np.float32), np.array([matrix[2, 3]], dtype=np.float32)


def lift_height(points, camera_to_reference, intrinsic, *, invalid_value=-10000.):
    """Differentiable ray/height-plane intersection; points end in (u,v,z_ref)."""
    import torch

    rays = torch.cat((points[..., :2], torch.ones_like(points[..., 2:])), -1)
    # Invert each camera once, not one broadcasted solve per height/pixel.
    ray_transform = camera_to_reference[..., :3, :3] @ torch.linalg.inv(intrinsic)
    rays = (ray_transform @ rays.unsqueeze(-1)).squeeze(-1)
    origin = camera_to_reference[..., :3, 3]
    denominator = rays[..., 2]
    safe = torch.where(denominator.abs() > 1e-6, denominator, torch.ones_like(denominator))
    distance = (points[..., 2] - origin[..., 2]) / safe
    valid = (denominator.abs() > 1e-6) & (distance > 0) & torch.isfinite(distance)
    result = origin + distance[..., None] * rays
    return torch.where(valid[..., None], result, torch.full_like(result, invalid_value)), valid


def project_supervision(points, camera_to_reference, intrinsic, geometry):
    """One visible point per pixel, paired camera-Z and signed reference-height.

    Points are already in the current common model-LiDAR coordinate system.
    Both targets use the closest positive camera-Z, never independent z buffers.
    """
    points = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(camera_to_reference, dtype=np.float64)
    camera = (points - matrix[:3, 3]) @ matrix[:3, :3]
    keep = np.isfinite(camera).all(1) & np.isfinite(points).all(1) & (camera[:, 2] >= 1.) & (camera[:, 2] < 60.)
    camera, heights = camera[keep], points[keep, 2]
    projected = camera @ (geometry.affine @ intrinsic).T
    uv = np.rint(projected[:, :2] / projected[:, 2:3]).astype(np.int64)
    width, height = geometry.resize_wh
    keep = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    uv, depth, heights = uv[keep], camera[keep, 2], heights[keep]
    order = np.lexsort((depth, uv[:, 1] * width + uv[:, 0]))
    uv, depth, heights = uv[order], depth[order], heights[order]
    distinct = np.r_[True, np.any(uv[1:] != uv[:-1], axis=1)] if len(uv) else np.zeros(0, dtype=bool)
    uv, depth, heights = uv[distinct], depth[distinct], heights[distinct]
    shape = geometry.pad_wh[::-1]
    dmap = np.zeros(shape, dtype=np.float32)
    hmap = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=bool)
    dmap[uv[:, 1], uv[:, 0]], hmap[uv[:, 1], uv[:, 0]] = depth, heights
    mask[uv[:, 1], uv[:, 0]] = True
    return dmap, hmap, mask
