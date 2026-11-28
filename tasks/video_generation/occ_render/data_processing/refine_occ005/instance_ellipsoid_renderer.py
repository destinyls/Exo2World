from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from exo2world_geometry import scale_intrinsic

from instance_gaussian_utils import (
    RenderConfig,
    apply_front_axis_sign,
    box_yaw,
    box_frontness_colors,
    camera_intrinsic_matrix,
    class_color,
    depth_to_brightness,
    is_occ_renderable_box,
    make_transform,
    parse_box_dimensions,
    project_points,
    rotation_z,
    transform_points,
)


def box_corners_source(box: np.ndarray, render_cfg: RenderConfig) -> np.ndarray:
    center = box[:3].astype(np.float64)
    length, width, height = parse_box_dimensions(box, render_cfg.box_size_order)
    radii = np.asarray([length * 0.5, width * 0.5, height * 0.5], dtype=np.float64)
    signs = np.asarray(
        [
            [-1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    return (signs * radii[None, :]) @ rotation_z(box_yaw(box, render_cfg)).T + center[None, :]


def get_source_to_ego(item_data: Dict, render_cfg: RenderConfig) -> np.ndarray:
    if render_cfg.box_frame == "lidar":
        return make_transform(item_data["lidar2ego_rotation"], item_data["lidar2ego_translation"])
    return np.eye(4, dtype=np.float64)


def projected_box_bounds(
    box: np.ndarray,
    item_data: Dict,
    cam_name: str,
    source_to_ego: np.ndarray,
    render_cfg: RenderConfig,
) -> Optional[Tuple[int, int, int, int]]:
    corners_ego = transform_points(box_corners_source(box, render_cfg), source_to_ego)
    uv, depth, _ = project_points(corners_ego, item_data["cams"][cam_name], render_cfg.image_width, render_cfg.image_height)
    positive = depth > render_cfg.min_depth
    if not np.any(positive):
        return None

    uv = uv[positive]
    margin = max(12, int(render_cfg.point_radius) * 4)
    x0 = int(np.floor(np.min(uv[:, 0]))) - margin
    x1 = int(np.ceil(np.max(uv[:, 0]))) + margin
    y0 = int(np.floor(np.min(uv[:, 1]))) - margin
    y1 = int(np.ceil(np.max(uv[:, 1]))) + margin

    x0 = max(x0, 0)
    y0 = max(y0, 0)
    x1 = min(x1, render_cfg.image_width - 1)
    y1 = min(y1, render_cfg.image_height - 1)
    if x0 >= x1 or y0 >= y1:
        return None
    return x0, x1, y0, y1


def pixel_rays_camera(
    cam_info: Dict,
    render_cfg: RenderConfig,
    bounds: Tuple[int, int, int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, x1, y0, y1 = bounds
    xs = np.arange(x0, x1 + 1, dtype=np.float64)
    ys = np.arange(y0, y1 + 1, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")

    intrinsic = camera_intrinsic_matrix(cam_info)
    intrinsic[0, :] *= render_cfg.image_width / 1600.0
    intrinsic[1, :] *= render_cfg.image_height / 900.0

    dirs = np.stack(
        [
            (grid_x.reshape(-1) + 0.5 - intrinsic[0, 2]) / intrinsic[0, 0],
            (grid_y.reshape(-1) + 0.5 - intrinsic[1, 2]) / intrinsic[1, 1],
            np.ones(grid_x.size, dtype=np.float64),
        ],
        axis=1,
    )
    return dirs, grid_x.astype(np.int32).reshape(-1), grid_y.astype(np.int32).reshape(-1)


def scaled_intrinsic(
    intrinsic: np.ndarray, image_width: int, image_height: int,
    *, source_width: int, source_height: int,
) -> np.ndarray:
    return scale_intrinsic(
        intrinsic, target_width=image_width, target_height=image_height,
        source_width=source_width, source_height=source_height,
    )


def project_camera_points(
    points_camera: np.ndarray,
    intrinsic: np.ndarray,
    image_width: int,
    image_height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    depth = points_camera[:, 2]
    valid_depth = depth > 1e-4
    uv = np.zeros((points_camera.shape[0], 2), dtype=np.float64)
    uv[valid_depth, 0] = intrinsic[0, 0] * points_camera[valid_depth, 0] / depth[valid_depth] + intrinsic[0, 2]
    uv[valid_depth, 1] = intrinsic[1, 1] * points_camera[valid_depth, 1] / depth[valid_depth] + intrinsic[1, 2]
    return uv, depth


def pixel_rays_from_intrinsic(
    intrinsic: np.ndarray,
    render_cfg: RenderConfig,
    bounds: Tuple[int, int, int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, x1, y0, y1 = bounds
    xs = np.arange(x0, x1 + 1, dtype=np.float64)
    ys = np.arange(y0, y1 + 1, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
    dirs = np.stack(
        [
            (grid_x.reshape(-1) + 0.5 - intrinsic[0, 2]) / intrinsic[0, 0],
            (grid_y.reshape(-1) + 0.5 - intrinsic[1, 2]) / intrinsic[1, 1],
            np.ones(grid_x.size, dtype=np.float64),
        ],
        axis=1,
    )
    return dirs, grid_x.astype(np.int32).reshape(-1), grid_y.astype(np.int32).reshape(-1)


def ray_ellipsoid_intersections(
    box: np.ndarray,
    ray_origin_source: np.ndarray,
    ray_dirs_source: np.ndarray,
    render_cfg: RenderConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = box[:3].astype(np.float64)
    length, width, height = parse_box_dimensions(box, render_cfg.box_size_order)
    radii = np.asarray([length * 0.5, width * 0.5, height * 0.5], dtype=np.float64)
    box_rot = rotation_z(box_yaw(box, render_cfg))

    origin_local = (ray_origin_source[None, :] - center[None, :]) @ box_rot
    dirs_local = ray_dirs_source @ box_rot
    origin_scaled = origin_local / radii[None, :]
    dirs_scaled = dirs_local / radii[None, :]

    quad_a = np.sum(dirs_scaled * dirs_scaled, axis=1)
    quad_b = 2.0 * np.sum(origin_scaled * dirs_scaled, axis=1)
    quad_c = np.sum(origin_scaled * origin_scaled, axis=1) - 1.0
    discriminant = quad_b * quad_b - 4.0 * quad_a * quad_c
    valid = (quad_a > 1e-9) & (discriminant > 0.0)

    t_near = np.full(ray_dirs_source.shape[0], np.inf, dtype=np.float64)
    t_far = np.full(ray_dirs_source.shape[0], np.inf, dtype=np.float64)
    if np.any(valid):
        sqrt_disc = np.sqrt(discriminant[valid])
        denom = 2.0 * quad_a[valid]
        t0 = (-quad_b[valid] - sqrt_disc) / denom
        t1 = (-quad_b[valid] + sqrt_disc) / denom
        t_near[valid] = np.minimum(t0, t1)
        t_far[valid] = np.maximum(t0, t1)

    hit_local = origin_local + t_near[:, None] * dirs_local
    frontness = np.clip((hit_local[:, 0] / radii[0] + 1.0) * 0.5, 0.0, 1.0)
    frontness = apply_front_axis_sign(frontness, render_cfg)
    return t_near, t_far, frontness


def ray_oriented_ellipsoid_intersections(
    center: np.ndarray,
    radii: np.ndarray,
    local_to_camera: np.ndarray,
    ray_origin_camera: np.ndarray,
    ray_dirs_camera: np.ndarray,
    render_cfg: RenderConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    origin_local = (ray_origin_camera[None, :] - center[None, :]) @ local_to_camera
    dirs_local = ray_dirs_camera @ local_to_camera
    origin_scaled = origin_local / radii[None, :]
    dirs_scaled = dirs_local / radii[None, :]

    quad_a = np.sum(dirs_scaled * dirs_scaled, axis=1)
    quad_b = 2.0 * np.sum(origin_scaled * dirs_scaled, axis=1)
    quad_c = np.sum(origin_scaled * origin_scaled, axis=1) - 1.0
    discriminant = quad_b * quad_b - 4.0 * quad_a * quad_c
    valid = (quad_a > 1e-9) & (discriminant > 0.0)

    t_near = np.full(ray_dirs_camera.shape[0], np.inf, dtype=np.float64)
    t_far = np.full(ray_dirs_camera.shape[0], np.inf, dtype=np.float64)
    if np.any(valid):
        sqrt_disc = np.sqrt(discriminant[valid])
        denom = 2.0 * quad_a[valid]
        t0 = (-quad_b[valid] - sqrt_disc) / denom
        t1 = (-quad_b[valid] + sqrt_disc) / denom
        t_near[valid] = np.minimum(t0, t1)
        t_far[valid] = np.maximum(t0, t1)

    hit_local = origin_local + t_near[:, None] * dirs_local
    frontness = np.clip((hit_local[:, 0] / radii[0] + 1.0) * 0.5, 0.0, 1.0)
    frontness = apply_front_axis_sign(frontness, render_cfg)
    return t_near, t_far, frontness


def analytic_box_color(name: object, frontness: np.ndarray, depth: np.ndarray, render_cfg: RenderConfig) -> np.ndarray:
    colors = box_frontness_colors(name, frontness, render_cfg)
    if render_cfg.color_mode == "semantic_shaded":
        colors = colors * depth_to_brightness(depth, render_cfg.min_depth, render_cfg.max_depth)[:, None]
    return colors


def darker_arrow_color(name: object) -> Tuple[int, int, int]:
    color = np.asarray(class_color(name), dtype=np.float64)
    return tuple(int(v) for v in np.clip(color * 0.68, 0.0, 255.0))


def mix_color(color: Tuple[int, int, int], target: float, weight: float) -> Tuple[int, int, int]:
    source = np.asarray(color, dtype=np.float64)
    mixed = source * (1.0 - weight) + target * weight
    return tuple(int(v) for v in np.clip(mixed, 0.0, 255.0))


def alpha_fill_convex_polygon(
    frame: np.ndarray,
    points: np.ndarray,
    color: Tuple[int, int, int],
    alpha: float,
) -> None:
    polygon = np.round(points).astype(np.int32).reshape((-1, 1, 2))
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon, 255, lineType=cv2.LINE_AA)
    valid = mask > 0
    if not np.any(valid):
        return
    frame[valid] = (
        frame[valid].astype(np.float32) * (1.0 - alpha)
        + np.asarray(color, dtype=np.float32)[None, :] * alpha
    ).astype(np.uint8)


def draw_internal_heading_arrow(
    frame: np.ndarray,
    start_uv: np.ndarray,
    end_uv: np.ndarray,
    color: Tuple[int, int, int],
    render_cfg: RenderConfig,
) -> None:
    if not np.all(np.isfinite(start_uv)) or not np.all(np.isfinite(end_uv)):
        return
    height, width = frame.shape[:2]
    start = (int(round(start_uv[0])), int(round(start_uv[1])))
    end = (int(round(end_uv[0])), int(round(end_uv[1])))
    ok, clipped_start, clipped_end = cv2.clipLine((0, 0, width, height), start, end)
    if not ok:
        return
    start_pt = np.asarray(clipped_start, dtype=np.float64)
    end_pt = np.asarray(clipped_end, dtype=np.float64)
    vector = end_pt - start_pt
    arrow_len = float(np.linalg.norm(vector))
    if arrow_len < 4.0:
        return

    direction = vector / arrow_len
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    shaft_width = float(np.clip(arrow_len * 0.13, 8.0, 24.0))
    head_len = float(np.clip(arrow_len * 0.30, shaft_width * 1.7, arrow_len * 0.58))
    head_width = shaft_width * 2.25
    shaft_end = end_pt - direction * head_len

    shaft = np.stack(
        [
            start_pt + normal * (shaft_width * 0.50),
            shaft_end + normal * (shaft_width * 0.50),
            shaft_end - normal * (shaft_width * 0.50),
            start_pt - normal * (shaft_width * 0.50),
        ],
        axis=0,
    )
    head = np.stack(
        [
            end_pt,
            shaft_end + normal * (head_width * 0.50),
            shaft_end - normal * (head_width * 0.50),
        ],
        axis=0,
    )

    highlight_color = mix_color(color, 255.0, 0.30)
    alpha_fill_convex_polygon(frame, shaft, color, 0.92)
    alpha_fill_convex_polygon(frame, head, color, 0.92)

    outline_thickness = max(1, int(round(shaft_width * 0.16)))
    cv2.line(
        frame,
        tuple(np.round(start_pt + normal * shaft_width * 0.24).astype(int)),
        tuple(np.round(shaft_end + normal * shaft_width * 0.24).astype(int)),
        highlight_color,
        max(1, outline_thickness),
        cv2.LINE_AA,
    )


def draw_internal_heading_arrows(
    frame: np.ndarray,
    arrow_specs: List[Tuple[float, np.ndarray, np.ndarray, Tuple[int, int, int]]],
    render_cfg: RenderConfig,
) -> None:
    for _, start_uv, end_uv, color in sorted(arrow_specs, key=lambda item: item[0], reverse=True):
        draw_internal_heading_arrow(frame, start_uv, end_uv, color, render_cfg)


def source_heading_arrow_projection(
    box: np.ndarray,
    item_data: Dict,
    cam_name: str,
    source_to_ego: np.ndarray,
    render_cfg: RenderConfig,
) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
    center = box[:3].astype(np.float64)
    length, _, _ = parse_box_dimensions(box, render_cfg.box_size_order)
    direction = rotation_z(box_yaw(box, render_cfg)) @ np.asarray(
        [render_cfg.front_axis_sign * length * 0.42, 0.0, 0.0],
        dtype=np.float64,
    )
    arrow_points = np.stack([center - direction * 0.35, center + direction], axis=0)
    uv, depth = project_source_points(arrow_points, item_data, cam_name, source_to_ego, render_cfg)
    if not np.all(depth > render_cfg.min_depth):
        return None
    return float(np.mean(depth)), uv[0], uv[1]


def camera_heading_arrow_projection(
    center: np.ndarray,
    length: float,
    local_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    render_cfg: RenderConfig,
) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
    direction_local = np.asarray(
        [render_cfg.front_axis_sign * length * 0.42, 0.0, 0.0],
        dtype=np.float64,
    )
    direction_camera = direction_local @ local_to_camera.T
    arrow_points = np.stack([center - direction_camera * 0.35, center + direction_camera], axis=0)
    uv, depth = project_camera_points(arrow_points, intrinsic, render_cfg.image_width, render_cfg.image_height)
    if not np.all(depth > render_cfg.min_depth):
        return None
    return float(np.mean(depth)), uv[0], uv[1]


def render_analytic_ellipsoid_frame(
    item_data: Dict,
    cam_name: str,
    render_cfg: RenderConfig,
    background: Optional[np.ndarray] = None,
) -> np.ndarray:
    if background is None:
        frame = np.full((render_cfg.image_height, render_cfg.image_width, 3), 255.0, dtype=np.float64)
    else:
        frame = background.astype(np.float64) * render_cfg.semantic_weight

    boxes = np.asarray(item_data.get("gt_boxes", []), dtype=np.float64)
    names = item_data.get("gt_names", [])
    if boxes.size == 0:
        return np.clip(frame, 0.0, 255.0).astype(np.uint8)
    if boxes.ndim == 1:
        boxes = boxes[None, :]
    if len(names) < boxes.shape[0]:
        names = list(names) + ["unknown"] * (boxes.shape[0] - len(names))
    valid_flags = item_data.get("valid_flag", np.ones((boxes.shape[0],), dtype=bool))

    cam_info = item_data["cams"][cam_name]
    cam_to_ego = make_transform(cam_info["sensor2ego_rotation"], cam_info["sensor2ego_translation"])
    source_to_ego = get_source_to_ego(item_data, render_cfg)
    cam_to_source = np.linalg.inv(source_to_ego) @ cam_to_ego
    ray_origin_source = cam_to_source[:3, 3]
    depth_buffer = np.full((render_cfg.image_height, render_cfg.image_width), np.inf, dtype=np.float64)
    arrow_specs: List[Tuple[float, np.ndarray, np.ndarray, Tuple[int, int, int]]] = []

    for box, name, is_valid in zip(boxes, names, valid_flags):
        if not bool(is_valid) or not np.all(np.isfinite(box[:7])):
            continue
        if not is_occ_renderable_box(name):
            continue

        bounds = projected_box_bounds(box, item_data, cam_name, source_to_ego, render_cfg)
        if bounds is None:
            continue

        ray_dirs_camera, xs, ys = pixel_rays_camera(cam_info, render_cfg, bounds)
        ray_dirs_source = ray_dirs_camera @ cam_to_source[:3, :3].T
        t_near, t_far, frontness = ray_ellipsoid_intersections(
            box, ray_origin_source, ray_dirs_source, render_cfg
        )
        hit_depth = t_near
        valid = (
            (hit_depth > render_cfg.min_depth)
            & (hit_depth < render_cfg.max_depth)
            & (t_far > hit_depth)
            & (hit_depth < depth_buffer[ys, xs])
        )
        if not np.any(valid):
            continue

        xs_hit = xs[valid]
        ys_hit = ys[valid]
        depth_hit = hit_depth[valid]
        colors = analytic_box_color(name, frontness[valid], depth_hit, render_cfg)

        chord = t_far[valid] - t_near[valid]
        length, width, height = parse_box_dimensions(box, render_cfg.box_size_order)
        mean_radius = max((length + width + height) / 6.0, 1e-3)
        alpha = render_cfg.alpha_scale * np.clip(1.0 - np.exp(-chord / mean_radius), 0.15, 1.0)

        old = frame[ys_hit, xs_hit]
        frame[ys_hit, xs_hit] = old * (1.0 - alpha[:, None]) + colors * alpha[:, None]
        depth_buffer[ys_hit, xs_hit] = depth_hit
        if render_cfg.draw_box_heading:
            arrow_projection = source_heading_arrow_projection(box, item_data, cam_name, source_to_ego, render_cfg)
            if arrow_projection is not None:
                arrow_specs.append((*arrow_projection, darker_arrow_color(name)))

    result = np.clip(frame, 0.0, 255.0).astype(np.uint8)
    draw_internal_heading_arrows(result, arrow_specs, render_cfg)
    return result


def render_nuscenes_camera_ellipsoid_frame(
    boxes: Iterable[object],
    camera_intrinsic: np.ndarray,
    render_cfg: RenderConfig,
    background: Optional[np.ndarray] = None,
    *,
    source_width: int,
    source_height: int,
) -> np.ndarray:
    if background is None:
        frame = np.full((render_cfg.image_height, render_cfg.image_width, 3), 255.0, dtype=np.float64)
    else:
        frame = background.astype(np.float64) * render_cfg.semantic_weight

    intrinsic = scaled_intrinsic(
        camera_intrinsic, render_cfg.image_width, render_cfg.image_height,
        source_width=source_width, source_height=source_height,
    )
    depth_buffer = np.full((render_cfg.image_height, render_cfg.image_width), np.inf, dtype=np.float64)
    ray_origin_camera = np.zeros((3,), dtype=np.float64)
    arrow_specs: List[Tuple[float, np.ndarray, np.ndarray, Tuple[int, int, int]]] = []

    for box in boxes:
        name = getattr(box, "name", "unknown")
        if not is_occ_renderable_box(name):
            continue
        corners = np.asarray(box.corners().T, dtype=np.float64)
        uv, depth = project_camera_points(corners, intrinsic, render_cfg.image_width, render_cfg.image_height)
        positive = depth > render_cfg.min_depth
        if not np.any(positive):
            continue

        uv_visible = uv[positive]
        margin = max(12, int(render_cfg.point_radius) * 4)
        x0 = max(int(np.floor(np.min(uv_visible[:, 0]))) - margin, 0)
        x1 = min(int(np.ceil(np.max(uv_visible[:, 0]))) + margin, render_cfg.image_width - 1)
        y0 = max(int(np.floor(np.min(uv_visible[:, 1]))) - margin, 0)
        y1 = min(int(np.ceil(np.max(uv_visible[:, 1]))) + margin, render_cfg.image_height - 1)
        if x0 >= x1 or y0 >= y1:
            continue

        width, length, height = [float(v) for v in box.wlh]
        radii = np.asarray([length * 0.5, width * 0.5, height * 0.5], dtype=np.float64)
        local_to_camera = np.asarray(box.orientation.rotation_matrix, dtype=np.float64)
        center = np.asarray(box.center, dtype=np.float64)

        ray_dirs_camera, xs, ys = pixel_rays_from_intrinsic(intrinsic, render_cfg, (x0, x1, y0, y1))
        t_near, t_far, frontness = ray_oriented_ellipsoid_intersections(
            center,
            radii,
            local_to_camera,
            ray_origin_camera,
            ray_dirs_camera,
            render_cfg,
        )
        hit_depth = t_near
        valid = (
            (hit_depth > render_cfg.min_depth)
            & (hit_depth < render_cfg.max_depth)
            & (t_far > hit_depth)
            & (hit_depth < depth_buffer[ys, xs])
        )
        if not np.any(valid):
            continue

        xs_hit = xs[valid]
        ys_hit = ys[valid]
        depth_hit = hit_depth[valid]
        colors = analytic_box_color(name, frontness[valid], depth_hit, render_cfg)

        chord = t_far[valid] - t_near[valid]
        mean_radius = max((length + width + height) / 6.0, 1e-3)
        alpha = render_cfg.alpha_scale * np.clip(1.0 - np.exp(-chord / mean_radius), 0.15, 1.0)
        old = frame[ys_hit, xs_hit]
        frame[ys_hit, xs_hit] = old * (1.0 - alpha[:, None]) + colors * alpha[:, None]
        depth_buffer[ys_hit, xs_hit] = depth_hit
        if render_cfg.draw_box_heading:
            arrow_projection = camera_heading_arrow_projection(center, length, local_to_camera, intrinsic, render_cfg)
            if arrow_projection is not None:
                arrow_specs.append((*arrow_projection, darker_arrow_color(name)))

    result = np.clip(frame, 0.0, 255.0).astype(np.uint8)
    draw_internal_heading_arrows(result, arrow_specs, render_cfg)
    return result


BOX_EDGES = (
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)

PLUS_X_FACE_EDGES = ((4, 5), (4, 6), (5, 7), (6, 7))
MINUS_X_FACE_EDGES = ((0, 1), (0, 2), (1, 3), (2, 3))


def draw_clipped_line(
    frame: np.ndarray,
    point_a: np.ndarray,
    point_b: np.ndarray,
    color: Tuple[int, int, int],
    thickness: int,
) -> None:
    height, width = frame.shape[:2]
    pt1 = (int(round(point_a[0])), int(round(point_a[1])))
    pt2 = (int(round(point_b[0])), int(round(point_b[1])))
    ok, clipped_a, clipped_b = cv2.clipLine((0, 0, width, height), pt1, pt2)
    if ok:
        cv2.line(frame, clipped_a, clipped_b, color, thickness, cv2.LINE_AA)


def project_source_points(
    points_source: np.ndarray,
    item_data: Dict,
    cam_name: str,
    source_to_ego: np.ndarray,
    render_cfg: RenderConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    points_ego = transform_points(points_source, source_to_ego)
    uv, depth, _ = project_points(points_ego, item_data["cams"][cam_name], render_cfg.image_width, render_cfg.image_height)
    return uv, depth


def draw_heading_arrow(
    frame: np.ndarray,
    box: np.ndarray,
    item_data: Dict,
    cam_name: str,
    source_to_ego: np.ndarray,
    render_cfg: RenderConfig,
    color: Tuple[int, int, int],
) -> None:
    center = box[:3].astype(np.float64)
    length, _, _ = parse_box_dimensions(box, render_cfg.box_size_order)
    heading = rotation_z(box_yaw(box, render_cfg)) @ np.asarray(
        [render_cfg.front_axis_sign * length * 0.5, 0.0, 0.0],
        dtype=np.float64,
    )
    arrow_points = np.stack([center, center + heading], axis=0)
    uv, depth = project_source_points(arrow_points, item_data, cam_name, source_to_ego, render_cfg)
    if np.all(depth > render_cfg.min_depth):
        start = (int(round(uv[0, 0])), int(round(uv[0, 1])))
        end = (int(round(uv[1, 0])), int(round(uv[1, 1])))
        shadow = max(render_cfg.box_line_thickness + 2, 3)
        cv2.arrowedLine(frame, start, end, (0, 0, 0), shadow, cv2.LINE_AA, tipLength=0.25)
        cv2.arrowedLine(frame, start, end, color, render_cfg.box_line_thickness, cv2.LINE_AA, tipLength=0.25)


def draw_box_wireframes(frame: np.ndarray, item_data: Dict, cam_name: str, render_cfg: RenderConfig) -> np.ndarray:
    boxes = np.asarray(item_data.get("gt_boxes", []), dtype=np.float64)
    names = item_data.get("gt_names", [])
    if boxes.size == 0:
        return frame
    if boxes.ndim == 1:
        boxes = boxes[None, :]
    if len(names) < boxes.shape[0]:
        names = list(names) + ["unknown"] * (boxes.shape[0] - len(names))
    valid_flags = item_data.get("valid_flag", np.ones((boxes.shape[0],), dtype=bool))

    source_to_ego = get_source_to_ego(item_data, render_cfg)
    thickness = max(int(render_cfg.box_line_thickness), 1)

    for box, name, is_valid in zip(boxes, names, valid_flags):
        if not bool(is_valid) or not np.all(np.isfinite(box[:7])):
            continue
        if not is_occ_renderable_box(name):
            continue

        corners = box_corners_source(box, render_cfg)
        uv, depth = project_source_points(corners, item_data, cam_name, source_to_ego, render_cfg)
        edge_color = tuple(int(v) for v in class_color(name))
        front_color = tuple(int(v) for v in np.clip(class_color(name) * 0.55 + 255.0 * 0.45, 0, 255))
        front_edges = PLUS_X_FACE_EDGES if render_cfg.front_axis_sign >= 0 else MINUS_X_FACE_EDGES

        for edge in BOX_EDGES:
            idx_a, idx_b = edge
            if depth[idx_a] <= render_cfg.min_depth or depth[idx_b] <= render_cfg.min_depth:
                continue
            color = front_color if edge in front_edges else edge_color
            draw_clipped_line(frame, uv[idx_a], uv[idx_b], (0, 0, 0), thickness + 2)
            draw_clipped_line(frame, uv[idx_a], uv[idx_b], color, thickness)

        if render_cfg.draw_box_heading:
            draw_heading_arrow(frame, box, item_data, cam_name, source_to_ego, render_cfg, front_color)

    return frame
