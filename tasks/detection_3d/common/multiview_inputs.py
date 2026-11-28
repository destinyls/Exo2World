"""Calibrated four-camera inputs, shared only by the new detector integrations."""

import numpy as np

from .image_geometry import ImageGeometry
from .schema import CAMERAS, check_sample
from .targets import target_arrays

SOURCE_WH = (1280, 704)
RESIZE_WH = (800, 440)
PAD_WH = (800, 448)
IMAGE_AFFINE = np.diag([0.625, 0.625, 1.0])
PC_RANGE = np.array([-51.2, -51.2, -5., 51.2, 51.2, 3.])


def camera_geometry(frame, reference, geometry=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return augmented K, reference-to-camera and reference-to-image matrices."""
    intrinsics, extrinsics, projections = [], [], []
    for name in CAMERAS:
        camera = frame.cameras[name]
        intrinsic = (geometry or ImageGeometry()).affine @ np.asarray(camera["intrinsic"], dtype=np.float64)
        extrinsic = np.linalg.solve(np.asarray(camera["camera_to_global"]), np.asarray(reference.model_to_global))
        k4 = np.eye(4)
        k4[:3, :3] = intrinsic
        intrinsics.append(k4)
        extrinsics.append(extrinsic)
        projections.append(k4 @ extrinsic)
    values = tuple(np.asarray(items, dtype=np.float32) for items in (intrinsics, extrinsics, projections))
    if not all(np.isfinite(v).all() for v in values):
        raise ValueError("Non-finite calibration")
    return values


def project_targets(boxes: np.ndarray, labels: np.ndarray, intrinsic: np.ndarray,
                    model_to_camera: np.ndarray, geometry=None) -> dict:
    """Project current 3D cuboids, clipping edges at the camera near plane.

    These are geometric amodal targets, not manually annotated visible 2D boxes.
    Only centres inside the unpadded image qualify for the auxiliary heads.
    """
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.count_nonzero(signs[i] != signs[j]) == 1]
    out = dict(boxes2d=[], centers2d=[], depths=[], labels=[], indices=[], rotations=[], centers3d=[], sizes=[])
    near, width, height = 1e-3, *(geometry or ImageGeometry()).resize_wh
    for index, (box, label) in enumerate(zip(boxes, labels)):
        c, s = np.cos(box[6]), np.sin(box[6])
        orientation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        center = model_to_camera[:3, :3] @ box[:3] + model_to_camera[:3, 3]
        if center[2] <= near:
            continue
        center_uv = intrinsic[:3, :3] @ center
        center_uv = center_uv[:2] / center_uv[2]
        if not (0 <= center_uv[0] < width and 0 <= center_uv[1] < height):
            continue
        corners = (signs * box[3:6] / 2) @ orientation.T + box[:3]
        corners = corners @ model_to_camera[:3, :3].T + model_to_camera[:3, 3]
        visible = [point for point in corners if point[2] >= near]
        for i, j in edges:
            a, b = corners[i], corners[j]
            if (a[2] < near) != (b[2] < near):
                visible.append(a + (near - a[2]) / (b[2] - a[2]) * (b - a))
        pixels = np.asarray(visible) @ intrinsic[:3, :3].T
        pixels = pixels[:, :2] / pixels[:, 2:3]
        low = np.maximum(pixels.min(0), [0, 0])
        high = np.minimum(pixels.max(0), [width, height])
        if np.any(high - low <= 1e-5):
            continue
        out["boxes2d"].append([*low, *high])
        out["centers2d"].append(center_uv)
        out["depths"].append(center[2])
        out["labels"].append(label)
        out["indices"].append(index)
        out["rotations"].append(model_to_camera[:3, :3] @ orientation)
        out["centers3d"].append(center)
        out["sizes"].append(box[[4, 3, 5]])  # DD3D uses width, length, height.
    shapes = dict(boxes2d=(-1, 4), centers2d=(-1, 2), depths=(-1,), labels=(-1,), indices=(-1,),
                  rotations=(-1, 3, 3), centers3d=(-1, 3), sizes=(-1, 3))
    return {key: np.asarray(value, dtype=np.int64 if key in ("labels", "indices") else np.float32).reshape(shapes[key])
            for key, value in out.items()}


class MultiViewAdapter:
    """No MMCV imports in worker processes; native boxes are made on the device."""

    def __init__(self, model: str, policy, *, training: bool, missing_velocity: str = "zero", geometry=None):
        from .model_profiles import profile

        self.model, self.policy, self.training = model, policy, training
        self.missing_velocity = missing_velocity
        self.geometry = geometry or ImageGeometry()
        if policy != profile(model).policy():
            raise ValueError("History policy differs from the model profile")

    def image_frame_indices(self, sample):
        return range(len(sample.frames))

    def encode(self, sample, targets=None) -> dict:
        import cv2
        import torch

        check_sample(sample, targets)
        geometry = self.geometry
        if sample.policy != self.policy or self.training != (targets is not None):
            raise ValueError("History/target access differs from the adapter contract")
        images, metas, per_frame_geometry = [], [], []
        image_indices = set(self.image_frame_indices(sample))
        for frame_index, frame in enumerate(sample.frames):
            frame_images = []
            for name in CAMERAS if frame_index in image_indices else ():
                path = frame.cameras[name]["path"]
                image = cv2.imread(path, cv2.IMREAD_COLOR)
                if image is None or image.shape[:2] != SOURCE_WH[::-1]:
                    raise ValueError(f"Expected readable 1280x704 RGB: {path}")
                if geometry.resize_wh != geometry.source_wh:
                    image = cv2.resize(image, geometry.resize_wh, interpolation=cv2.INTER_LINEAR)
                image = image[..., ::-1].astype(np.float32)
                image = (image - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
                padded = np.zeros((*geometry.pad_wh[::-1], 3), dtype=np.float32)
                padded[:geometry.resize_wh[1]] = image
                frame_images.append(torch.from_numpy(padded.transpose(2, 0, 1).copy()))
            reference = frame if self.model == "streampetr" else sample.current
            intrinsic, extrinsic, projection = camera_geometry(frame, reference, geometry)
            per_frame_geometry.append(camera_geometry(frame, frame, geometry))
            metas.append(dict(
                sample_idx=frame.frame_id, scene_token=sample.anchor.sequence_id,
                timestamp=frame.timestamp_us / 1e6,
                # Relative clocks avoid epoch-sized float32 subtraction in temporal models.
                img_timestamp=[(frame.timestamp_us - sample.current.timestamp_us) / 1e6] * len(CAMERAS),
                filename=[frame.cameras[c]["path"] for c in CAMERAS],
                ori_shape=[(*SOURCE_WH[::-1], 3)] * len(CAMERAS),
                img_shape=[(*geometry.pad_wh[::-1], 3)] * len(CAMERAS),
                valid_shape=[(*geometry.resize_wh[::-1], 3)] * len(CAMERAS),
                pad_shape=[(*geometry.pad_wh[::-1], 3)] * len(CAMERAS),
                lidar2img=projection, cam_intrinsic=intrinsic[:, :3, :3],
                cam2lidar=np.linalg.inv(extrinsic), intrinsics=intrinsic, extrinsics=extrinsic,
                scale_factor=np.array([geometry.affine[0, 0], geometry.affine[1, 1]] * 2, dtype=np.float32), flip=False))
            if frame_images:
                images.append(torch.stack(frame_images))
        result = dict(images=torch.stack(images)[None], metas=metas,
                      poses=torch.tensor(np.asarray([f.model_to_global for f in sample.frames]), dtype=torch.float32),
                      times=torch.tensor([(f.timestamp_us - sample.current.timestamp_us) / 1e6 for f in sample.frames],
                                         dtype=torch.float64), valid_history=sample.valid_history)
        if self.model == "bevdet4d":
            result["camera_to_model"] = torch.tensor(np.asarray([np.linalg.inv(g[1]) for g in per_frame_geometry]))
            result["raw_intrinsics"] = torch.tensor(np.asarray([
                [f.cameras[c]["intrinsic"] for c in CAMERAS] for f in sample.frames]), dtype=torch.float32)
        if targets is not None:
            boxes, labels = target_arrays(targets, self.missing_velocity)
            keep = np.all((boxes[:, :3] >= PC_RANGE[:3]) & (boxes[:, :3] <= PC_RANGE[3:]), axis=1)
            boxes, labels = boxes[keep], labels[keep]
            result.update(boxes=torch.from_numpy(boxes), labels=torch.from_numpy(labels))
            if self.model in {"streampetr", "bevformer_v2"}:
                intrinsic, extrinsic, _ = per_frame_geometry[-1]
                result["perspective"] = [project_targets(boxes, labels, k, e, geometry) for k, e in zip(intrinsic, extrinsic)]
        return result

    def protocol(self) -> dict:
        from .model_profiles import profile

        return profile(self.model).contract()
