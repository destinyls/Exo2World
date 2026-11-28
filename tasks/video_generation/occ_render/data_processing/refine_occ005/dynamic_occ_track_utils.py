import glob
import hashlib
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from nuscenes_track_utils import KeyframeBox, KeyframeTrackData, group_boxes_by_track
except ImportError:
    from .nuscenes_track_utils import KeyframeBox, KeyframeTrackData, group_boxes_by_track


@dataclass(frozen=True)
class TrackObservation:
    track_id: str
    sample_token: str
    sample_index: int
    annotation_token: str
    semantic_id: int
    semantic_name: str
    center_global: Tuple[float, float, float]
    size_wlh: Tuple[float, float, float]
    yaw_global: float
    world_to_obj: np.ndarray
    obj_to_world: np.ndarray
    world_to_occ: np.ndarray
    occ_to_world: np.ndarray
    occ_path: str
    track_id_hash: int

    @property
    def local_extents(self) -> np.ndarray:
        width, length, height = self.size_wlh
        return np.asarray([length, width, height], dtype=np.float64) * 0.5


@dataclass(frozen=True)
class ObjectTrack:
    track_id: str
    semantic_id: int
    semantic_name: str
    observations: Tuple[TrackObservation, ...]

    def observation_by_token(self, token: str) -> Optional[TrackObservation]:
        for observation in self.observations:
            if observation.sample_token == token:
                return observation
        return None


def yaw_to_matrix(yaw: float) -> np.ndarray:
    cosine = float(np.cos(yaw))
    sine = float(np.sin(yaw))
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.asarray(
        [
            [cosine, -sine, 0.0],
            [sine, cosine, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return matrix


def make_obj_to_world(center_global: Sequence[float], yaw_global: float) -> np.ndarray:
    transform = yaw_to_matrix(float(yaw_global))
    transform[:3, 3] = np.asarray(center_global, dtype=np.float64)
    return transform


def transform_points_np(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    ones = np.ones((points.shape[0], 1), dtype=np.float64)
    points_h = np.concatenate([points.astype(np.float64), ones], axis=1)
    return (transform @ points_h.T).T[:, :3]


def track_id_hash(track_id: str) -> int:
    digest = hashlib.blake2b(track_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def resolve_occ_path(occ_base_path: str, scene_name: str, token: str, npz_name: str, eval_mode: str) -> Optional[str]:
    candidates = [
        os.path.join(occ_base_path, scene_name, token, npz_name),
        os.path.join(occ_base_path, token, npz_name),
        os.path.join(occ_base_path, eval_mode, scene_name, token, npz_name),
        os.path.join(occ_base_path, eval_mode, token, npz_name),
        os.path.join(occ_base_path, scene_name, token, "labels.npz"),
        os.path.join(occ_base_path, token, "labels.npz"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    matches = sorted(glob.glob(os.path.join(occ_base_path, "*", token, npz_name)))
    if matches:
        return matches[0]
    matches = sorted(glob.glob(os.path.join(occ_base_path, "*", token, "labels.npz")))
    return matches[0] if matches else None


def make_observation(
    box: KeyframeBox,
    scene_name: str,
    occ_base_path: str,
    occ_frame: str,
    occ_npz_name: str,
    eval_mode: str,
) -> TrackObservation:
    if occ_frame == "ego":
        occ_to_world = box.ego_to_global
    elif occ_frame == "lidar":
        occ_to_world = box.lidar_to_global
    else:
        raise ValueError(f"Unsupported occ_frame={occ_frame}")

    occ_path = resolve_occ_path(occ_base_path, scene_name, box.sample_token, occ_npz_name, eval_mode)
    if occ_path is None:
        raise FileNotFoundError(f"Missing OCC labels for token={box.sample_token} under {occ_base_path}")

    obj_to_world = make_obj_to_world(box.center_global, box.yaw_global)
    return TrackObservation(
        track_id=box.track_id,
        sample_token=box.sample_token,
        sample_index=box.sample_index,
        annotation_token=box.annotation_token,
        semantic_id=box.semantic_id,
        semantic_name=box.semantic_name,
        center_global=box.center_global,
        size_wlh=box.size_wlh,
        yaw_global=box.yaw_global,
        world_to_obj=np.linalg.inv(obj_to_world),
        obj_to_world=obj_to_world,
        world_to_occ=np.linalg.inv(occ_to_world),
        occ_to_world=occ_to_world,
        occ_path=occ_path,
        track_id_hash=track_id_hash(box.track_id),
    )


def build_object_tracks(
    data: KeyframeTrackData,
    occ_base_path: str,
    occ_frame: str = "ego",
    occ_npz_name: str = "labels.npz",
    eval_mode: str = "train",
    min_track_frames: int = 1,
    max_tracks: Optional[int] = None,
) -> Tuple[ObjectTrack, ...]:
    grouped = group_boxes_by_track(data.dynamic_boxes)
    tracks: List[ObjectTrack] = []
    for track_id, boxes in sorted(grouped.items()):
        if len(boxes) < min_track_frames:
            continue
        observations = tuple(
            make_observation(
                box=box,
                scene_name=data.scene_name,
                occ_base_path=occ_base_path,
                occ_frame=occ_frame,
                occ_npz_name=occ_npz_name,
                eval_mode=eval_mode,
            )
            for box in boxes
        )
        tracks.append(
            ObjectTrack(
                track_id=track_id,
                semantic_id=observations[0].semantic_id,
                semantic_name=observations[0].semantic_name,
                observations=observations,
            )
        )
        if max_tracks is not None and len(tracks) >= max_tracks:
            break
    return tuple(tracks)


def box_world_corners(observation: TrackObservation, padding: float = 0.0) -> np.ndarray:
    extents = observation.local_extents + float(padding)
    signs = np.asarray(
        [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)],
        dtype=np.float64,
    )
    local = signs * extents[None, :]
    return transform_points_np(local, observation.obj_to_world)


def points_inside_observation_box(points_world: np.ndarray, observation: TrackObservation, padding: float = 0.0) -> np.ndarray:
    local = transform_points_np(points_world, observation.world_to_obj)
    return np.all(np.abs(local) <= observation.local_extents[None, :] + float(padding) + 1e-6, axis=1)


def run_geometry_synthetic_checks() -> None:
    obs = TrackObservation(
        track_id="synthetic",
        sample_token="token",
        sample_index=0,
        annotation_token="ann",
        semantic_id=4,
        semantic_name="car",
        center_global=(10.0, 0.0, 0.0),
        size_wlh=(2.0, 4.0, 2.0),
        yaw_global=0.0,
        world_to_obj=np.linalg.inv(make_obj_to_world((10.0, 0.0, 0.0), 0.0)),
        obj_to_world=make_obj_to_world((10.0, 0.0, 0.0), 0.0),
        world_to_occ=np.eye(4, dtype=np.float64),
        occ_to_world=np.eye(4, dtype=np.float64),
        occ_path="synthetic.npz",
        track_id_hash=track_id_hash("synthetic"),
    )
    points = np.asarray([[10.0, 0.0, 0.0], [12.1, 0.0, 0.0], [10.0, 1.1, 0.0]], dtype=np.float64)
    inside = points_inside_observation_box(points, obs)
    if inside.tolist() != [True, False, False]:
        raise AssertionError(f"Yaw 0 box check failed: {inside.tolist()}")

    yaw = np.pi * 0.5
    obj_to_world = make_obj_to_world((0.0, 0.0, 0.0), yaw)
    obs_rot = TrackObservation(
        track_id="synthetic_rot",
        sample_token="token",
        sample_index=0,
        annotation_token="ann",
        semantic_id=4,
        semantic_name="car",
        center_global=(0.0, 0.0, 0.0),
        size_wlh=(2.0, 4.0, 2.0),
        yaw_global=yaw,
        world_to_obj=np.linalg.inv(obj_to_world),
        obj_to_world=obj_to_world,
        world_to_occ=np.eye(4, dtype=np.float64),
        occ_to_world=np.eye(4, dtype=np.float64),
        occ_path="synthetic.npz",
        track_id_hash=track_id_hash("synthetic_rot"),
    )
    points_rot = np.asarray([[0.0, 1.9, 0.0], [1.2, 0.0, 0.0]], dtype=np.float64)
    inside_rot = points_inside_observation_box(points_rot, obs_rot)
    if inside_rot.tolist() != [True, False]:
        raise AssertionError(f"Yaw 90 box check failed: {inside_rot.tolist()}")
