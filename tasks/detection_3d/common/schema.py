"""Versioned sensor/target boundary; no model framework imports."""

from dataclasses import dataclass
from typing import Any, Protocol

FORMAT = "geniedrive-temporal-detection-v1"
CAMERAS = ("CAM_FRONT", "CAM_RIGHT", "CAM_LEFT", "CAM_BACK")
CLASSES = (
    "car", "truck", "construction_vehicle", "bus", "trailer", "barrier",
    "motorcycle", "bicycle", "pedestrian", "traffic_cone",
)


@dataclass(frozen=True)
class SensorFrame:
    frame_id: str
    token: str
    domain: str
    source_scene: str
    split: str
    frame_index: int
    timestamp_us: int
    lidar_path: str
    model_to_global: list
    ego_rotation: list
    ego_translation: list
    cameras: dict


@dataclass(frozen=True)
class Anchor:
    frame_id: str
    phase: int
    sequence_id: str


@dataclass(frozen=True)
class HistoryPolicy:
    """Chronological offsets including current. Only prefix padding is allowed."""

    offsets_us: tuple[int, ...] = (-500_000, -100_000, 0)
    missing: str = "repeat_first"

    def __post_init__(self):
        if (not self.offsets_us or self.offsets_us[-1] != 0
                or tuple(sorted(set(self.offsets_us))) != self.offsets_us
                or any(type(x) is not int or x > 0 for x in self.offsets_us)):
            raise ValueError("Offsets must be unique chronological integer microseconds ending at zero")
        if self.missing not in ("error", "repeat_first"):
            raise ValueError("Unsupported history padding policy")


@dataclass(frozen=True)
class TemporalSample:
    anchor: Anchor
    frames: tuple[SensorFrame, ...]
    valid_history: tuple[bool, ...]
    policy: HistoryPolicy

    @property
    def current(self):
        return self.frames[-1]


@dataclass(frozen=True)
class DetectionTargets:
    frame_id: str
    boxes: list  # geometric-center [x, y, z, length, width, height, yaw], model LiDAR
    names: list
    velocities: list  # m/s, model LiDAR XY; unavailable velocity is zero + false mask
    velocity_valid: list


class DetectionAdapter(Protocol):
    """Model adapters own tensorization/augmentation, never temporal selection."""

    def encode(self, sample: TemporalSample, targets: DetectionTargets | None = None) -> dict[str, Any]: ...


def check_sample(sample: TemporalSample, targets: DetectionTargets | None = None):
    current = sample.current
    if sample.anchor.frame_id != current.frame_id:
        raise ValueError("Anchor/current mismatch")
    if len(sample.frames) != len(sample.policy.offsets_us) or len(sample.valid_history) != len(sample.frames):
        raise ValueError("History shape mismatch")
    for frame, valid, offset in zip(sample.frames, sample.valid_history, sample.policy.offsets_us):
        if ((frame.domain, frame.source_scene, frame.split) != (current.domain, current.source_scene, current.split)
                or frame.timestamp_us > current.timestamp_us):
            raise ValueError("History crosses a scene, split, domain or future boundary")
        if set(frame.cameras) != set(CAMERAS):
            raise ValueError("Adapter requires four project cameras")
        if valid and frame.timestamp_us != current.timestamp_us + offset:
            raise ValueError("Real history does not match the requested physical timestamp")
    if not sample.valid_history[-1]:
        raise ValueError("Current anchor cannot be padding")
    if targets is not None and targets.frame_id != current.frame_id:
        raise ValueError("Only current-anchor labels may enter the model")
