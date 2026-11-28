"""Explicit ego-frame occupancy targets; source datasets are never rewritten."""

from dataclasses import asdict, dataclass

import numpy as np

CLASSES = ("free", "barrier", "bicycle", "bus", "car", "construction_vehicle",
           "motorcycle", "pedestrian", "traffic_cone", "trailer", "truck",
           "driveable_surface", "other_flat", "sidewalk", "terrain", "manmade",
           "vegetation")
IGNORE = 255


@dataclass(frozen=True)
class GridSpec:
    """XYZ arrays in native ego axes, X forward, Y left, Z up, metres."""

    lower: tuple[float, float, float] = (-40.0, -40.0, -4.0)
    shape: tuple[int, int, int] = (200, 200, 16)
    voxel_size: float = 0.4

    def __post_init__(self):
        if (len(self.lower) != 3 or len(self.shape) != 3 or
                not np.isfinite(self.lower).all() or
                not np.isfinite(self.voxel_size) or self.voxel_size <= 0 or
                any(type(x) is not int or x <= 0 for x in self.shape)):
            raise ValueError("Invalid occupancy grid")

    @property
    def upper(self):
        return tuple(a + n * self.voxel_size for a, n in zip(self.lower, self.shape))

    @property
    def pc_range(self):
        return list(self.lower + self.upper)

    def contract(self):
        return dict(**asdict(self), upper=self.upper, axes="ego: forward X, left Y, up Z",
                    order="XYZ", classes=list(CLASSES), free=0, ignore=IGNORE,
                    aggregation="occupied majority; ties lower ID; free only if all source voxels free",
                    metric_mask="derived label validity; no supplied sensor visibility masks")


def validate_native_metadata(meta):
    expected = dict(axis_order="xyz", semantics_key="semantics", free_label=17,
                    grid_shape=[1280, 1280, 128], origin=[-64., -64., -6.],
                    voxel_size=[0.1, 0.1, 0.1])
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Native OCC metadata mismatch: {key}: {meta.get(key)!r}")
    if meta.get("occ_frame") not in {"vehicle", "virtual_ego"}:
        raise ValueError("Unsupported occupancy coordinate frame")


def aggregate_native(semantics, grid=GridSpec(), *, origin=(-64., -64., -6.), voxel=0.1):
    """Aligned block reduction keeps thin occupied surfaces; unknown is not free.

    Labels 1..16 stay unchanged, native free 17 becomes 0, unknown 0/255 becomes
    255. A derived free voxel requires every contributing fine voxel to be free.
    No camera frustum or line-of-sight mask is fabricated.
    """
    semantics = np.asarray(semantics)
    if semantics.ndim != 3 or not np.issubdtype(semantics.dtype, np.integer):
        raise ValueError("Expected integer XYZ semantics")
    factor = grid.voxel_size / voxel
    start = (np.asarray(grid.lower) - origin) / voxel
    if not np.allclose(start, np.rint(start)) or not np.isclose(factor, round(factor)) or factor < 1:
        raise ValueError("Target grid must align to integer source blocks")
    factor = int(round(factor))
    start = np.rint(start).astype(int)
    extent = np.array(grid.shape) * factor
    if np.any(start < 0) or np.any(start + extent > semantics.shape):
        raise ValueError("Target grid outside source extent")
    crop = semantics[tuple(slice(int(a), int(a + b)) for a, b in zip(start, extent))]
    nx, ny, nz = grid.shape
    blocks = crop.reshape(nx, factor, ny, factor, nz, factor)
    # One contiguous block histogram replaces sixteen strided full-volume scans.
    blocks = blocks.transpose(0, 2, 4, 1, 3, 5).reshape(-1, factor ** 3)
    result = np.full(len(blocks), IGNORE, dtype=np.uint8)
    for begin in range(0, len(blocks), 8192):
        chunk = blocks[begin:begin + 8192]
        if ((chunk < 0) | ((chunk > 17) & (chunk != IGNORE))).any():
            raise ValueError("Unmapped native labels")
        ids = chunk.astype(np.intp)
        ids[ids == IGNORE] = 0
        ids += np.arange(len(chunk))[:, None] * 18
        counts = np.bincount(ids.ravel(), minlength=len(chunk) * 18).reshape(-1, 18)
        occupied = counts[:, 1:17]
        winner = occupied.argmax(axis=1) + 1
        present = occupied.max(axis=1) > 0
        output = result[begin:begin + len(chunk)]
        output[counts[:, 17] == factor ** 3] = 0
        output[present] = winner[present]
    return result.reshape(grid.shape)


def sparse_target(labels):
    """Native SurroundOcc sparse target, including explicit free/ignored voxels."""
    xyz = np.indices(labels.shape).reshape(3, -1).T
    return np.column_stack((xyz, labels.reshape(-1))).astype(np.int64)
