"""Join-bounded preparation of the current batch, with serial RNG planning.

The pinned photometric implementation draws randomness independently of pixels.
Running it on tiny dummy images advances the main NumPy stream exactly as normal;
each worker then replays that implementation using its own captured RandomState.
No sampler advance, model execution or next-batch prefetch occurs in a worker.
"""
from concurrent.futures import ThreadPoolExecutor
from types import FunctionType

import mmcv
import numpy as np

_pool = None
_threads = 0
_pipeline = (
    "LoadMultiViewImageFromFiles", "LoadPointsFromFile", "CanonicalizeNativeLidarPoints",
    "ResizeCropFlipImage", "MultiScaleDepthMapGenerator", "BBoxRotation",
    "PhotoMetricDistortionMultiViewImage", "NormalizeMultiviewImage",
    "CircleObjectRangeFilter", "InstanceNameFilter", "NuScenesSparse4DAdaptor", "Collect",
)


def check_pipeline(dataset) -> None:
    names = tuple(type(transform).__name__ for transform in dataset.pipeline.transforms)
    if names != _pipeline:
        raise ValueError(f"Unqualified batch input pipeline: {names}")
    for transform in dataset.pipeline.transforms:
        if type(transform).__name__ == "LoadPointsFromFile":
            if transform.file_client_args != {"backend": "disk"}:
                raise ValueError("Batch input requires the qualified read-only disk backend")
            if transform.file_client is None:
                transform.file_client = mmcv.FileClient(**transform.file_client_args)
    photo = dataset.pipeline.transforms[6].__call__.__func__
    if photo.__globals__.get("random") is not np.random:
        raise ValueError("Unqualified photometric random generator")


def _same_state(left, right) -> bool:
    return (left[0] == right[0] and np.array_equal(left[1], right[1])
            and left[2:] == right[2:])


def _prepare_sample(dataset, item):
    index = item["idx"] if isinstance(item, dict) else item
    augmentation = item["aug_config"] if isinstance(item, dict) else dataset.get_augmentation()
    data = dataset.get_data_info(index)
    data["aug_config"] = augmentation
    photo = dataset.pipeline.transforms[6]
    before = np.random.get_state()
    photo(dict(img=[np.zeros((1, 1, 3), dtype=np.float32) for _ in data["img_filename"]]))
    return data, before, np.random.get_state()


def _execute_sample(transforms, prepared):
    data, before, expected = prepared
    local_random = np.random.RandomState(0)
    local_random.set_state(before)
    photo = transforms[6].__call__.__func__
    isolated_photo = FunctionType(photo.__code__, dict(photo.__globals__, random=local_random),
                                  photo.__name__, photo.__defaults__, photo.__closure__)
    for index, transform in enumerate(transforms):
        data = isolated_photo(transform, data) if index == 6 else transform(data)
    if not _same_state(local_random.get_state(), expected):
        raise RuntimeError("Photometric draws depend on image content; batch input is not equivalent")
    return data


def get_items(dataset, indices):
    if _threads == 0 or dataset.test_mode:
        return [dataset[index] for index in indices]
    check_pipeline(dataset)
    prepared = [_prepare_sample(dataset, index) for index in indices]
    # This boundary is synchronous: checkpoints never need an in-flight batch.
    return list(_pool.map(lambda item: _execute_sample(dataset.pipeline.transforms, item), prepared))


def install(threads: int) -> None:
    global _pool, _threads
    if threads not in (0, 2, 4):
        raise ValueError("Expected 0, 2 or 4 synchronous batch threads")
    from projects.mmdet3d_plugin.datasets.nuscenes_3d_dataset import NuScenes3DDataset
    if _pool is not None and _threads != threads:
        _pool.shutdown(wait=True)
        _pool = None
    if threads and _pool is None:
        _pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="batch-input")
    _threads = threads
    NuScenes3DDataset.__getitems__ = get_items
