"""Parallelize deterministic camera work without advancing the data sampler.

Every call joins all camera futures before returning. Random augmentation and
sample ordering remain on the training thread; full-state workers=0 semantics
are unchanged. The pinned implementation is reused for geometry and depth.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import mmcv
import numpy as np

_pool = None
_originals = {}
_threads = None


def _read_image(filename: str, color_type: str, to_float32: bool):
    image = mmcv.imread(filename, color_type)
    return image.astype(np.float32) if to_float32 else image


def _load_images(self, results: dict) -> dict:
    images = list(_pool.map(partial(_read_image, color_type=self.color_type,
                                   to_float32=self.to_float32), results["img_filename"]))
    if not images or any(image.shape != images[0].shape for image in images):
        raise ValueError("Camera image shapes differ")
    shape = (*images[0].shape, len(images))
    results.update(filename=results["img_filename"], img=images, img_shape=shape,
                   ori_shape=shape, pad_shape=shape, scale_factor=1.0)
    channels = 1 if len(shape) < 3 else shape[2]
    results["img_norm_cfg"] = dict(mean=np.zeros(channels, dtype=np.float32),
                                   std=np.ones(channels, dtype=np.float32), to_rgb=False)
    return results


def _resize_one(transform, augmentation: dict, image):
    image, matrix = transform._img_transform(np.uint8(image), augmentation)
    return np.array(image).astype(np.float32), matrix


def _resize_images(self, results: dict) -> dict:
    augmentation = results.get("aug_config")
    if augmentation is None:
        return results
    outputs = list(_pool.map(partial(_resize_one, self, augmentation), results["img"]))
    for index, (_, matrix) in enumerate(outputs):
        results["lidar2img"][index] = matrix @ results["lidar2img"][index]
        if "cam_intrinsic" in results:
            results["cam_intrinsic"][index][:3, :3] *= augmentation["resize"]
    results["img"] = [image for image, _ in outputs]
    results["img_shape"] = [image.shape[:2] for image, _ in outputs]
    return results


def _depth_one(transform, points, item):
    matrix, shape = item
    data = dict(points=points, lidar2img=[matrix], img_shape=[shape])
    return _originals["depth"](transform, data)["gt_depth"]


def _depth_maps(self, results: dict) -> dict:
    outputs = list(_pool.map(partial(_depth_one, self, results["points"]),
                            zip(results["lidar2img"], results["img_shape"])))
    results["gt_depth"] = [np.concatenate([item[level] for item in outputs], axis=0)
                           for level in range(len(self.downsample))]
    return results


def install(threads: int = 4) -> None:
    """Enable only these pure-camera substitutions in the current process."""
    global _pool, _threads
    if threads not in (0, 2, 4, 8):
        raise ValueError("Expected 0, 2, 4 or 8 camera threads")
    from projects.mmdet3d_plugin.datasets.pipelines.loading import LoadMultiViewImageFromFiles
    from projects.mmdet3d_plugin.datasets.pipelines.augment import ResizeCropFlipImage
    from projects.mmdet3d_plugin.datasets.pipelines.transform import MultiScaleDepthMapGenerator
    classes = {"load": LoadMultiViewImageFromFiles, "resize": ResizeCropFlipImage,
               "depth": MultiScaleDepthMapGenerator}
    replacements = {"load": _load_images, "resize": _resize_images, "depth": _depth_maps}
    if not _originals:
        _originals.update({name: cls.__call__ for name, cls in classes.items()})
    if _threads == threads:
        return
    if _pool is not None:
        _pool.shutdown(wait=True)
    _pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="camera-input") if threads else None
    for name, cls in classes.items():
        cls.__call__ = replacements[name] if threads else _originals[name]
    _threads = threads
