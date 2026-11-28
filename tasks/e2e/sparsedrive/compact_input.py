"""Avoid a uint8/float32 round trip before the unchanged PIL resize."""
from functools import partial

import mmcv
import numpy as np

import batch_input
import parallel_input

_originals = {}


def _read_uint8(filename: str, color_type: str, to_float32: bool):
    if not to_float32:
        raise ValueError("Compact input requires the qualified float32 output pipeline")
    image = mmcv.imread(filename, color_type)
    if image.dtype != np.uint8:
        raise ValueError("Compact input accepts only native uint8 source images")
    return image


def _resize(self, results: dict) -> dict:
    if results.get("aug_config") is None:
        raise ValueError("Compact input requires the qualified resize before photometric processing")
    return parallel_input._resize_images(self, results)


def _normalize(self, results: dict) -> dict:
    results["img"] = list(parallel_input._pool.map(
        partial(mmcv.imnormalize, mean=self.mean, std=self.std, to_rgb=self.to_rgb), results["img"]))
    results["img_norm_cfg"] = dict(mean=self.mean, std=self.std, to_rgb=self.to_rgb)
    return results


def install(enabled: bool) -> None:
    """Enable only after camera and synchronous batch input are installed."""
    from projects.mmdet3d_plugin.datasets.pipelines.augment import ResizeCropFlipImage
    from projects.mmdet3d_plugin.datasets.pipelines.transform import NormalizeMultiviewImage
    if not _originals:
        _originals.update(read=parallel_input._read_image, normalize=NormalizeMultiviewImage.__call__)
    if enabled and (parallel_input._threads != 8 or batch_input._threads != 4):
        raise ValueError("Compact input requires the qualified camera8/batch4 configuration")
    parallel_input._read_image = _read_uint8 if enabled else _originals["read"]
    NormalizeMultiviewImage.__call__ = _normalize if enabled else _originals["normalize"]
    if enabled:
        ResizeCropFlipImage.__call__ = _resize
    else:
        ResizeCropFlipImage.__call__ = (parallel_input._resize_images if parallel_input._threads
                                       else parallel_input._originals["resize"])
