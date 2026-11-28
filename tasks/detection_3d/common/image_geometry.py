"""Explicit detector image geometry, shared by sensors and model configuration."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ImageGeometry:
    name: str = "scaled"

    def __post_init__(self):
        if self.name not in {"scaled", "original"}:
            raise ValueError("Unknown detector image geometry")

    @property
    def source_wh(self) -> tuple[int, int]:
        return (1280, 704)

    @property
    def resize_wh(self) -> tuple[int, int]:
        return self.source_wh if self.name == "original" else (800, 440)

    @property
    def pad_wh(self) -> tuple[int, int]:
        return self.source_wh if self.name == "original" else (800, 448)

    @property
    def affine(self) -> np.ndarray:
        return np.diag([self.resize_wh[0] / self.source_wh[0],
                        self.resize_wh[1] / self.source_wh[1], 1.0])

    def contract(self) -> dict:
        return dict(name=self.name, source_wh=list(self.source_wh), resize_wh=list(self.resize_wh),
                    padded_wh=list(self.pad_wh), affine=self.affine.tolist(),
                    crop=False, padding="bottom/right only")
