"""Model-independent, label-isolated temporal detection data."""

from .schema import DetectionAdapter, DetectionTargets, HistoryPolicy, TemporalSample
from .temporal import TemporalIndex

__all__ = ["DetectionAdapter", "DetectionTargets", "HistoryPolicy", "TemporalSample", "TemporalIndex"]
