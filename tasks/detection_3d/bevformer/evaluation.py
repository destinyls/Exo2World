"""Legacy import path; shared metrics are implemented in common.evaluation."""

if not __package__:
    # Preserve `from evaluation import ...` in the legacy standalone scripts.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tasks.detection_3d.common.evaluation import CLASSES, evaluate, global_box

__all__ = ["CLASSES", "evaluate", "global_box"]
