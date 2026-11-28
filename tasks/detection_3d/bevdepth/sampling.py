"""Legacy import path; shared sampling is implemented in common.sampling."""

if not __package__:
    # Legacy scripts import `sampling` from this directory, outside a package.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tasks.detection_3d.common.sampling import (
    SAMPLING_POLICIES,
    CycleSampler,
    phase_indices,
)

__all__ = ["SAMPLING_POLICIES", "CycleSampler", "phase_indices"]
