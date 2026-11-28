#!/usr/bin/env python3
"""Score, gate, and promote one candidate from generated multi-camera videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from occ_render.data_processing.inference_quality import (
        QualityConfig,
        evaluate_candidates,
        postprocess_selected_videos,
        promote_selected_videos,
        write_quality_report,
        write_surround_video,
    )
except ModuleNotFoundError:
    from inference_quality import (  # type: ignore[no-redef]
        QualityConfig,
        evaluate_candidates,
        postprocess_selected_videos,
        promote_selected_videos,
        write_quality_report,
        write_surround_video,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select the strongest training-free inference candidate.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--promote-dir", type=Path, default=None)
    parser.add_argument("--expected-frames", type=int, default=81)
    parser.add_argument("--expected-fps", type=float, default=10.0)
    parser.add_argument("--analysis-width", type=int, default=320)
    parser.add_argument("--temporal-stride", type=int, default=1)
    parser.add_argument("--postprocess-selected", action="store_true")
    parser.add_argument("--postprocess-dir", type=Path, default=None)
    return parser.parse_args()


def _video_map(raw: Any, label: str, base_dir: Path) -> dict[str, Path] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be an object")
    resolved: dict[str, Path] = {}
    for camera, value in raw.items():
        path = Path(str(value))
        resolved[str(camera)] = (path if path.is_absolute() else base_dir / path).resolve()
    return resolved


def main() -> None:
    args = parse_args()
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    base_dir = args.manifest.resolve().parent
    camera_names = tuple(str(name) for name in payload.get("camera_names", ()))
    if not camera_names or len(camera_names) != len(set(camera_names)):
        raise ValueError("manifest.camera_names must contain unique camera names")
    raw_candidates = payload.get("candidates")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError("manifest.candidates must be a non-empty list")
    candidates: dict[str, dict[str, Path]] = {}
    candidate_configs: dict[str, dict[str, Any]] = {}
    for raw in raw_candidates:
        if not isinstance(raw, dict):
            raise ValueError("Every candidate must be an object")
        name = str(raw.get("name", ""))
        videos = _video_map(raw.get("videos"), f"candidate {name}.videos", base_dir)
        if videos is None:
            raise ValueError(f"candidate {name}.videos is required")
        if name in candidates:
            raise ValueError(f"Duplicate candidate name: {name}")
        candidates[name] = videos
        candidate_configs[name] = dict(raw.get("config") or {})

    report = evaluate_candidates(
        candidates=candidates,
        camera_names=camera_names,
        config=QualityConfig(
            expected_frames=args.expected_frames,
            expected_fps=args.expected_fps,
            analysis_width=args.analysis_width,
            temporal_stride=args.temporal_stride,
        ),
        condition_videos=_video_map(payload.get("condition_videos"), "condition_videos", base_dir),
        box_videos=_video_map(payload.get("box_videos"), "box_videos", base_dir),
        reference_videos=_video_map(payload.get("reference_videos"), "reference_videos", base_dir),
        candidate_configs=candidate_configs,
    )
    selected = str(report["selected_candidate"])
    final_videos = candidates[selected]
    selected_variant = "raw"
    if args.postprocess_selected:
        postprocess_dir = args.postprocess_dir or args.report.parent / "quality_postprocessed" / selected
        postprocessed_videos, receipts = postprocess_selected_videos(
            candidates[selected],
            postprocess_dir,
            camera_names,
        )
        comparison = evaluate_candidates(
            candidates={"raw": candidates[selected], "postprocessed": postprocessed_videos},
            camera_names=camera_names,
            config=QualityConfig(
                expected_frames=args.expected_frames,
                expected_fps=args.expected_fps,
                analysis_width=args.analysis_width,
                temporal_stride=args.temporal_stride,
            ),
            condition_videos=_video_map(payload.get("condition_videos"), "condition_videos", base_dir),
            box_videos=_video_map(payload.get("box_videos"), "box_videos", base_dir),
            reference_videos=_video_map(payload.get("reference_videos"), "reference_videos", base_dir),
        )
        selected_variant = str(comparison["selected_candidate"])
        if selected_variant == "postprocessed":
            final_videos = postprocessed_videos
        report["postprocess"] = {
            "selected_variant": selected_variant,
            "receipts": receipts,
            "comparison": comparison,
        }
    if args.promote_dir is not None:
        promote_selected_videos(final_videos, args.promote_dir, camera_names)
        report["promoted_surround"] = write_surround_video(
            final_videos,
            camera_names,
            args.promote_dir / "generation_surround.mp4",
            columns=min(4, len(camera_names)),
        )
    write_quality_report(args.report, report)
    print(
        json.dumps(
            {
                "selected_candidate": report["selected_candidate"],
                "selected_variant": selected_variant,
                "report": str(args.report),
            }
        )
    )


if __name__ == "__main__":
    main()
