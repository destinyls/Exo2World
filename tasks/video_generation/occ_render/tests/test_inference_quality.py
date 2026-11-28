from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

DATA_PROCESSING = Path(__file__).resolve().parents[1] / "data_processing"
sys.path.insert(0, str(DATA_PROCESSING))

from inference_quality import (  # noqa: E402
    CandidateConfig,
    QualityConfig,
    evaluate_candidates,
    load_candidate_plan,
    promote_selected_videos,
    score_camera_video,
    stabilize_video,
    write_surround_video,
)


class InferenceQualityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.frames = 8
        self.fps = 10.0
        self.size = (96, 64)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_video(self, name: str, mode: str) -> Path:
        path = self.root / f"{name}.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), self.fps, self.size)
        if not writer.isOpened():
            self.skipTest("OpenCV MJPG writer is unavailable")
        for frame_index in range(self.frames):
            frame = np.full((self.size[1], self.size[0], 3), 45, dtype=np.uint8)
            if mode == "blank":
                frame.fill(0)
            else:
                x0 = 10 + frame_index * 2
                cv2.rectangle(frame, (x0, 20), (x0 + 20, 44), (220, 220, 220), -1)
                if mode == "flicker" and frame_index % 2:
                    frame = np.clip(frame.astype(np.int16) + 70, 0, 255).astype(np.uint8)
                if mode == "condition":
                    frame.fill(0)
                    cv2.rectangle(frame, (x0, 20), (x0 + 20, 44), (255, 255, 255), 2)
            writer.write(frame)
        writer.release()
        self.assertGreater(path.stat().st_size, 0)
        return path

    def test_plan_validation_and_defaults(self) -> None:
        plan = self.root / "plan.json"
        plan.write_text(
            json.dumps(
                {
                    "candidates": [
                        {"name": "baseline"},
                        {"name": "alternate", "seed": 44, "guidance_scale": 4.5},
                    ]
                }
            ),
            encoding="utf-8",
        )
        defaults = CandidateConfig("single", 43, 5.0, 5.0, 50)

        candidates = load_candidate_plan(str(plan), defaults)

        self.assertEqual(["baseline", "alternate"], [candidate.name for candidate in candidates])
        self.assertEqual(43, candidates[0].seed)
        self.assertEqual(44, candidates[1].seed)
        self.assertEqual(50, candidates[1].num_inference_steps)

    def test_selects_stable_candidate_and_gates_blank_video(self) -> None:
        stable = self._write_video("stable", "stable")
        flicker = self._write_video("flicker", "flicker")
        blank = self._write_video("blank", "blank")
        condition = self._write_video("condition", "condition")
        candidates = {
            "stable": {"CAM_FRONT": stable},
            "flicker": {"CAM_FRONT": flicker},
            "blank": {"CAM_FRONT": blank},
        }

        report = evaluate_candidates(
            candidates=candidates,
            camera_names=("CAM_FRONT",),
            config=QualityConfig(expected_frames=self.frames, expected_fps=self.fps, analysis_width=96),
            condition_videos={"CAM_FRONT": condition},
        )

        self.assertEqual("stable", report["selected_candidate"])
        reports = {candidate["name"]: candidate for candidate in report["candidates"]}
        self.assertTrue(reports["stable"]["valid"])
        self.assertGreater(reports["stable"]["score"], reports["flicker"]["score"])
        self.assertFalse(reports["blank"]["valid"])
        self.assertIn("blank_fraction", reports["blank"]["gate_failures"])

    def test_promotes_selected_videos(self) -> None:
        source = self._write_video("stable", "stable")
        output = self.root / "promoted"

        promoted = promote_selected_videos({"CAM_FRONT": source}, output, ("CAM_FRONT",))

        self.assertEqual(output / "CAM_FRONT.mp4", promoted["CAM_FRONT"])
        self.assertEqual(source.read_bytes(), promoted["CAM_FRONT"].read_bytes())

    def test_postprocessing_reduces_global_flicker_and_writes_surround(self) -> None:
        flicker = self._write_video("flicker", "flicker")
        stable = self._write_video("stable", "stable")
        postprocessed = self.root / "postprocessed.mp4"
        config = QualityConfig(expected_frames=self.frames, expected_fps=self.fps, analysis_width=96)

        receipt = stabilize_video(flicker, postprocessed)
        raw_report = score_camera_video(flicker, config)
        post_report = score_camera_video(postprocessed, config)
        surround = self.root / "surround.mp4"
        surround_receipt = write_surround_video(
            {"CAM_FRONT": postprocessed, "CAM_BACK": stable},
            ("CAM_FRONT", "CAM_BACK"),
            surround,
            columns=2,
        )

        self.assertEqual(self.frames, receipt["frames"])
        self.assertLess(post_report["temporal_residual"], raw_report["temporal_residual"])
        self.assertEqual(self.frames, surround_receipt["frames"])
        self.assertGreater(surround.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
