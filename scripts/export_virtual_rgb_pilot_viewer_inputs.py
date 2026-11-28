#!/usr/bin/env python3
"""Materialize only verified pilot preview media for the existing local viewer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "occ_render/data_processing"))
from native_rgb_frames import CAMERAS, sha256, write_json
from virtual_rgb_payload import copy_verified, source_file


def export(work: Path, output: Path, expected_scenes: int = 6) -> dict:
    if output.exists():
        raise FileExistsError("Refusing to replace an existing viewer input bundle")
    plan = json.loads((work / "plan.json").read_text())
    completed = []
    for scene in plan["pilot"]:
        path = work / "scenes" / scene["scene_token"] / "generation_completed.json"
        if path.is_file():
            completed.append((scene, json.loads(path.read_text())))
    if len(completed) != expected_scenes:
        raise ValueError(f"Expected {expected_scenes} completed scenes, found {len(completed)}")
    staging = output.parent / f".{output.name}.staging"
    if staging.exists():
        raise FileExistsError("An interrupted preview staging already exists; retain it for diagnosis")
    staging.mkdir(parents=True)
    for index, (scene, entry) in enumerate(completed):
        destination = staging / f"scene{index:03d}"
        condition = Path(entry["condition_dir"])
        metadata_path = condition / "meta_single_frame_occ_box_prompt.json"
        row = json.loads(metadata_path.read_text())[0]
        if row["frame_tokens"] != entry["frame_tokens"] or row["scene_token"] != scene["scene_token"]:
            raise ValueError("Generated/Condition/source token mismatch")
        expected = {record["path"]: record["sha256"] for record in entry["condition_files"]}
        copy_verified(metadata_path, destination / "conditions" / metadata_path.name, expected[metadata_path.name])
        inputs, outputs = [], []
        for camera in CAMERAS:
            for prefix in ("control_file_path_", "box_control_file_path_"):
                relative = row[prefix + camera]
                if Path(relative).name != relative:
                    raise ValueError("Condition media must be direct file references")
                copy_verified(source_file(condition, relative), destination / "conditions" / relative, expected[relative])
                inputs.append({"path": relative, "sha256": expected[relative]})
            video = Path(entry["videos"][camera])
            relative = f"{camera}.mp4"
            checksum = sha256(video)
            copy_verified(video, destination / "output/sample_000000" / relative, checksum)
            outputs.append({"path": relative, "sha256": checksum})
        write_json(destination / "inference_manifest.json", {
            "metadata_row": row, "metadata_sha256": sha256(metadata_path), "inputs": inputs,
            "num_inference_steps": entry["num_inference_steps"], "prompt_condition": entry["prompt_condition"],
            "checkpoint": entry["checkpoint"], "seed": entry["seed"], "prompt": entry["prompt"],
            "gt_rgb_available": False, "source_split": scene["split"], "constant_pose": scene["constant_pose"],
        })
        write_json(destination / "output_receipt.json", {"outputs": outputs})
        (destination / "exitcode").write_text("0\n")
    receipt = {"scene_count": len(completed), "files": [{"path": path.relative_to(staging).as_posix(),
               "sha256": sha256(path), "bytes": path.stat().st_size} for path in sorted(staging.rglob("*")) if path.is_file()]}
    write_json(staging / "bundle_receipt.json", receipt)
    staging.replace(output)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-scenes", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(export(args.work_root.resolve(), args.output.resolve(), args.expected_scenes), indent=2))


if __name__ == "__main__":
    main()
