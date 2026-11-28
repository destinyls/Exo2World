#!/usr/bin/env python3
"""Run real reduced-size Wan training, full-state resume and four-camera inference."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path


def train_updates(text):
    rows = []
    for match in re.finditer(r"\[TRAIN_STEP\]\s+step=(\d+)\s+([^\r\n]+)", text):
        fields = dict(re.findall(r"(\w+)=([^\s]+)", match.group(2)))
        loss = float(fields["global_avg_loss"])
        if not math.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        rows.append(dict(step=int(match.group(1)), loss=loss,
                         prompt_empty_ratio=float(fields["prompt_empty_ratio"])))
    return rows


def check_lora_update(first, second):
    from safetensors import safe_open

    with safe_open(str(first / "lora.safetensors"), framework="pt", device="cpu") as a, \
         safe_open(str(second / "lora.safetensors"), framework="pt", device="cpu") as b:
        keys = sorted(a.keys())[:32]
        deltas = {key: float((b.get_tensor(key).float() - a.get_tensor(key).float()).abs().max())
                  for key in keys}
    if not deltas or not all(math.isfinite(v) for v in deltas.values()) or not any(deltas.values()):
        raise RuntimeError("Resumed step did not produce a finite LoRA parameter update")
    return dict(tensors_checked=len(deltas), max_abs_change=max(deltas.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--conditions", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-non-native-condition-input", action="store_true")
    args = parser.parse_args()
    for name in ("base_model", "conditions", "meta", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    rows = json.loads(args.meta.read_text())
    if not isinstance(rows, list) or not rows or not str(rows[0].get("text", "")).strip():
        raise ValueError("Supply real four-camera condition metadata with a nonempty prompt")
    # Training metadata can contain paths relative to the condition root.
    meta = args.output / "sample.json"
    meta.write_text(json.dumps(rows[:1], indent=2) + "\n")
    report = dict(status="running", task="video", qualification_only=True,
                  model="Wan2.2-Fun-5B-Control with real adapters; not a tiny substitute",
                  frames=5, resolution=[448, 256], views=4, denoise_steps=2,
                  full_81frame_1280x704_training=False, visual_quality_validation=False,
                  prompt_condition=True, seed=43, commands=[])
    receipt = args.output / "smoke_receipt.json"
    env = os.environ.copy()
    for name in list(env):
        if name.startswith(("STAGE1_", "STAGE2_", "RESUME_")) or name in ("TRANSFORMER_PATH", "LORA_PATH"):
            env.pop(name)
    env.update(PATH=str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", ""),
        PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
        MODEL_NAME=str(args.base_model), DATASET_NAME=str(args.conditions),
        DATASET_META_NAME=str(meta), OUTPUT_DIR=str(args.output / "training"),
        NUM_PROCESSES="1", USE_DEEPSPEED="0", DATALOADER_NUM_WORKERS="0",
        DATALOADER_PREFETCH_FACTOR="0", DATALOADER_PIN_MEMORY="0",
        FIX_SAMPLE_HEIGHT="256", FIX_SAMPLE_WIDTH="448", STAGE1_VIDEO_SAMPLE_N_FRAMES="5",
        STAGE1_VIDEO_SAMPLE_STRIDE="1", STAGE1_GRADIENT_ACCUMULATION_STEPS="1",
        STAGE1_CHECKPOINTING_STEPS="1", CHECKPOINTS_TOTAL_LIMIT="2", MAX_TRAIN_SAMPLES="1",
        TRAIN_SAMPLE_INDICES="0", LR_SCHEDULER="constant", LR_WARMUP_STEPS="0",
        TEXT_DROP_RATIO="0", DISABLE_PROMPT_CONDITION="0", SEED="43",
        NCCL_IB_DISABLE="1", RESUME_MODEL_ONLY="0", RESUME_REBASE_LR_SCHEDULER="0")

    def save():
        receipt.write_text(json.dumps(report, indent=2) + "\n")

    def run(command, label):
        report["commands"].append(dict(label=label, argv=command))
        save()
        with (args.output / f"{label}.log").open("w") as log:
            subprocess.run(command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    try:
        train = ["bash", "scripts/wan2.2_fun/train_occ_box_two_stage.sh", "stage1"]
        env["STAGE1_MAX_TRAIN_STEPS"] = "1"
        run(train, "train")
        first = args.output / "training/checkpoint-1"
        for relative in ("optimizer.bin", "scheduler.bin", "sampler_pos_start.pkl", "transformer/config.json"):
            if not (first / relative).is_file() or (first / relative).stat().st_size == 0:
                raise RuntimeError(f"Missing full-state checkpoint component: {relative}")
        env["RESUME_FROM_CHECKPOINT"] = str(first)
        env["STAGE1_MAX_TRAIN_STEPS"] = "2"
        run(train, "resume")
        initial = train_updates((args.output / "train.log").read_text())
        resumed = train_updates((args.output / "resume.log").read_text())
        if [r["step"] for r in initial] != [1] or [r["step"] for r in resumed] != [2]:
            raise RuntimeError("Resumed optimizer update 2 was not observed")
        if any(r["prompt_empty_ratio"] != 0 for r in initial + resumed):
            raise RuntimeError("The smoke unexpectedly dropped its prompt")
        report["updates"] = initial + resumed
        checkpoint = args.output / "training/checkpoint-2"
        report["resumed_lora_update"] = check_lora_update(first, checkpoint)
        inference = [sys.executable, "examples/wan2.2_fun/predict_wan22_fun_control_occ_box.py",
            "--base_model_path", str(args.base_model), "--checkpoint_path", str(checkpoint),
            "--condition_dir", str(args.conditions), "--meta_path", str(meta),
            "--save_path", str(args.output / "inference"), "--video_length", "5",
            "--height", "256", "--width", "448", "--num_inference_steps", "2", "--seed", "43",
            "--gpu_memory_mode", "model_cpu_offload", "--require_non_empty_prompt"]
        if args.allow_non_native_condition_input:
            inference.append("--allow_non_native_condition_input")
        run(inference, "inference")
        import cv2

        videos = []
        for path in sorted((args.output / "inference").rglob("*.mp4")):
            cap = cv2.VideoCapture(str(path))
            n = 0
            shape = None
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                n += 1
                shape = list(frame.shape[:2])
            cap.release()
            videos.append(dict(path=str(path.relative_to(args.output)), decoded_frames=n, shape=shape))
        if sum(v["decoded_frames"] == 5 and v["shape"] == [256, 448] for v in videos) < 4:
            raise RuntimeError("Four per-camera five-frame RGB outputs were not decoded")
        report.update(status="passed", full_state_resume=True, optimizer_updates=2, videos=videos)
        save()
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        raise


if __name__ == "__main__":
    main()
