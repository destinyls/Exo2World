"""Bounded eight-rank MomAD qualification, never a formal training campaign."""
import argparse
import copy
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

from _qualification_tools import check_bundle, command, write
from common.protocol import ELIGIBLE, sha256, validate_infos
from configure import make_config
from e2e_image_protocol import image_spec, runtime_protocol


def qualify(args):
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 8:
        raise RuntimeError("Qualification requires an exclusively allocated eight-device runtime")
    output = args.root / "qualification" / args.attempt
    output.mkdir(parents=True, exist_ok=False)
    write(output / "input_contract.json", validate_infos(args.infos))
    write(output / "environment.json", dict(torch=torch.__version__, hip=torch.version.hip,
        python=sys.version, devices=[torch.cuda.get_device_name(i) for i in range(8)],
        runtime_manifest_sha256=sha256(args.runtime / "runtime_manifest.json")))
    for arm, filename in (("gt_only", "gt_train.pkl"), ("gt_virtual", "mixed_train.pkl")):
        # Existing train-only priors may be reused only with verified data and file identities.
        source = args.priors / arm
        receipt = json.loads((source / "receipt.json").read_text())
        if receipt["input_sha256"] != sha256(args.infos / filename):
            raise ValueError("Anchor training split differs from the common contract")
        for name, digest in receipt["files"].items():
            if sha256(source / name) != digest:
                raise ValueError("Anchor content differs from its provenance")
        target = args.root / "anchors" / arm
        if target.exists():
            for name in receipt["files"]:
                if sha256(target / name) != receipt["files"][name]:
                    raise ValueError("Existing qualification priors differ")
        else:
            shutil.copytree(source, target)
        previous = None
        for stage in (1, 2):
            cfg = make_config(args.runtime, args.root, args.infos, args.datasets,
                              arm, stage, 8, args.backbone, previous)
            work = output / arm / f"stage{stage}"
            work.mkdir(parents=True)
            cfg.work_dir = str(work)
            for split in ("train", "val", "test"):
                cfg.data[split].work_dir = str(work)
            cfg.log_config.interval = 1
            cfg.custom_hooks[-1].update(interval=100, stop_after=2, checkpoint_iters=[2, 4], audit_iters=[1, 2, 3, 4])
            initial = work / "initial.py"
            cfg.dump(str(initial))
            prefix = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=8", "--master_port=29931"]
            common = ["--launcher", "pytorch", "--deterministic", "--no-validate", "--seed", "0", "--work-dir", str(work)]
            command(output, args.runtime, f"{arm}_stage{stage}_initial", prefix + ["tools/train.py", str(initial)] + common)
            check_bundle(work / "full_iter_000002", 8, 2)
            cfg.resume_from = str(work / "full_iter_000002/manifest.json")
            cfg.custom_hooks[-1]["stop_after"] = 4
            resumed = work / "resumed.py"
            cfg.dump(str(resumed))
            command(output, args.runtime, f"{arm}_stage{stage}_resume", prefix + ["tools/train.py", str(resumed)] + common)
            check_bundle(work / "full_iter_000004", 8, 4)
            for rank in range(8):
                restored = json.loads((work / f"resume_rank_{rank}.json").read_text())
                if restored["status"] != "restored" or restored["resumed_at_iter"] != 2:
                    raise ValueError("Missing full-state restoration evidence")
                record = json.loads((work / f"audit_000003_rank_{rank}.json").read_text())
                if record["image_shape"] != [8 if stage == 1 else 6, 4, 3, *image_spec(runtime_protocol())["model_size"][::-1]]:
                    raise ValueError("Wrong real tensor geometry")
                if stage == 2 and "head.motion_plan_head" not in record["temporal_modules"]:
                    raise ValueError("MomAD memory missing from full state")
            previous = work / "full_iter_000004/model.pth"
        evaluation = output / arm / "validation"
        evaluation.mkdir()
        cfg.data.test = copy.deepcopy(cfg.data.val)
        cfg.data.test.work_dir = str(evaluation)
        cfg.resume_from = None
        eval_config = evaluation / "config.py"
        cfg.dump(str(eval_config))
        env = dict(os.environ, E2E_EVAL_AUDIT_DIR=str(evaluation / "rank_audit"),
                   DD_PLANNING_METRICS_FILE=str(evaluation / "planning_metrics.json"))
        command(output, args.runtime, f"{arm}_validation", prefix + ["evaluate.py", str(eval_config), str(previous),
                "--launcher", "pytorch", "--eval", "bbox", "--seed", "0", "--deterministic"], env)
        metrics = json.loads((evaluation / "planning_metrics.json").read_text())
        if metrics["status"] != "complete" or metrics["predictions"] != 340 or metrics["eligible_samples"] != ELIGIBLE["val"]:
            raise ValueError("Common validation coverage failed")
        collection = json.loads((evaluation / "rank_audit/collection.json").read_text())
        if collection["world_size"] != 8 or collection["missing_samples"] or collection["duplicate_samples"]:
            raise ValueError("Distributed evaluation coverage failed")
        write(output / arm / "receipt.json", dict(status="passed", stages=[1, 2], updates_per_stage=4,
              world_size=8, resumed_at=2, validation_samples=340, eligible_samples=220,
              formal_training_started=False, scope="interface qualification, not model quality"))
    write(output / "receipt.json", dict(status="passed", model="MomAD", arms=["gt_only", "gt_virtual"],
          protocol=runtime_protocol(), formal_training_started=False, test_used=False))
    write(output / "status.json", dict(status="complete"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "runtime", "infos", "datasets", "backbone", "priors"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    try:
        qualify(args)
    except Exception as error:
        write(args.root / "qualification" / args.attempt / "failure.json",
              dict(error=str(error), traceback=traceback.format_exc()))
        raise
