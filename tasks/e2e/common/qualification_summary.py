"""Convert completed native qualification receipts into the formal input schema."""
import argparse
import json
from pathlib import Path

from .protocol import sha256


def read(path):
    return json.loads(path.read_text())


def summarize(root, runtime):
    root, runtime = Path(root), Path(runtime)
    status = read(root / "status.json")
    manifest_path = runtime / "runtime_manifest.json"
    manifest = read(manifest_path)
    if (status.get("status") != "passed" or status.get("world_size") != 8
            or status.get("runtime_sha256") != sha256(manifest_path)
            or not status.get("full_validation_tested") or not status.get("checkpoint_recovery_tested")
            or status.get("image_protocol") != manifest["image_protocol"]
            or status.get("arms") != ["gt_only", "gt_virtual"]):
        raise ValueError("Completed qualification must match this runtime")
    arms = {}
    for arm in ("gt_only", "gt_virtual"):
        base = root / arm
        for phase in ("train", "resume", "val"):
            if read(root / f"{arm}_{phase}.exit.json")["returncode"] != 0:
                raise ValueError("Unsuccessful qualification subprocess")
        for phase, step in (("train", 2), ("resume", 4)):
            checkpoint = base / phase / f"full_iter_{step:06d}"
            receipt = read(checkpoint / "manifest.json")
            contract = receipt["contract"]
            if (receipt["status"] != "complete" or receipt["step"] != step
                    or contract["arm"] != arm or contract["world_size"] != 8
                    or contract["runtime_sha256"] != status["runtime_sha256"]
                    or contract["protocol"] != status["image_protocol"]):
                raise ValueError("Checkpoint qualification contract differs")
            for name in ["model.pth", *[f"rank_{rank}.pth" for rank in range(8)]]:
                path = checkpoint / name
                if not path.is_file() or path.stat().st_size <= 0 or path.stat().st_size != receipt["files"][name]:
                    raise ValueError("Incomplete checkpoint files")
        for rank in range(8):
            restored = read(base / "resume" / f"resume_rank_{rank}.json")
            if (restored["status"] != "restored" or restored["step"] != 2
                    or not restored["rng_restored"] or restored["optimizer_states"] <= 0):
                raise ValueError("Missing rank recovery evidence")
        metric = read(base / "val/planning_metrics.json")
        audit = base / "val/rank_audit"
        collection = read(audit / "collection.json")
        if (metric["status"] != "complete" or metric["predictions"] != 340
                or metric["eligible_samples"] != 220 or metric["test_used"] is not False
                or metric["protocol"] != status["image_protocol"]
                or collection["status"] != "complete" or collection["world_size"] != 8
                or collection["missing_samples"] or collection["duplicate_samples"]):
            raise ValueError("Incomplete validation")
        pairs = []
        for rank in range(8):
            row = read(audit / f"rank_{rank}.json")
            if row["status"] != "complete" or row["rank"] != rank or row["world_size"] != 8:
                raise ValueError("Missing evaluation rank")
            if len(row["indices"]) != len(row["sample_tokens"]):
                raise ValueError("Rank token coverage differs")
            pairs.extend(zip(row["indices"], row["sample_tokens"]))
        pairs.sort()
        if ([i for i, _ in pairs] != list(range(340)) or len({t for _, t in pairs}) != 340
                or collection["indices"] != [i for i, _ in pairs]
                or collection["sample_tokens"] != [t for _, t in pairs]):
            raise ValueError("Merged evaluation coverage differs")
        arms[arm] = dict(restored_ranks=8, complete_rank_coverage=True,
                         validation_predictions=340, validation_eligible=220)
    return dict(models={manifest["model"].replace("_", "-"): dict(
        status="passed", upstream_commit=manifest["upstream_commit"], arms=arms,
        runtime_sha256=status["runtime_sha256"], qualification_root=str(root),
        scope="Bounded native train/resume/validation, not formal accuracy or acceleration")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root, args.runtime)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
