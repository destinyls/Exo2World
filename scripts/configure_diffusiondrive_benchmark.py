"""Resolve and freeze experiment configs inside the existing DD environment."""
import argparse
import copy
import hashlib
import json
import os
import platform
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def configure(root, profile="pilot_6000"):
    from mmcv import Config
    from diffusiondrive_formal_protocol import ARMS, NODES, PROFILE, validate_protocol

    if profile not in ("pilot_6000", PROFILE):
        raise ValueError(f"Unknown budget profile: {profile}")
    if (root / "protocol.json").exists():
        raise FileExistsError("Protocol already frozen")
    if profile == PROFILE and (not all(NODES.values()) or len(set(NODES.values())) != len(NODES)):
        raise ValueError("Set distinct DD_NODE_GT and DD_NODE_MIXED before configuring a formal run")
    gt_root = str(Path(os.environ["DD_DATASETS"]) / "gt_vehicle_nuscenes_1280x704")
    preparation = json.loads((root / "infos/preparation_receipt.json").read_text())
    base = Config.fromfile("/workspace/code/projects/configs/diffusiondrive_configs/gt_vehicle_fourcam_6000.py")
    cfg = copy.deepcopy(base)
    cfg.custom_imports["imports"].append("diffusiondrive_benchmark_plugin")
    cfg.load_from = str(root / "assets/sparsedrive_stage1.pth")
    cfg.model.img_backbone.pretrained = str(root / "assets/resnet50-19c8e357.pth")
    cfg.resume_from = None
    cfg.data.samples_per_gpu = 6
    cfg.data.workers_per_gpu = 0
    cfg.runner.max_iters = 6000
    cfg.lr_config.warmup_iters = 500
    cfg.optimizer.lr = 3e-4
    cfg.checkpoint_config = None
    cfg.custom_hooks = [dict(type="FullStateCheckpointHook", priority="NORMAL", interval=500,
                             stop_after=None, checkpoint_iters=(), audit_iters=())]
    for split in ("train", "val", "test"):
        section = cfg.data[split]
        section.data_root = gt_root
        section.ann_file = str(root / f"infos/gt_{split}.pkl")
        section.data_aug_conf.update(H=704, W=1280,
                                     resize_lim=(0.57, 0.63) if split == "train" else (0.60, 0.60))
        section.expected_camera_names = ["CAM_FRONT", "CAM_RIGHT", "CAM_LEFT", "CAM_BACK"]
        for item in section.pipeline:
            if item["type"] == "Collect" and "token" not in item["meta_keys"]:
                item["meta_keys"].append("token")
        if "eval_config" in section:
            section.eval_config.update(data_root=gt_root, ann_file=section.ann_file)
    pipeline = cfg.data.train.pipeline
    points_index = next(i for i, v in enumerate(pipeline) if v["type"] == "LoadPointsFromFile")
    pipeline.insert(points_index + 1, dict(type="CanonicalizeNativeLidarPoints"))
    cfg.eval_config.update(data_root=gt_root, ann_file=str(root / "infos/gt_val.pkl"))
    runs = []
    config_dir = root / "configs"
    config_dir.mkdir()
    arms = ARMS if profile == PROFILE else [
        dict(arm=arm, domain=arm, iterations=6000, validation_every=500)
        for arm in ("gt_only", "gt_virtual")]
    for seed in (0, 1, 2):
        for spec in arms:
            arm = spec["arm"]
            current = copy.deepcopy(cfg)
            current.runner.max_iters = spec["iterations"]
            name = f"{arm}_seed{seed}"
            work = root / "runs" / name
            current.work_dir = str(work)
            current.seed = seed
            current.data.train.ann_file = str(root / "infos" / ("gt_train.pkl" if spec["domain"] == "gt_only" else "mixed_train.pkl"))
            for split in ("train", "val", "test"):
                current.data[split].work_dir = str(work)
            path = config_dir / f"{name}.py"
            current.dump(str(path))
            eval_paths = {}
            for split in ("val", "test"):
                evaluation = copy.deepcopy(current)
                evaluation.data.test.ann_file = str(root / f"infos/gt_{split}.pkl")
                evaluation.eval_config.ann_file = evaluation.data.test.ann_file
                evaluation.data.test.eval_config.ann_file = evaluation.data.test.ann_file
                eval_path = config_dir / f"{name}_{split}.py"
                evaluation.dump(str(eval_path))
                eval_paths[split] = str(eval_path)
            runs.append(dict(name=name, seed=seed, config=str(path), work_dir=str(work),
                             evaluation_configs=eval_paths, **spec))
    protocol = dict(
        status="frozen", scope="four-camera GT Vehicle offline planning, not official nuScenes",
        seeds=[0, 1, 2], iterations=6000, world_size=8, samples_per_rank=6, global_batch=48,
        sampler="GT only or exact 24 GT + 24 Virtual per step, chronological temporal slots",
        equal_compute=True, equal_gt_exposure=False,
        initialization=dict(path=cfg.load_from, sha256=digest(cfg.load_from)),
        coordinate_contract="model_x=-native_y; model_y=native_x; all points/labels/extrinsics rotated",
        preparation_sha256=digest(root / "infos/preparation_receipt.json"),
        counts=preparation["counts"], validation_every=500,
        selection="minimum validation prefix-L2 average; ties earlier iteration; test selected model only",
        generator_holdout_provenance="not independently verified; not an external generalization claim",
        configs={p.name: digest(p) for p in config_dir.glob("*.py")},
        code={p.name: digest(p) for p in (root / "code/scripts").glob("*.py")},
        base_code_sha256={str(p.relative_to("/workspace/code")): digest(p)
                          for folder in ("projects", "tools")
                          for p in (Path("/workspace/code") / folder).rglob("*.py")},
        python_version=platform.python_version(),
        runs=runs)
    if profile == PROFILE:
        protocol.pop("iterations")
        protocol.pop("validation_every")
        protocol.update(profile=PROFILE, node_by_role=NODES, evaluation_world_size=8,
                        equal_compute=False, equal_gt_exposure=False,
                        primary_comparison=["gt_only_40k", "gt_virtual_40k"],
                        validation_candidates_per_run=20, checkpoint_every=500,
                        scheduler="500-step warmup; cosine to each run's own maximum from step zero",
                        independent_initialization=True, old_6000_results_used=False)
        validate_protocol(protocol)
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    return protocol


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=("pilot_6000", "formal_10k_40k"), default="pilot_6000")
    args = parser.parse_args()
    print(json.dumps({"status": configure(args.root, args.profile)["status"]}))
