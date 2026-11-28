"""Build a NEW MomAD runtime; never edit upstream or an existing experiment."""
import argparse
import ast
import json
import shutil
import sys
from pathlib import Path


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"MomAD source revision changed near {old[:100]!r}")
    return text.replace(old, new, 1)


def adapt_planner(text):
    text = replace_once(text, "from nuscenes.nuscenes import NuScenes",
                        "from momentum import prepare_momentum")
    text = replace_once(text,
        '        self.nusc = NuScenes(version=\'v1.0-trainval\', dataroot="data/nuscenes/", verbose=True)',
        "        self.previous_sequence = []\n        self.previous_timestamp = []\n"
        "        self.next_token_predictor = NextTokenPredictor(embed_dims, 128)")
    start = text.index('        map_instance_feature = map_output["instance_feature"]')
    end = text.index("        # =========== get ego/temporal", start)
    text = text[:start] + (
        "        if map_output is not None or self.num_map != 0 or 'cross_gnn' in self.operation_order:\n"
        "            raise ValueError('Four-camera MomAD requires an explicitly map-free planner')\n\n"
    ) + text[end:]
    start = text.index("        batch_size = plan_query.shape[0]")
    end = text.index("        enhanced_plan_query = plan_query", start)
    text = text[:start] + (
        "        batch_size = plan_query.shape[0]\n"
        "        valid_history = prepare_momentum(self, metas, mask, batch_size, plan_query.device)\n"
    ) + text[end:]
    start = text.index("        last_query_mask = torch.zeros(", text.index("valid_history ="))
    end = text.index("        # refine", start)
    text = text[:start] + (
        "        slots = torch.arange(batch_size, device=plan_query.device)\n"
        "        selected_history = torch.zeros_like(self.last_plan_query)\n"
        "        selected_history[slots, 0, select_currect_idx] = self.last_plan_query[slots, 0, select_last_idx]\n"
        "        use_selected = valid_history & ~ego_mask.to(plan_query.device).bool()\n"
        "        predicted = self.next_token_predictor(self.last_plan_query, self.last_planning_classification, plan_query)\n"
        "        enhanced_plan_query = torch.where(valid_history[:, None, None, None], predicted, plan_query)\n"
        "        enhanced_plan_query = enhanced_plan_query + selected_history * use_selected[:, None, None, None]\n\n"
    ) + text[end:]
    ast.parse(text)
    return text


def build(destination, image_protocol="gt_virtual_fourcam_v1"):
    module = Path(__file__).resolve().parent
    e2e, repo = module.parent, module.parents[2]
    sys.path.insert(0, str(e2e))
    from common.image_protocol import freeze_image_protocol, image_spec, stage_config_helpers
    from common.protocol import sha256
    image_spec(image_protocol)
    if destination.exists():
        raise FileExistsError(destination)
    source = module / "adapted/open_loop"
    ignore = shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "*.so", "build", "work_dirs", "data", "ckpt")
    shutil.copytree(source, destination, ignore=ignore)
    infrastructure = e2e / "diffusiondrive/upstream"
    overlays = ["projects/mmdet3d_plugin/" + name for name in
                ("datasets", "apis", "core", "ops", "models/attention.py")]
    overlays += ["tools/train.py", "tools/test.py"]
    for relative in overlays:
        src, dst = infrastructure / relative, destination / relative
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=ignore)
        else:
            shutil.copy2(src, dst)
    planner = destination / "projects/mmdet3d_plugin/models/motion/motion_planning_head_roboAD.py"
    before = sha256(planner)
    planner.write_text(adapt_planner(planner.read_text()))
    for name in ("diffusiondrive_benchmark_plugin.py", "diffusiondrive_distributed_eval.py"):
        shutil.copy2(repo / "scripts" / name, destination / name)
    # Data recipe is shared, while cfg.model below remains the native MomAD model.
    shutil.copy2(e2e / "sparsedrive/configure.py", destination / "_shared_configure.py")
    shutil.copy2(e2e / "sparsedrive/qualify.py", destination / "_qualification_tools.py")
    for stage in (1, 2):
        name = f"sparsedrive_small_stage{stage}.py"
        shutil.copy2(e2e / "sparsedrive/upstream/projects/configs" / name,
                     destination / "projects/configs" / name)
    for name in ("fit_anchors.py", "smoke_predict.py"):
        shutil.copy2(e2e / "sparsedrive" / name, destination / name)
    shutil.copytree(e2e / "common", destination / "common", ignore=ignore)
    freeze_image_protocol(destination / "common", image_protocol)
    stage_config_helpers(destination, image_protocol)
    for path in module.glob("*.py"):
        if path.name != "build_runtime.py":
            shutil.copy2(path, destination / path.name)
    receipt = dict(model="MomAD four-camera map-free adaptation", upstream_commit="7d2247605364e1aba8d7ba4e99f57d01fc452f8c",
        image_protocol=image_protocol,
        planner_source_sha256=before, infrastructure_overlays=overlays,
        adaptations=["metadata-guided Sparse4DHead without unfinished denoise branch", "no nuScenes singleton", "per-slot scene/phase/time memory reset", "registered next-token predictor",
                     "correct per-slot selected-query indexing", "momentum state included in full-state checkpoint",
                     "no unavailable map supervision", "native unrefined published decoder retained"],
        files={str(p.relative_to(destination)): sha256(p) for p in destination.rglob("*") if p.is_file()})
    (destination / "runtime_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--image-protocol", default="gt_virtual_fourcam_v1",
                        choices=("gt_virtual_fourcam_v1", "gt_virtual_fourcam_native_v2"))
    args = parser.parse_args()
    print(json.dumps({"files": len(build(args.destination, args.image_protocol)["files"])}))
