"""Materialize a fresh runtime; frozen upstream checkouts remain unchanged."""
import argparse
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

if __package__:
    from .image_protocol import LEGACY, PROTOCOLS, freeze_image_protocol, image_spec
    from .source_provenance import upstream_identity
else:
    from image_protocol import LEGACY, PROTOCOLS, freeze_image_protocol, image_spec
    from source_provenance import upstream_identity

MODELS = ("ssr", "law", "bev_planner", "genad", "gaussianad")


def build(model, destination, image_protocol=LEGACY):
    image_spec(image_protocol)
    e2e = Path(__file__).resolve().parents[1]
    source = e2e / model / "upstream"
    if model not in MODELS or destination.exists():
        raise ValueError("Select a known model and a new runtime directory")
    identity = upstream_identity(source)
    ignore = shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "*.so", "work_dirs", "data", "ckpts", "resources", "assets", "*.png", "*.jpg", "*.gif", "closed-loop")
    shutil.copytree(source, destination, ignore=ignore)
    shutil.copytree(e2e / "common", destination / "e2e_common", ignore=ignore)
    freeze_image_protocol(destination / "e2e_common", image_protocol)
    for path in (e2e / model).glob("*.py"):
        shutil.copy2(path, destination / path.name)
    if model in ("bev_planner", "genad", "gaussianad"):
        shutil.copy2(e2e / "common/single_stage_formal.py", destination / "formal.py")
        shutil.copy2(e2e / "common/single_stage_protocol.py", destination / "formal_protocol.py")
    # Preserve metric formulas; only relocate the two local imports.
    metric = e2e / "diffusiondrive/upstream/projects/mmdet3d_plugin/datasets/evaluation/planning/planning_eval.py"
    shutil.copy2(metric, destination / "frozen_planning_eval.py")
    shutil.copy2(e2e / "diffusiondrive/upstream/projects/mmdet3d_plugin/datasets/utils.py", destination / "frozen_box_utils.py")
    shutil.copy2(e2e / "diffusiondrive/upstream/projects/mmdet3d_plugin/core/box3d.py", destination / "frozen_box3d.py")
    paths = [("frozen_planning_eval.py", "from projects.mmdet3d_plugin.datasets.utils import box3d_to_corners", "from frozen_box_utils import box3d_to_corners"),
             ("frozen_box_utils.py", "from projects.mmdet3d_plugin.core.box3d import *", "from frozen_box3d import *")]
    if model == 'gaussianad':
        paths += [
            ('frozen_planning_eval.py', 'from mmcv.utils import print_log',
             'from mmengine.logging import print_log'),
            ('frozen_planning_eval.py', 'from mmdet.datasets import build_dataset, build_dataloader\n', ''),
            ('frozen_planning_eval.py', 'def planning_eval(results, eval_config, logger):\n',
             'def planning_eval(results, eval_config, logger):\n    from mmdet.datasets import build_dataset, build_dataloader\n'),
        ]
    for name, old, new in paths:
        path = destination / name
        text = path.read_text()
        if text.count(old) != 1:
            raise ValueError("Frozen metric import changed")
        path.write_text(text.replace(old, new))
    if model == "genad":
        spec = importlib.util.spec_from_file_location("genad_map_free", e2e / model / "map_free.py")
        patch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(patch)
        base = destination / "projects/mmdet3d_plugin/GenAD"
        for name, operation in (("GenAD_head.py", patch.transform_head), ("GenAD_transformer.py", patch.transform_transformer)):
            path = base / name
            path.write_text(operation(path.read_text()))
    if model == "gaussianad":
        shutil.copy2(e2e.parent / 'occupancy_prediction/gaussianformer/sparse.py', destination / 'sparse_features.py')
        spec = importlib.util.spec_from_file_location("gaussianad_map_free", e2e / model / "map_free.py")
        patch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(patch)
        for name, operation in (("model/planner/planner.py", patch.transform_planner),
                                ("loss/plan_loss.py", patch.transform_loss),
                                ("model/head/gaussian_head.py", patch.transform_head),
                                ("model/encoder/temporal_encoder/gaussian_temporal_encoder.py", patch.transform_temporal),
                                ("model/encoder/gaussian_encoder/spconv3d_module.py", patch.transform_sparse),
                                ("model/backbones_3d/spconv_backbone_voxelnext.py", patch.transform_bev_coalesce),
                                ("model/utils/spconv_utils.py", patch.transform_spconv_version),
                                ("model/utils/common_utils.py", patch.transform_shared_memory),
                                ("model/dense_heads/voxelnext_head.py", patch.transform_detection_targets),
                                ("model/detectors/voxelnext.py", patch.transform_voxelization),
                                ("loss/utils/lovasz_softmax.py", patch.transform_lovasz)):
            path = destination / name
            path.write_text(operation(path.read_text()))
    manifest = dict(model=model, **identity,
        qualification_only=True, formal_training_started=False, image_protocol=image_protocol,
        variant="map-free" if model in {"genad", "gaussianad"} else "four-camera",
        frozen_metric_source_sha256=hashlib.sha256(metric.read_bytes()).hexdigest(),
        files={str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in destination.rglob("*") if p.is_file()})
    (destination / "runtime_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--image-protocol", choices=PROTOCOLS, default=LEGACY)
    args = parser.parse_args()
    print(json.dumps({"files": len(build(args.model, args.destination, args.image_protocol)["files"])}))
