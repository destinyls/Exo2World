"""Validated configuration for new campaigns; no deployment-specific defaults."""

from pathlib import Path

from tasks.detection_3d.common.source_identity import MODELS

SCHEMA = "detection-campaign-v2"
FIELDS = {
    "schema", "root", "qualification_root", "model_order", "enabled_arms", "nodes",
    "model_budgets", "seed", "workers", "infos", "pretrained", "qualifications", "image",
    "read_only_mounts", "shared_output_filesystem", "container_suffix", "sampling_policy",
    "image_input", "retention",
}
REQUIRED = FIELDS - {"shared_output_filesystem", "retention", "sampling_policy"}


def validate(config: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    require(config.get("schema") == SCHEMA, "Unsupported campaign schema")
    require(not (set(config) - FIELDS), f"Unknown campaign fields: {set(config) - FIELDS}")
    require(not (REQUIRED - set(config)), f"Missing campaign fields: {REQUIRED - set(config)}")
    models, arms = tuple(config["model_order"]), tuple(config["enabled_arms"])
    require(bool(models) and len(set(models)) == len(models) and set(models) <= set(MODELS), "Invalid model order")
    require(arms in (("gt_only",), ("gt_virtual",), ("gt_only", "gt_virtual")), "Invalid enabled arms")
    require(set(config["nodes"]) == set(arms), "Nodes must match enabled arms exactly")
    require(len({n["ip"] for n in config["nodes"].values()}) == len(arms), "Use distinct nodes for enabled arms")
    require(config["seed"] == 0 and config["workers"] == 2, "Keep qualified workers/seed")
    require(set(config["model_budgets"]) == set(models)
            and all(type(v) is int and v in (100000, 200000) for v in config["model_budgets"].values()),
            "Each model needs an explicit 100K or 200K budget")
    require(set(config["qualifications"]) == set(models), "Each model needs its own qualification")
    require(config.get("sampling_policy", "balanced") in ("balanced", "dataset_proportional"), "Invalid sampling policy")
    require(config["image_input"] in ("scaled", "original"), "Invalid image input")
    require(config.get("retention", "keep_all") == "keep_all", "New campaigns preserve all results and checkpoints")
    require(bool(config["image"]), "An explicit qualified container image is required")
    suffix = config["container_suffix"]
    require(isinstance(suffix, str) and bool(suffix) and all(c.isalnum() or c in "_.-" for c in suffix),
            "Invalid container suffix")
    paths = [config[k] for k in ("root", "qualification_root", "infos", "pretrained")]
    paths += list(config["qualifications"].values())
    for node in config["nodes"].values():
        require(set(node) == {"ip", "hostname", "output_root"} and bool(node["hostname"]), "Invalid node fields")
        paths.append(node["output_root"])
    for mount in config["read_only_mounts"]:
        require(isinstance(mount, (list, tuple)) and len(mount) == 2, "Invalid read-only mount")
        paths.extend(mount)
    require(all(isinstance(p, str) and Path(p).is_absolute() and ".." not in Path(p).parts for p in paths),
            "Deployment paths must be explicit absolute paths")
    for node in config["nodes"].values():
        output = Path(node["output_root"]).resolve()
        for source in (Path(config["infos"]).resolve(), Path(config["pretrained"]).resolve().parent):
            require(output != source and output not in source.parents and source not in output.parents,
                    "Output roots must be separate from data and weights")
    return models, arms
