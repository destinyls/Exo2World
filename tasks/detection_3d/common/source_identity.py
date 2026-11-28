"""Versioned, model-scoped source inventory, independent of accelerator imports."""

import hashlib
from pathlib import Path

SCHEMA = "detection-source-v2"
MODELS = ("bevdepth", "bevformer", "polarformer", "sparsebev", "streampetr", "bevdet4d", "bevformer_v2",
          "bevheight_plus", "bevheight")
SUFFIXES = {".py", ".cpp", ".cc", ".c", ".cu", ".h", ".hpp", ".cuh", ".sh", ".json", ".yaml", ".yml", ".toml"}
IGNORED = {".git", "__pycache__", "build", ".pytest_cache", "work_dirs"}
OPTIONAL_COMMON = {"sparsebev_repair.py", "bevdepth_decode_repair.py", "continuation.py", "efficiency.py"}
NATIVE_COMMON = {"models.py", "model_runtime.py", "upstream_runtime.py", "multiview_inputs.py"}
FEATURES = {
    "sparsebev_lr_v1": ("sparsebev", ("sparsebev/repair.py", "migrations/sparsebev_lr_v1.py")),
    "bevdepth_decode_v1": ("bevdepth", ("bevdepth/decode_repair.py", "migrations/bevdepth_decode_v1.py")),
    "polarformer_grouped_v1": ("polarformer", ("common/efficiency.py",)),
    "polarformer_budget_v1": ("polarformer", ("migrations/polarformer_budget_v1.py",)),
}


def source_files(model: str, *, root: Path | None = None, features=()) -> list[Path]:
    """Include native implementations/configs/framework, not another detector's repair."""
    if model not in MODELS:
        raise ValueError(f"Unknown detector: {model}")
    root = (root or Path(__file__).resolve().parents[1]).resolve()
    native = model not in ("bevdepth", "bevformer")
    paths = set((root / "common").glob("*.py"))
    paths = {p for p in paths if p.name not in OPTIONAL_COMMON
             and (native or p.name not in NATIVE_COMMON)}
    names = []
    if model == "bevdepth":
        names += [f"bevdepth/{name}.py" for name in ("model", "geometry", "targets", "temporal_adapter")]
    elif model == "bevformer":
        names += ["bevformer/bootstrap.py", "bevformer/temporal_adapter.py", "bevformer/data.py"]
    elif model == "bevformer_v2":
        names += ["bevformer/bootstrap.py"]
    elif model in ("bevheight_plus", "bevheight"):
        names += [f"{model}/{name}.py" for name in ("runtime", "model")]
        names += ["bevheight_plus/geometry.py", "bevheight_plus/inputs.py", "bevheight_plus/training.py",
                  "bevheight_plus/qualification.py", "bevheight_plus/workflow.py", "bevheight_plus/efficiency.py",
                  "common/efficiency.py"]
        if model == "bevheight_plus":
            names += ["bevheight_plus/native.py", "bevheight_plus/losses.py"]
        else:
            names += ["bevheight/efficiency.py"]
    for feature in features:
        if feature not in FEATURES or FEATURES[feature][0] != model:
            raise ValueError(f"Unsupported source feature for {model}: {feature}")
        names.extend(FEATURES[feature][1])
    module = "bevformer" if model == "bevformer_v2" else model
    trees = [f"{module}/upstream"]
    # BEVDet carries its own framework; other environments use the vendored legacy tree.
    if model not in ("bevdet4d", "bevheight_plus"):
        trees.append("bevformer/mmdetection3d")
    for name in names:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.add(path)
    for name in trees:
        tree = root / name
        files = {p for p in tree.rglob("*") if p.is_file() and p.suffix in SUFFIXES
                 and not IGNORED.intersection(p.relative_to(tree).parts)}
        if not files:
            raise FileNotFoundError(f"Empty or missing source tree: {tree}")
        paths.update(files)
    # Include package initializers which may execute before any selected module.
    for path in tuple(paths):
        parent = path.parent
        while parent.is_relative_to(root):
            init = parent / "__init__.py"
            if init.is_file():
                paths.add(init)
            parent = parent.parent
    if any(not p.resolve().is_relative_to(root) for p in paths):
        raise ValueError("Source inventory contains an external symlink")
    return sorted(paths)


def code_hashes(model: str, *, root: Path | None = None, features=()) -> dict[str, str]:
    root = (root or Path(__file__).resolve().parents[1]).resolve()
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source_files(model, root=root, features=features)}


def verify_source_identity(comparison: dict, *, root: Path | None = None) -> None:
    """Compare the entire inventory, catching added/deleted files as well as edits."""
    if comparison.get("source_identity_schema") != SCHEMA:
        raise ValueError("Legacy/incomplete source identity; a new qualification is required")
    expected = code_hashes(comparison["model"], root=root, features=comparison.get("source_features", ()))
    if comparison.get("code_sha256") != expected:
        raise ValueError("Source differs from qualification (file set or content changed)")


def verify_runtime_sources(model: str, modules: dict, *, root: Path | None = None) -> dict[str, str]:
    """Reject an installed copy shadowing the sources whose hashes were recorded."""
    if model not in MODELS:
        raise ValueError(f"Unknown detector: {model}")
    root = (root or Path(__file__).resolve().parents[1]).resolve()
    native = root / ("bevformer" if model == "bevformer_v2" else model) / "upstream"
    framework = native if model == "bevdet4d" else root / "bevformer/mmdetection3d"
    prefix = "bevdepth" if model == "bevdepth" else "models" if model == "sparsebev" else "projects"
    expected = {"mmdet3d": framework, prefix: native}
    if model == "bevdet4d":
        expected = {"mmdet3d": framework}
    elif model == "bevheight_plus":
        expected = {"mmdet3d": native / "nuscense_bevheight_plus"}
    elif model == "bevheight":
        expected = {"mmdet3d": framework, "models": native, "layers": native, "ops": native}
    verified = {}
    for name, module in modules.items():
        top = name.partition(".")[0]
        if top not in expected or not getattr(module, "__file__", None):
            continue
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(expected[top].resolve()):
            raise ValueError(f"Runtime source is outside the fingerprinted tree: {name}")
        verified[name] = path.relative_to(root).as_posix()
    if not all(any(name == top or name.startswith(top + ".") for name in verified) for top in expected):
        raise ValueError("Native detector/framework sources were not loaded")
    return verified
