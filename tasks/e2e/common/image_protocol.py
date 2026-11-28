"""Versioned image geometry, independent of model/framework imports.

Runtime builders freeze image_protocol.json beside this module. Missing files
retain the historical recipe; native-resolution runs must opt in explicitly.
"""
import json
import shutil
from pathlib import Path

LEGACY = "gt_virtual_fourcam_v1"
NATIVE = "gt_virtual_fourcam_native_v2"
PROTOCOLS = (LEGACY, NATIVE)
SOURCE_WH = (1280, 704)


def image_spec(protocol: str) -> dict:
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown image protocol: {protocol}")
    return dict(id=protocol, source_size=list(SOURCE_WH),
                model_size=list(SOURCE_WH if protocol == NATIVE else (704, 256)),
                geometry="identity" if protocol == NATIVE else "resize_bottom_crop")


def runtime_protocol() -> str:
    path = Path(__file__).with_name("image_protocol.json")
    if not path.exists():
        return LEGACY
    stored = json.loads(path.read_text())
    if stored != image_spec(stored.get("id")):
        raise ValueError("Runtime image protocol was modified or is incomplete")
    return stored["id"]


def freeze_image_protocol(directory: Path, protocol: str) -> None:
    with (directory / "image_protocol.json").open("x") as stream:
        json.dump(image_spec(protocol), stream, indent=2)
        stream.write("\n")


def stage_config_helpers(destination: Path, protocol: str) -> None:
    """Copy framework-free configuration helpers into an isolated MMCV runtime."""
    image_spec(protocol)
    shutil.copy2(Path(__file__), destination / "e2e_image_protocol.py")
    shutil.copy2(Path(__file__).with_name("image_contract_hook.py"), destination / "image_contract_hook.py")
    freeze_image_protocol(destination, protocol)


def configure_images(cfg, protocol: str) -> None:
    """Keep v1 unchanged; make v2 train/val/test geometry exactly identity."""
    spec = image_spec(protocol)
    cfg.e2e_image_protocol = protocol
    cfg.e2e_model_image_wh = spec["model_size"]
    if protocol == NATIVE:
        identity = dict(H=704, W=1280, final_dim=(704, 1280), resize_lim=(1., 1.),
                        bot_pct_lim=(0., 0.), rot_lim=(0., 0.), rand_flip=False)
        if "data_aug_conf" in cfg:
            cfg.data_aug_conf.update(identity)
        for split in ("train", "val", "test"):
            cfg.data[split].data_aug_conf.update(identity)
        imports = cfg.custom_imports["imports"]
        if "image_contract_hook" not in imports:
            imports.append("image_contract_hook")
        # Leave the model-specific hook first and checkpoint hook last.
        cfg.custom_hooks.insert(1, dict(type="ImageProtocolContractHook", priority="VERY_HIGH",
                                       protocol=protocol, parent=cfg.load_from))
    validate_images(cfg)


def validate_images(cfg) -> str:
    protocol = cfg.get("e2e_image_protocol", LEGACY)
    expected = tuple(reversed(image_spec(protocol)["model_size"]))
    for split in ("train", "val", "test"):
        aug = cfg.data[split].data_aug_conf
        if (aug["W"], aug["H"]) != SOURCE_WH or tuple(aug["final_dim"]) != expected:
            raise ValueError(f"Wrong image geometry for {protocol}: {split}")
        if protocol == NATIVE and (
                tuple(aug["resize_lim"]) != (1., 1.) or tuple(aug["bot_pct_lim"]) != (0., 0.)
                or tuple(aug["rot_lim"]) != (0., 0.) or aug["rand_flip"]):
            raise ValueError("Native image protocol forbids scaling, cropping, rotation and flipping")
    return protocol


def require_checkpoint_protocol(meta: dict, protocol: str) -> None:
    if meta.get("e2e_image_protocol") != protocol:
        raise ValueError("Checkpoint image protocol differs; do not resume or transfer legacy weights implicitly")


def check_model_images(image, protocol: str) -> None:
    if isinstance(image, (list, tuple)) and image:
        for value in image:
            check_model_images(value, protocol)
        return
    expected = tuple(reversed(image_spec(protocol)["model_size"]))
    if image is None or not hasattr(image, "shape") or tuple(image.shape[-2:]) != expected:
        raise ValueError("Actual model tensor does not match the frozen image protocol")


def install_evaluation_contract(config_path: str) -> None:
    """Validate the checkpoint already loaded by tools/test.py, without loading twice."""
    from mmcv import Config, runner

    cfg = Config.fromfile(config_path)
    protocol = cfg.get("e2e_image_protocol", LEGACY)
    if protocol != runtime_protocol():
        raise ValueError("Evaluation config and runtime image protocols differ")
    if protocol != NATIVE:
        return
    validate_images(cfg)
    original = runner.load_checkpoint

    def load_checked(model, *args, **kwargs):
        checkpoint = original(model, *args, **kwargs)
        require_checkpoint_protocol(checkpoint.get("meta", {}), protocol)
        model.register_forward_pre_hook(
            lambda module, inputs, named: check_model_images(named.get("img"), protocol),
            with_kwargs=True)
        return checkpoint

    runner.load_checkpoint = load_checked
