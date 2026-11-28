"""Frozen four-camera planning protocol for opt-in, isolated E2E runs."""
import hashlib
import json
from pathlib import Path

from .image_protocol import LEGACY, image_spec, runtime_protocol, validate_images

PROTOCOL = LEGACY
CAMERAS = ["CAM_FRONT", "CAM_RIGHT", "CAM_LEFT", "CAM_BACK"]
COUNTS = {"gt_train.pkl": 10368, "virtual_train.pkl": 43011,
          "mixed_train.pkl": 53379, "gt_val.pkl": 340, "gt_test.pkl": 578}
ELIGIBLE = {"val": 220, "test": 374}
SPEC = dict(
    id=PROTOCOL, cameras=CAMERAS, source_size=[1280, 704], model_size=[704, 256],
    coordinates="model_x=-native_y; model_y=native_x; z unchanged",
    training_phases=[0, 1, 2, 3, 4], evaluation_phase=0, temporal_dt_seconds=0.5,
    grouping="recording timestamp across vehicles and virtual variants; held-out recording purge",
    prediction_steps=6, future_dt_seconds=0.5, counts=COUNTS, eligible=ELIGIBLE,
    evaluation_world_size=8, evaluation_batch_per_rank=1,
    primary="mean of prefix-L2 at 1/2/3 seconds", l2_unit="metres",
    collision_unit="fraction", incomplete_future="excluded, not zero padded into metrics",
    secondary=["pointwise L2", "prefix/pointwise center and footprint collision"],
    selection="minimum validation mean prefix-L2; ties earlier step; test once",
    test_used_for_selection=False, initialization="model-specific, must be recorded separately",
    mixture="explicit per experiment; do not infer mixture from pooled count",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_infos(directory):
    """Check trusted, locally prepared infos against their existing receipt."""
    import pickle

    import numpy as np

    directory = Path(directory)
    receipt = json.loads((directory / "preparation_receipt.json").read_text())
    if receipt.get("status") != "complete":
        raise ValueError("Unfinished info preparation")
    split = json.loads((directory / "split_contract.json").read_text())
    if split != receipt["source_recording_split"]:
        raise ValueError("Split contract differs from preparation")
    summaries, tokens, scenes = {}, {}, {}
    for name, expected in COUNTS.items():
        path = directory / name
        digest = sha256(path)
        if digest != receipt["files"][name]["sha256"]:
            raise ValueError(f"Changed infos: {name}")
        with path.open("rb") as stream:
            data = pickle.load(stream)
        rows = data["infos"]
        if len(rows) != expected or data["metadata"].get("coordinate_system") != SPEC["coordinates"]:
            raise ValueError(f"Count/coordinate contract mismatch: {name}")
        tokens[name] = {row["token"] for row in rows}
        scenes[name] = {row["source_scene_token"] for row in rows}
        if len(tokens[name]) != expected:
            raise ValueError(f"Duplicate sample tokens: {name}")
        eligible, timestamps = 0, {}
        for row in rows:
            if list(row["cams"]) != CAMERAS:
                raise ValueError(f"Wrong camera order: {name}")
            future = np.asarray(row["gt_ego_fut_trajs"])
            mask = np.asarray(row["gt_ego_fut_masks"])
            if future.shape != (6, 2) or mask.shape != (6,) or not np.isfinite(future).all():
                raise ValueError(f"Invalid planning targets: {name}")
            eligible += int(mask.all())
            timestamps.setdefault(row["scene_token"], []).append(row["timestamp"])
        for values in timestamps.values():
            if len(values) > 1 and not np.allclose(np.diff(sorted(values)), 500000, rtol=0, atol=1):
                raise ValueError(f"Non-2Hz temporal sequence: {name}")
        if name in ("gt_val.pkl", "gt_test.pkl"):
            phase = name[3:-4]
            if eligible != ELIGIBLE[phase]:
                raise ValueError(f"Changed complete-future eligibility: {name}")
        summaries[name] = dict(samples=len(rows), eligible=eligible, sha256=digest)
    if tokens["mixed_train.pkl"] != tokens["gt_train.pkl"] | tokens["virtual_train.pkl"]:
        raise ValueError("Mixed is not exactly the union of the two training domains")
    for name in ("gt_val.pkl", "gt_test.pkl"):
        if tokens[name] & tokens["mixed_train.pkl"] or scenes[name] & scenes["mixed_train.pkl"]:
            raise ValueError("Held-out samples/scenes occur in training")
    if tokens["gt_val.pkl"] & tokens["gt_test.pkl"]:
        raise ValueError("Validation/test overlap")
    if scenes["gt_train.pkl"] != set(split["gt_train_scene_tokens"]):
        raise ValueError("GT training scenes changed")
    if scenes["virtual_train.pkl"] != set(split["virtual_train_scene_tokens"]):
        raise ValueError("Virtual training scenes changed")
    return dict(status="passed", protocol=dict(SPEC, **image_spec(runtime_protocol())), files=summaries,
                split_sha256=sha256(directory / "split_contract.json"))


def validate_config(cfg):
    """Fail closed on data geometry differences; do not change native models."""
    protocol = validate_images(cfg)
    expected = {"val": "gt_val.pkl", "test": "gt_test.pkl"}
    for split in ("train", "val", "test"):
        data = cfg.data[split]
        name = Path(data.ann_file).name
        if name not in (("gt_train.pkl", "mixed_train.pkl") if split == "train" else (expected[split],)):
            raise ValueError(f"Wrong {split} index: {name}")
        if list(data.expected_camera_names) != CAMERAS:
            raise ValueError("Four-camera order mismatch")
        transforms = [item["type"] for item in data.pipeline]
        if split == "train" and transforms.count("CanonicalizeNativeLidarPoints") != 1:
            raise ValueError("Depth targets require exactly one native-to-model rotation")
    return protocol


def choose_validation(candidates):
    """Input contains validation-only (step, mean-prefix-L2) pairs."""
    import math
    if not candidates or any(step <= 0 or not math.isfinite(value) for step, value in candidates):
        raise ValueError("Missing/invalid validation candidates")
    return min(candidates, key=lambda row: (row[1], row[0]))[0]
