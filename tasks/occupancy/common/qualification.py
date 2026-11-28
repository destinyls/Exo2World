"""Fixed, bounded eight-rank qualification protocol, not a training sampler."""

import hashlib
import json

WORLD_SIZE = 8
VAL_INDICES = tuple(40 + 81 * i for i in range(16))


def train_sample(step, rank):
    if step not in range(1, 5) or rank not in range(WORLD_SIZE):
        raise ValueError("Qualification requires steps 1..4 and ranks 0..7")
    return ("gt" if (rank + step) % 2 == 0 else "virtual", 40 + 81 * (step - 1) + rank)


def contract(model, code_hash, data):
    return dict(version=1, model=model, code_sha256=code_hash, data=data, world_size=WORLD_SIZE,
                seed=0, optimizer="AdamW", lr=1e-5, weight_decay=.01, clip_norm=35.,
                scheduler="constant", initialization="random", global_batch=8,
                sampling="fixed qualification coverage: four GT and four Virtual per update",
                sample_plan=[[train_sample(s, r) for r in range(WORLD_SIZE)] for s in range(1, 5)],
                val_indices=VAL_INDICES, start_step=0, save_step=2, final_step=4,
                ddp_static_graph=True, ddp_broadcast_buffers=True)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def state_digest(value):
    """Exact recursive tensor/RNG/state digest, independent of device placement."""
    import numpy as np
    import torch
    digest = hashlib.sha256()

    def visit(item):
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            digest.update(f"tensor:{tensor.dtype}:{list(tensor.shape)}".encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(f"array:{item.dtype}:{item.shape}".encode())
            digest.update(item.tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict")
            for key in sorted(item, key=repr):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(f"{type(item).__name__}:{len(item)}".encode())
            for part in item:
                visit(part)
        else:
            digest.update(f"{type(item).__name__}:{item!r};".encode())
    visit(value)
    return digest.hexdigest()


def check_checkpoint(manifest, expected_contract):
    if (manifest.get("status") != "complete" or manifest.get("world_size") != WORLD_SIZE
            or manifest.get("step") != 2 or manifest.get("contract_sha256") != expected_contract
            or {r.get("rank") for r in manifest.get("ranks", [])} != set(range(WORLD_SIZE))
            or len(manifest["ranks"]) != WORLD_SIZE
            or any(r.get("bytes", 0) <= 0 for r in manifest["ranks"])):
        raise ValueError("Incomplete or incompatible eight-rank checkpoint")


def merge_metrics(expected_ids, shards):
    import numpy as np

    from .metrics import OccupancyMetrics
    metric = OccupancyMetrics(expected_ids)
    if len(shards) != WORLD_SIZE or {s["rank"] for s in shards} != set(range(WORLD_SIZE)):
        raise ValueError("Missing or repeated evaluation rank")
    indices = []
    for shard in shards:
        ids = shard["frame_ids"]
        if (len(ids) != len(set(ids)) or metric.seen.intersection(ids)
                or not set(ids) <= metric.expected or len(ids) != len(shard["indices"])):
            raise ValueError("Duplicate, unexpected or inconsistent evaluation identities")
        matrix = np.asarray(shard["confusion_matrix"], dtype=np.int64)
        if matrix.shape != metric.matrix.shape or (matrix < 0).any() or int(matrix.sum()) != shard["valid_voxels"]:
            raise ValueError("Invalid rank confusion matrix")
        metric.seen.update(ids)
        metric.matrix += matrix
        metric.valid_voxels += shard["valid_voxels"]
        indices.extend(shard["indices"])
    if sorted(indices) != sorted(VAL_INDICES):
        raise ValueError("Missing or repeated evaluation index")
    return metric.result()
