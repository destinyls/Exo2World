"""Checked multi-rank evaluation with the legacy serial diffusion RNG stream.

This is an evaluation-only entrypoint around the installed tools/test.py. The
installed model, frozen configs and training entrypoints remain untouched.
"""
import hashlib
import importlib
import json
import os
from pathlib import Path
import runpy
import sys


def validate_partitions(infos: list, parts: list[list[int]]) -> None:
    """Require ordered, complete, scene-atomic shards without padded duplicates."""
    if any(not part for part in parts):
        raise ValueError("Every evaluation rank must have a nonempty shard")
    if [index for part in parts for index in part] != list(range(len(infos))):
        raise ValueError("Rank concatenation must cover every sample exactly once in order")
    owners = {}
    for rank, indices in enumerate(parts):
        for index in indices:
            scene = infos[index]["scene_token"]
            if owners.setdefault(scene, rank) != rank:
                raise ValueError(f"Scene crosses evaluation ranks: {scene}")
        start = indices[0]
        if start and abs(infos[start]["timestamp"] - infos[start - 1]["timestamp"]) <= 4e6:
            raise ValueError("Shard boundary would break the legacy temporal state")


class SerialNoise:
    """Advance identical-shaped draws before a shard, not the expensive model."""

    def __init__(self, draw):
        self.draw = draw
        self.index = None
        self.calls = 0
        self.next_index = None
        self.shape = None
        self.skipped = 0

    def begin(self, index: int) -> None:
        if self.index is not None and self.calls != 1:
            raise RuntimeError("Expected exactly one planning-noise draw per sample")
        if self.next_index is not None and index != self.next_index:
            raise RuntimeError("Evaluation indices are not contiguous")
        self.index, self.calls = index, 0

    def randn(self, shape, **kwargs):
        shape = tuple(shape)
        if self.index is None or self.calls:
            raise RuntimeError("Unexpected planning-noise draw outside one sample")
        if shape != (1, 6, 6, 2):
            raise RuntimeError(f"Unaudited planning-noise shape: {shape}")
        if self.shape is None:
            self.shape = shape
            for _ in range(self.index):
                self.draw(shape, **kwargs)
            self.skipped = self.index
        self.calls += 1
        self.next_index = self.index + 1
        return self.draw(shape, **kwargs)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def install() -> None:
    import torch
    import torch.distributed as dist
    import projects.mmdet3d_plugin.apis.test as api

    head = importlib.import_module(
        "projects.mmdet3d_plugin.models.motion.motion_planning_head_v13")
    original_test = api.custom_multi_gpu_test
    original_collect = api.collect_results_cpu

    def checked_test(model, loader, tmpdir=None, gpu_collect=False):
        if gpu_collect:
            raise ValueError("Only the checked CPU result collector is supported")
        if loader.batch_size != 1 or loader.num_workers != 0:
            raise ValueError("Serial-equivalent evaluation requires batch=1 and workers=0")
        rank, world = dist.get_rank(), dist.get_world_size()
        indices = list(iter(loader.sampler))
        parts = [None] * world
        dist.all_gather_object(parts, indices)
        infos = loader.dataset.data_infos
        validate_partitions(infos, parts)
        audit = Path(os.environ["DD_EVAL_AUDIT_DIR"])
        serial = SerialNoise(torch.randn)

        class TorchProxy:
            def __getattr__(self, name):
                return serial.randn if name == "randn" else getattr(torch, name)

        class IndexedLoader:
            def __getattr__(self, name):
                return getattr(loader, name)

            def __iter__(self):
                count = 0
                for count, data in enumerate(loader, 1):
                    if count > len(indices):
                        raise RuntimeError("Loader produced extra samples")
                    serial.begin(indices[count - 1])
                    yield data
                    if serial.calls != 1:
                        raise RuntimeError("Missing planning-noise draw")
                if count != len(indices):
                    raise RuntimeError("Loader did not finish its shard")

        def checked_collect(results, size, directory=None):
            if len(results) != len(indices):
                raise RuntimeError("Prediction count differs from the assigned shard")
            write_json(audit / f"rank_{rank}.json", dict(
                status="complete", rank=rank, world_size=world, indices=indices,
                sample_tokens=[infos[i]["token"] for i in indices],
                scenes=list(dict.fromkeys(infos[i]["scene_token"] for i in indices)),
                predictions=len(results), noise_draws_skipped=serial.skipped,
                noise_shape=serial.shape,
                final_cuda_rng_sha256=hashlib.sha256(
                    torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()))
            result = original_collect(results, size, directory)
            if rank == 0:
                if len(result) != size:
                    raise RuntimeError("Incomplete merged evaluation results")
                write_json(audit / "collection.json", dict(
                    status="complete", world_size=world, predictions=size,
                    ordered_indices=[i for part in parts for i in part],
                    sample_tokens=[row["token"] for row in infos],
                    rank_counts=[len(part) for part in parts],
                    scene_atomic=True, duplicate_samples=0, missing_samples=0,
                    rng_policy="legacy_serial_stream_prefix_advance_v1"))
            return result

        old_torch = head.torch
        head.torch = TorchProxy()
        api.collect_results_cpu = checked_collect
        try:
            return original_test(model, IndexedLoader(), tmpdir, False)
        finally:
            head.torch = old_torch
            api.collect_results_cpu = original_collect

    api.custom_multi_gpu_test = checked_test


if __name__ == "__main__":
    sys.path.insert(0, "/workspace/code")
    install()
    sys.argv[0] = "/workspace/code/tools/test.py"
    runpy.run_path(sys.argv[0], run_name="__main__")
