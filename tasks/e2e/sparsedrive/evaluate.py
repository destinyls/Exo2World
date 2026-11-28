"""Scene-atomic multi-rank evaluation for the native, non-diffusion planner."""
import os
from pathlib import Path
import runpy
import sys

from diffusiondrive_distributed_eval import validate_partitions, write_json


def install():
    import torch.distributed as dist
    import projects.mmdet3d_plugin.apis.test as api

    original_test, original_collect = api.custom_multi_gpu_test, api.collect_results_cpu

    def checked_test(model, loader, tmpdir=None, gpu_collect=False):
        if gpu_collect or loader.batch_size != 1 or loader.num_workers != 0:
            raise ValueError("Evaluation requires batch=1, workers=0 and checked CPU collection")
        rank, world = dist.get_rank(), dist.get_world_size()
        indices = list(iter(loader.sampler))
        parts = [None] * world
        dist.all_gather_object(parts, indices)
        infos = loader.dataset.data_infos
        validate_partitions(infos, parts)
        audit = Path(os.environ["SPARSEDRIVE_EVAL_AUDIT_DIR"])

        def collect(results, size, directory=None):
            if len(results) != len(indices):
                raise ValueError("Incomplete evaluation rank")
            write_json(audit / f"rank_{rank}.json", dict(status="complete", rank=rank, world_size=world,
                indices=indices, predictions=len(results), sample_tokens=[infos[i]["token"] for i in indices]))
            merged = original_collect(results, size, directory)
            if rank == 0:
                if len(merged) != len(infos):
                    raise ValueError("Incomplete merged evaluation")
                write_json(audit / "collection.json", dict(status="complete", world_size=world,
                    predictions=size, ordered_indices=[i for part in parts for i in part],
                    sample_tokens=[row["token"] for row in infos], rank_counts=[len(part) for part in parts],
                    missing_samples=0, duplicate_samples=0, scene_atomic=True,
                    rng_policy="native SparseDrive; no diffusion noise injection"))
            return merged

        api.collect_results_cpu = collect
        try:
            return original_test(model, loader, tmpdir, False)
        finally:
            api.collect_results_cpu = original_collect

    api.custom_multi_gpu_test = checked_test


if __name__ == "__main__":
    install()
    sys.argv[0] = str(Path(__file__).resolve().parent / "tools/test.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
