"""Checked native-planner collection; DiffusionDrive keeps its RNG adapter."""
import os
import runpy
import sys
from pathlib import Path


def install_native(model_name):
    import projects.mmdet3d_plugin.apis.test as api
    import torch.distributed as dist
    from diffusiondrive_distributed_eval import validate_partitions, write_json

    original_test, original_collect = api.custom_multi_gpu_test, api.collect_results_cpu

    def checked_test(model, loader, tmpdir=None, gpu_collect=False):
        if gpu_collect or loader.batch_size != 1 or loader.num_workers != 0:
            raise ValueError("Evaluation requires batch=1, workers=0 and checked CPU collection")
        rank, world = dist.get_rank(), dist.get_world_size()
        if world != 8:
            raise ValueError("The common benchmark uses eight evaluation ranks")
        indices = list(iter(loader.sampler))
        parts = [None] * world
        dist.all_gather_object(parts, indices)
        infos = loader.dataset.data_infos
        validate_partitions(infos, parts)
        audit = Path(os.environ["E2E_EVAL_AUDIT_DIR"])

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
                    model=model_name, rng_policy="native planner; no diffusion noise injection"))
            return merged

        api.collect_results_cpu = collect
        try:
            return original_test(model, loader, tmpdir, False)
        finally:
            api.collect_results_cpu = original_collect

    api.custom_multi_gpu_test = checked_test


def main():
    from e2e_image_protocol import install_evaluation_contract
    install_evaluation_contract(sys.argv[1])
    model = os.environ["E2E_MODEL"]
    if model == "diffusiondrive":
        from diffusiondrive_distributed_eval import install
        os.environ["DD_EVAL_AUDIT_DIR"] = os.environ["E2E_EVAL_AUDIT_DIR"]
        install()
    elif model in ("momad", "sparsedrive"):
        install_native(model)
    else:
        raise ValueError("Unknown E2E model")
    sys.argv[0] = str(Path.cwd() / "tools/test.py")
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
