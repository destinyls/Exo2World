"""Atomic, distributed resume for the pinned DiffusionDrive Stage-2 runner.

Exact sampler/RNG restoration requires num_workers=0: ordinary DataLoader
prefetch advances the sampler beyond the batch the optimizer has consumed.
"""

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from mmcv.parallel import DataContainer
from mmcv.runner import HOOKS, RUNNERS, Hook, IterBasedRunner
from mmcv.runner.checkpoint import load_state_dict, save_checkpoint

from .training_state import (
    capture_lr_hooks, capture_rng, capture_temporal, restore_lr_hooks,
    restore_rng, restore_temporal, sha256, temporal_targets, tensor_digest, write_json,
)


class SmokeStop(Exception):
    """A planned smoke boundary reached after publishing a full checkpoint."""


@RUNNERS.register_module()
class FullStateIterBasedRunner(IterBasedRunner):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pending_full_state = None
        self.full_resume_receipt = None

    def resume(self, checkpoint: str, **kwargs: Any) -> None:
        manifest_path = Path(checkpoint)
        manifest = json.loads(manifest_path.read_text())
        if "manifest" in manifest:
            manifest_path = manifest_path.parent / manifest["manifest"]
            manifest = json.loads(manifest_path.read_text())
        if manifest["status"] != "complete" or manifest["schema"] != 1:
            raise ValueError("Only a complete full-state bundle can be resumed")
        if manifest["world_size"] != self.world_size:
            raise ValueError("Resume must preserve the distributed world size")
        if manifest["max_iters"] != self.max_iters:
            raise ValueError("Resume must preserve the learning-rate horizon")
        names = ("model.pth", f"rank_{self.rank}.pth")
        for name in names:
            path = manifest_path.parent / name
            receipt = manifest["files"][name]
            if path.stat().st_size != receipt["bytes"] or sha256(path) != receipt["sha256"]:
                raise ValueError(f"Checkpoint integrity check failed: {name}")
        model_state = torch.load(manifest_path.parent / names[0], map_location="cpu", weights_only=False)
        load_state_dict(self.model.module, model_state["state_dict"], strict=True, logger=self.logger)
        self.optimizer.load_state_dict(model_state["optimizer"])
        self.meta = copy.deepcopy(model_state["meta"])
        self._iter = manifest["completed_iters"]
        self._inner_iter = 0
        self._epoch = manifest["epoch"]
        self._pending_full_state = torch.load(
            manifest_path.parent / names[1], map_location="cpu", weights_only=False
        )
        if self._pending_full_state["completed_iters"] != self._iter:
            raise ValueError("Rank state and model iteration differ")
        self.full_resume_receipt = dict(
            manifest=str(manifest_path), manifest_sha256=sha256(manifest_path),
            resumed_at_iter=self._iter, rank=self.rank,
        )
        self.logger.info("Full state loaded at completed iteration %d", self._iter)

    def train(self, data_loader: Any, **kwargs: Any) -> None:
        loader = data_loader._dataloader
        if loader.num_workers != 0:
            raise ValueError("Full-state resume requires workers_per_gpu=0")
        if self._pending_full_state is not None:
            state = self._pending_full_state
            loader.batch_sampler.load_state_dict(state["sampler"])
            data_loader._epoch = state["iter_loader_epoch"]
            buffers = dict(self.model.module.named_buffers())
            if buffers.keys() != state["buffers"].keys():
                raise ValueError("Rank-local model buffers differ")
            for name, buffer in buffers.items():
                buffer.copy_(state["buffers"][name].to(buffer.device))
            restore_temporal(self.model.module, state["temporal"])
            restore_lr_hooks(self, state["lr_hooks"])
            # Restore after DataLoader iterator construction and AMP before_run.
            # No batch has been fetched at this point (workers=0).
            restore_rng(state["rng"])
            self._pending_full_state = None
            write_json(Path(self.work_dir) / f"resume_rank_{self.rank}.json", {
                **self.full_resume_receipt, "status": "restored",
                "sampler_restored": True, "rng_restored": True,
                "temporal_modules": list(state["temporal"]),
                "rank_local_buffer_count": len(buffers),
                "lr_hooks_restored": True,
                "amp_scaler": self.meta.get("fp16", {}),
            })
        super().train(data_loader, **kwargs)

    def run(self, *args: Any, **kwargs: Any) -> None:
        try:
            super().run(*args, **kwargs)
        except SmokeStop:
            self.call_hook("after_run")


def _plain(value: Any) -> Any:
    if isinstance(value, DataContainer):
        return _plain(value.data)
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


@HOOKS.register_module()
class FullStateCheckpointHook(Hook):
    def __init__(
        self, interval: int = 586, stop_after: int | None = None,
        checkpoint_iters: tuple = (), audit_iters: tuple = (),
    ) -> None:
        self.interval = interval
        self.stop_after = stop_after
        self.checkpoint_iters = set(checkpoint_iters)
        self.audit_iters = set(audit_iters)
        self.last_completed = 0
        self.started_at = None

    def before_run(self, runner: Any) -> None:
        self.started_at = time.time()
        self.last_completed = runner.iter
        Path(runner.work_dir).mkdir(parents=True, exist_ok=True)

    def _checkpoint(self, runner: Any, completed: int) -> None:
        root = Path(runner.work_dir)
        name = f"full_iter_{completed:06d}"
        pending = root / (name + ".pending")
        if runner.rank == 0:
            if pending.exists() or (root / name).exists():
                raise FileExistsError(f"Checkpoint destination already exists: {name}")
            pending.mkdir()
        dist.barrier()
        model = runner.model.module
        local = dict(
            schema=1, rank=runner.rank, world_size=runner.world_size,
            completed_iters=completed, rng=capture_rng(),
            sampler=runner.data_loader._dataloader.batch_sampler.state_dict(),
            iter_loader_epoch=runner.data_loader.epoch,
            buffers={key: val.detach().cpu().clone() for key, val in model.named_buffers()},
            temporal=capture_temporal(model), lr_hooks=capture_lr_hooks(runner),
        )
        rank_name = f"rank_{runner.rank}.pth"
        torch.save(local, pending / rank_name)
        files = {rank_name: dict(bytes=(pending / rank_name).stat().st_size, sha256=sha256(pending / rank_name))}
        if runner.rank == 0:
            meta = copy.deepcopy(runner.meta)
            meta.update(iter=completed, epoch=runner.epoch, CLASSES=model.CLASSES)
            save_checkpoint(model, str(pending / "model.pth"), optimizer=runner.optimizer, meta=meta)
            files["model.pth"] = dict(bytes=(pending / "model.pth").stat().st_size, sha256=sha256(pending / "model.pth"))
        receipts = [None for _ in range(runner.world_size)]
        dist.all_gather_object(receipts, files)
        if runner.rank == 0:
            merged = {key: val for entry in receipts for key, val in entry.items()}
            write_json(pending / "manifest.json", dict(
                status="complete", schema=1, completed_iters=completed,
                max_iters=runner.max_iters, epoch=runner.epoch,
                world_size=runner.world_size, workers_per_gpu=0,
                files=merged, created_at=time.time(),
                state_scope=["model", "optimizer", "lr_hooks", "amp_scaler", "rng",
                             "sampler", "rank_local_buffers", "temporal_bank_queue", "denoising_cache"],
            ))
            pending.rename(root / name)
            write_json(root / "latest_full.json", dict(
                manifest=f"{name}/manifest.json", completed_iters=completed,
            ))
        dist.barrier()

    def after_train_iter(self, runner: Any) -> None:
        completed = runner.iter + 1
        self.last_completed = completed
        loss = float(runner.outputs["loss"].detach().cpu())
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at iteration {completed}")
        norms = runner.log_buffer.val_history.get("grad_norm", [])
        grad_norm = float(norms[-1]) if norms else None
        if grad_norm is not None and not math.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite gradient norm at iteration {completed}")
        if completed in self.audit_iters:
            data = _plain(runner.data_batch)
            images = data["img"]
            while isinstance(images, list):
                images = images[0]
            model = runner.model.module
            trainable = [item.detach().float().flatten() for item in model.parameters() if item.requires_grad]
            with torch.no_grad():
                stats = [sum(float(item.double().sum()) for item in trainable),
                         sum(float(item.double().square().sum()) for item in trainable)]
            write_json(Path(runner.work_dir) / f"audit_{completed:06d}_rank_{runner.rank}.json", dict(
                completed_iters=completed, rank=runner.rank, loss=loss,
                log_vars=runner.outputs.get("log_vars", {}),
                image_sha256=tensor_digest(images), image_shape=list(images.shape),
                parameter_sum=stats[0], parameter_squared_sum=stats[1],
                learning_rates=runner.current_lr(),
                amp_scaler=runner.meta.get("fp16", {}),
                temporal_modules=list(temporal_targets(model)),
            ))
        should_save = (
            completed % self.interval == 0 or completed == runner.max_iters
            or completed in self.checkpoint_iters or completed == self.stop_after
        )
        if should_save:
            self._checkpoint(runner, completed)
        if completed == 1 or completed % 50 == 0 or should_save:
            write_json(Path(runner.work_dir) / f"progress_rank_{runner.rank}.json", dict(
                status="running", completed_iters=completed, max_iters=runner.max_iters,
                loss=loss, grad_norm=grad_norm,
                elapsed_seconds=time.time() - self.started_at,
                peak_hcu_allocated_bytes=torch.cuda.max_memory_allocated(),
            ))
        if completed == self.stop_after:
            raise SmokeStop()

    def after_run(self, runner: Any) -> None:
        write_json(Path(runner.work_dir) / f"terminal_rank_{runner.rank}.json", dict(
            status="complete" if self.last_completed == runner.max_iters else "smoke_boundary",
            completed_iters=self.last_completed, max_iters=runner.max_iters,
            rank=runner.rank, world_size=runner.world_size,
            elapsed_seconds=time.time() - self.started_at,
            peak_hcu_allocated_bytes=torch.cuda.max_memory_allocated(),
        ))
