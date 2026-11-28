"""Native-image BEV-Planner/GenAD paired campaigns using the accepted LAW run lifecycle."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from e2e_common.image_protocol import NATIVE, image_spec, runtime_protocol
from e2e_common.protocol import COUNTS, ELIGIBLE, sha256
from formal_protocol import (
    ARMS,
    INTERVAL,
    STEPS,
    WORLD,
    PROFILES,
    collect_predictions,
    sampled_indices,
    scheduled_lr,
    select_checkpoint,
)


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def runner_hashes() -> dict[str, str]:
    directory = Path(__file__).resolve().parent
    return {name: sha256(directory / name) for name in ("formal.py", "formal_protocol.py")}


def check_startup_ready(ready: dict, protocol: dict, protocol_hash: str) -> None:
    if ready["status"] != "passed" or ready["protocol_sha256"] != protocol_hash:
        raise ValueError("Both new sampler/scheduler/recovery startup checks must pass")
    if protocol.get("image_qualification_at_startup") and (
            ready.get("native_image_validation") is not True or ready.get("restored_ranks") != WORLD
            or ready.get("validation_predictions") != 340 or ready.get("validation_eligible") != 220):
        raise ValueError("Native image train/resume/full-validation startup is incomplete")


def prepare(args) -> None:
    import adapter
    from e2e_common.fourcam import FourCameraData

    manifest = read(Path("runtime_manifest.json"))
    model_name = manifest["model"]
    profile = PROFILES[model_name]
    if tuple(adapter.TRAIN_FRAME_OFFSETS) != profile["offsets"]:
        raise ValueError("Model history differs from the declared profile")
    args.root.mkdir(parents=True, exist_ok=True)
    if (args.root / "protocol.json").exists():
        raise FileExistsError("Preserve the frozen experiment protocol")
    qualification = read(args.qualification)["models"][model_name.replace("_", "-")]
    image_protocol = runtime_protocol()
    if image_protocol != NATIVE or qualification["status"] != "passed":
        raise ValueError("Expected native images and an accepted model adapter")
    for arm in ARMS:
        proof = qualification["arms"][arm]
        if proof["restored_ranks"] != 8 or not proof["complete_rank_coverage"]:
            raise ValueError("Missing accepted native recovery/validation")
    backbone_hash = sha256(args.backbone)
    manifest = read(Path("runtime_manifest.json"))
    if manifest["model"] != model_name or manifest["upstream_commit"] != qualification["upstream_commit"]:
        raise ValueError("Qualified model revision changed")
    receipt = read(args.infos / "preparation_receipt.json")
    info_hashes = {}
    for name in COUNTS:
        info_hashes[name] = sha256(args.infos / name)
        if info_hashes[name] != receipt["files"][name]["sha256"]:
            raise ValueError(f"Frozen infos changed: {name}")
    virtual = set(FourCameraData(args.infos / "virtual_train.pkl").lookup)
    pools = {}
    for arm in ARMS:
        filename = "gt_train.pkl" if arm == "gt_only" else "mixed_train.pkl"
        data = FourCameraData(args.infos / filename)
        if len(data.rows) != COUNTS[filename]:
            raise ValueError("Changed training count")
        indices = [i for i in range(len(data.rows)) if adapter.eligible(data, i)]
        domains = [int((data.rows[i]["scene_token"], int(data.rows[i]["timestamp"])) in virtual) for i in indices]
        payload = dict(indices=indices, virtual_flags=domains, filename=filename,
                       total=len(data.rows), eligible=len(indices), excluded=len(data.rows)-len(indices),
                       exclusion=profile.get("eligibility", "none; unavailable causal history repeats earliest same-phase frame"),
                       gt=len(indices)-sum(domains), virtual=sum(domains))
        path = args.root / "pools" / (arm + ".json")
        write(path, payload)
        pools[arm] = {key: value for key, value in payload.items() if key not in ("indices", "virtual_flags")}
        pools[arm]["sha256"] = sha256(path)
    assets = args.root / "assets"
    assets.mkdir()
    backbone_name = profile.get("backbone", "resnet50-19c8e357.pth")
    shutil.copy2(args.backbone, assets / backbone_name)
    shutil.copy2(args.qualification, assets / "native_qualification.json")
    protocol = dict(
        version="native_single_stage_100k_v1", protocol=image_protocol, model=profile["label"],
        model_key=model_name, seed=0,
        total_steps=STEPS, validation_every=INTERVAL, world_size=WORLD, global_batch=WORLD,
        initialization=f"ImageNet {profile.get('backbone_name', 'ResNet50')} only; identical seed0 heads; fresh formal weights",
        backbone_url="https://download.pytorch.org/models/" + backbone_name,
        backbone_file=backbone_name,
        backbone_sha256=backbone_hash, runtime_sha256=sha256(Path("runtime_manifest.json")),
        runner_sha256=runner_hashes(),
        infos=str(args.infos), info_hashes=info_hashes, pools=pools,
        sampler="uniform pooled random permutations without replacement; no fixed GT/Virtual quota",
        optimizer=dict(type="AdamW", lr=profile["lr"], backbone_lr_mult=0.1, weight_decay=0.01, clip_norm=35),
        schedule=dict(type="cosine", warmup=500, warmup_ratio=1/3, min_ratio=0.001, steps=STEPS),
        source_image_wh=[1280, 704], model_image_wh=image_spec(image_protocol)["model_size"], cameras=4,
        history=profile["history"],
        augmentation="identity image geometry; preserve model-native normalization and augmentation",
        precision="native FP32", prefetch=0,
        gradient_as_bucket_view=False,
        checkpoint_policy="full model/optimizer/scheduler/per-rank RNG and consumed sampling cursor every 2000; preserve all",
        evaluation="8-rank scene-atomic, frozen val340/eligible220 and test578/eligible374",
        selection="lowest validation average prefix-L2; earlier step on ties; fifty candidates; test once",
        collision_note="obj_box_col is predicted footprint; legacy obj_col is GT footprint, not model center collision",
        test_used_for_selection=False, official_nuscenes_result=False, prepared_at=time.time())
    protocol["image_qualification_at_startup"] = True
    if model_name == "gaussianad":
        from formal_support import freeze_numerics
        protocol["numerics"] = freeze_numerics(assets)
        protocol["objectives"] = ["OccupancyLoss", "OccupancyFlowLoss", "DetectionLoss", "PlanLoss"]
        protocol["rank_local_buffers"] = True
    write(args.root / "protocol.json", protocol)


def check_protocol(root: Path) -> dict:
    protocol = read(root / "protocol.json")
    if (protocol["total_steps"] < INTERVAL or protocol["total_steps"] % INTERVAL
            or protocol["world_size"] != WORLD
            or protocol["protocol"] != runtime_protocol()
            or protocol["model_image_wh"] != image_spec(runtime_protocol())["model_size"]
            or sha256(Path("runtime_manifest.json")) != protocol["runtime_sha256"]):
        raise ValueError("Frozen runtime/protocol changed")
    profile = PROFILES[protocol['model_key']]
    if (protocol['total_steps'] != STEPS or protocol['model'] != profile['label']
            or read(Path('runtime_manifest.json'))['model'] != protocol['model_key']):
        raise ValueError('Expected the frozen model-specific 100K budget')
    if protocol.get("runner_sha256") is not None and protocol["runner_sha256"] != runner_hashes():
        raise ValueError("Frozen experiment runner changed")
    if runtime_protocol() == NATIVE and "runner_sha256" not in protocol:
        raise ValueError("Native formal experiment must freeze its runner source")
    for name, digest in read(Path("runtime_manifest.json"))["files"].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Runtime file changed: {name}")
    if sha256(root / "assets" / protocol.get("backbone_file", "resnet50-19c8e357.pth")) != protocol["backbone_sha256"]:
        raise ValueError("Backbone initializer changed")
    return protocol






def experiment_bundle(path: Path, root: Path, protocol: dict, arm: str, scope: str) -> dict:
    return check_bundle(path, sha256(root / 'protocol.json'), arm, scope)


def check_bundle(path: Path, protocol_hash: str, arm: str, scope: str) -> dict:
    receipt = read(path / "manifest.json")
    if (receipt["status"] != "complete" or receipt["protocol_sha256"] != protocol_hash
            or receipt["arm"] != arm or receipt["scope"] != scope or receipt["world_size"] != WORLD):
        raise ValueError("Checkpoint contract differs")
    expected = ["model.pth", *[f"rank_{rank}.pth" for rank in range(WORLD)]]
    if sorted(receipt["files"]) != sorted(expected):
        raise ValueError("Incomplete full-state file manifest")
    for name, size in receipt["files"].items():
        if size <= 0 or not (path / name).is_file() or (path / name).stat().st_size != size:
            raise ValueError(f"Incomplete checkpoint: {path / name}")
    return receipt


def build_model(root: Path, pretrained: bool):
    import adapter
    import torch

    model, optimizer_config = adapter.build_model()
    profile = PROFILES[read(root / "protocol.json")["model_key"]]
    core_optimizer = optimizer_config.get("optimizer", optimizer_config)
    if (core_optimizer["type"] != "AdamW" or core_optimizer["lr"] != profile["lr"]
            or core_optimizer["weight_decay"] != 0.01
            or optimizer_config["paramwise_cfg"]["custom_keys"]["img_backbone"]["lr_mult"] != 0.1):
        raise ValueError("Native optimizer no longer matches the frozen profile")
    if getattr(getattr(model, "pts_bbox_head", None), "use_traj_lr_warmup", False):
        raise ValueError("Epoch-dependent trajectory warmup needs an explicit iteration contract")
    initialization = None
    if pretrained:
        weights = torch.load(root / "assets" / profile.get("backbone", "resnet50-19c8e357.pth"),
                             map_location="cpu", weights_only=False)
        if hasattr(adapter, "load_imagenet"):
            adapter.load_imagenet(model, weights)
        else:
            model.img_backbone.load_state_dict({k: v for k, v in weights.items() if not k.startswith("fc.")}, strict=True)
        digest = hashlib.sha256()
        for name, value in model.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        initialization = digest.hexdigest()
    return model, optimizer_config, initialization


def train(args, protocol, rank, device, numerical_profile=None) -> None:
    import adapter
    import torch
    import torch.distributed as dist
    from e2e_common.fourcam import FourCameraData
    from e2e_common.native_qualify import restore_rng, rng, seed
    from e2e_common.pipeline import training_batches
    if hasattr(adapter, "build_optimizer"):
        build_optimizer = adapter.build_optimizer
    else:
        from mmcv.runner import build_optimizer

    pool_path = args.root / "pools" / (args.arm + ".json")
    if sha256(pool_path) != protocol["pools"][args.arm]["sha256"]:
        raise ValueError("Training pool changed")
    pool = read(pool_path)
    info = Path(protocol["infos"]) / pool["filename"]
    if rank == 0 and sha256(info) != protocol["info_hashes"][pool["filename"]]:
        raise ValueError("Training infos changed")
    data = FourCameraData(info)
    seed(protocol["seed"])
    model, optimizer_config, initial_hash = build_model(args.root, not args.resume)
    model = model.cuda(device)
    if numerical_profile is not None:
        numerical_profile.model_ready(model, torch.device("cuda", device))
    optimizer = build_optimizer(model, optimizer_config)
    def factor(step):
        return scheduled_lr(step, protocol['schedule'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    start, state = 0, None
    protocol_hash = sha256(args.root / "protocol.json")
    if args.resume:
        receipt = experiment_bundle(args.resume, args.root, protocol, args.arm, args.scope)
        model.load_state_dict(torch.load(args.resume / "model.pth", map_location="cpu", weights_only=False))
        state = torch.load(args.resume / f"rank_{rank}.pth", map_location="cpu", weights_only=False)
        start = receipt["step"]
        if state["step"] != start or state["draw_cursor"] != start * WORLD:
            raise ValueError("Consumed sampling cursor differs")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scheduler.last_epoch != start:
            raise ValueError("Scheduler position differs")
        for group, initial in zip(optimizer.param_groups, scheduler.base_lrs):
            if not math.isclose(group['lr'], initial * factor(start), rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError('Restored LR is not continuous with the declared schedule')
    if not start < args.stop <= protocol['total_steps'] or args.stop-start > INTERVAL:
        raise ValueError("Invalid segment boundary")
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device], find_unused_parameters=True,
                                                   gradient_as_bucket_view=protocol["gradient_as_bucket_view"])
    ddp.train()
    if state:
        if protocol.get("rank_local_buffers"):
            buffers = dict(model.named_buffers())
            if buffers.keys() != state["model_buffers"].keys():
                raise ValueError("Per-rank model buffers differ")
            with torch.no_grad():
                for name, value in state["model_buffers"].items():
                    buffers[name].copy_(value)
        restore_rng(state["rng"])
        write(args.output / f"resume_rank_{rank}.json", dict(status="restored", step=start,
              optimizer_states=len(optimizer.state), scheduler_step=scheduler.last_epoch,
              rng_restored=True, rank_buffers_restored=bool(protocol.get("rank_local_buffers")),
              draw_cursor=start*WORLD, lr=[group["lr"] for group in optimizer.param_groups]))
    else:
        seed(protocol["seed"] + rank)
        write(args.output / f"initialization_rank_{rank}.json", dict(status="initialized",
              state_sha256=initial_hash, backbone_sha256=protocol["backbone_sha256"], seed=protocol["seed"]))
    indices = sampled_indices(pool["indices"], start, args.stop, rank, seed=protocol["seed"])
    flags = dict(zip(pool["indices"], pool["virtual_flags"]))
    with training_batches(adapter, data, indices, device, prefetch=protocol["prefetch"]) as batches:
        batches = iter(batches)
        for step, index in zip(range(start+1, args.stop+1), indices):
            began = time.monotonic()
            sample = next(batches)
            image = sample['img'] if 'img' in sample else sample['img_inputs'][0]
            image_shape = list(image.shape)
            if image_shape[-2:] != protocol['model_image_wh'][::-1]:
                raise ValueError("Actual training images differ from the frozen resolution")
            optimizer.zero_grad(set_to_none=True)
            losses = ddp(return_loss=True, **sample)
            terms = {key: (sum(value) if isinstance(value, (tuple, list)) else value).mean()
                     for key, value in losses.items() if "loss" in key}
            loss = sum(terms.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at {step}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 35, error_if_nonfinite=True)
            if not norm > 0:
                raise FloatingPointError(f"Zero gradient at {step}")
            used_lr = [group["lr"] for group in optimizer.param_groups]
            optimizer.step()
            scheduler.step()
            if step <= start+2 or step % 20 == 0 or step == args.stop:
                stats = torch.tensor([float(loss.detach()), float(norm), flags[index]], device=device)
                dist.all_reduce(stats)
                torch.cuda.synchronize()
                record = dict(step=step, loss=float(stats[0])/WORLD, gradient_norm=float(stats[1])/WORLD,
                              virtual_in_logged_batch=int(stats[2]), lr=used_lr,
                              seconds=time.monotonic()-began, updated=time.time(), scope=args.scope,
                              image_shape=image_shape)
                if rank == 0:
                    print("TRAIN " + json.dumps(record), flush=True)
                    write(args.output / "progress.json", record)
            del image, sample, losses, terms, loss, norm
    checkpoint = args.output / f"full_iter_{args.stop:06d}"
    checkpoint.mkdir(exist_ok=False) if rank == 0 else None
    dist.barrier()
    rank_state = dict(step=args.stop, draw_cursor=args.stop*WORLD, optimizer=optimizer.state_dict(),
                      scheduler=scheduler.state_dict(), rng=rng())
    if protocol.get("rank_local_buffers"):
        rank_state["model_buffers"] = {name:value.detach().cpu() for name,value in model.named_buffers()}
    torch.save(rank_state, checkpoint / f"rank_{rank}.pth")
    if rank == 0:
        torch.save(model.state_dict(), checkpoint / "model.pth")
    dist.barrier()
    if rank == 0:
        files = [checkpoint / "model.pth", *[checkpoint / f"rank_{r}.pth" for r in range(WORLD)]]
        if any(not path.is_file() or not path.stat().st_size for path in files):
            raise ValueError("Incomplete full state")
        write(checkpoint / "manifest.json", dict(status="complete", step=args.stop, scope=args.scope,
              arm=args.arm, protocol_sha256=protocol_hash, world_size=WORLD,
              files={path.name: path.stat().st_size for path in files}, created=time.time()))


def evaluate(args, protocol, rank, device, numerical_profile=None) -> None:
    import adapter
    import torch
    import torch.distributed as dist
    from e2e_common.fourcam import FourCameraData, scene_partitions
    from e2e_common.native_qualify import seed
    from frozen_planning_eval import PlanningMetric

    experiment_bundle(args.resume, args.root, protocol, args.arm, args.scope)
    filename = f"gt_{args.split}.pkl"
    path = Path(protocol["infos"]) / filename
    if rank == 0 and sha256(path) != protocol["info_hashes"][filename]:
        raise ValueError("Evaluation infos changed")
    seed(0)
    model, _, _ = build_model(args.root, False)
    model.load_state_dict(torch.load(args.resume / "model.pth", map_location="cpu", weights_only=False))
    model = model.cuda(device).eval()
    if numerical_profile is not None:
        numerical_profile.model_ready(model, torch.device("cuda", device))
    data = FourCameraData(path)
    indices = scene_partitions(data.rows, WORLD)[rank]
    records = []
    with torch.no_grad():
        for index in indices:
            prediction = adapter.predict(model, data, index, device)
            if prediction.shape != (6, 2) or not torch.isfinite(prediction).all():
                raise ValueError("Invalid planner output")
            records.append(dict(index=index, token=data.rows[index]["token"], trajectory=prediction.tolist()))
    audit = args.output / "rank_audit"
    write(audit / f"rank_{rank}.json", dict(status="complete", world_size=WORLD, rank=rank,
          indices=indices, sample_tokens=[row["token"] for row in records]))
    parts = [None] * WORLD
    dist.all_gather_object(parts, records)
    if rank:
        return
    tokens = [row["token"] for row in data.rows]
    records = collect_predictions(parts, tokens)
    if len(records) != COUNTS[filename]:
        raise ValueError("Wrong evaluation population")
    metric = PlanningMetric()
    for record in records:
        row = data.rows[record["index"]]
        if not np.asarray(row["gt_ego_fut_masks"]).all():
            continue
        predicted = torch.tensor(record["trajectory"], dtype=torch.float32)[None]
        target = torch.as_tensor(row["gt_ego_fut_trajs"], dtype=torch.float32).cumsum(0)[None]
        metric.update(predicted, target, torch.ones_like(target), data.future_boxes(record["index"]))
    if int(metric.total) != ELIGIBLE[args.split]:
        raise ValueError("Changed complete-future eligibility")
    metrics = {}
    for key, values in metric.compute().items():
        pointwise = values.tolist()
        prefix = [float(np.mean(pointwise[:i+1])) for i in range(6)]
        selected = [prefix[i] for i in (1, 3, 5)]
        metrics[key] = dict(pointwise=pointwise, prefix_means=prefix, at_1s_2s_3s=selected,
                            average=float(np.mean(selected)))
    write(audit / "collection.json", dict(status="complete", world_size=WORLD, samples=len(tokens),
          indices=list(range(len(tokens))), sample_tokens=tokens, missing_samples=[], duplicate_samples=[]))
    write(args.output / "predictions.json", records)
    write(args.output / "planning_metrics.json", dict(status="complete", protocol=protocol["protocol"],
          predictions=len(tokens), eligible_samples=int(metric.total),
          excluded_incomplete_future=len(tokens)-int(metric.total), metrics=metrics,
          checkpoint=str(args.resume), scope=args.scope, split=args.split, evaluation_world_size=WORLD,
          l2_unit="metres", collision_unit="fraction", collision_note=protocol["collision_note"],
          metric_source_sha256=sha256(Path("frozen_planning_eval.py")), test_used_for_selection=False))


def command(args, base: Path, name: str, extra: list[str]) -> None:
    logs = base / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    marker = logs / (name + ".command.json")
    if marker.exists():
        raise FileExistsError(f"Preserve prior attempt: {marker}")
    argv = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=8",
            "--master_addr=127.0.0.1", f"--master_port={args.port}", str(Path(__file__).resolve()), *extra,
            "--root", str(args.root), "--arm", args.arm, "--scope", args.scope]
    record = dict(argv=argv, cwd=str(Path.cwd()), started=time.time())
    write(marker, record)
    write(base / "status.json", dict(status="running", phase=name, updated=time.time(), scope=args.scope))
    with (logs / (name + ".log")).open("x") as log:
        result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False)
    write(logs / (name + ".exit.json"), dict(record, returncode=result.returncode, finished=time.time()))
    if result.returncode:
        raise RuntimeError(f"{name} failed with {result.returncode}; see {logs / (name + '.log')}")


def run(args) -> None:
    protocol = check_protocol(args.root)
    base = args.root / ("startup" if args.scope == "startup" else "runs") / args.arm
    base.mkdir(parents=True, exist_ok=True)
    with (base / "coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.scope == "formal":
            qualified_root = args.root
            for arm in ARMS:
                ready = read(qualified_root / "startup" / arm / "ready.json")
                check_startup_ready(ready, protocol, sha256(qualified_root / "protocol.json"))
            init = [read(qualified_root / "startup" / arm / "initialization_rank_0.json")["state_sha256"] for arm in ARMS]
            if len(set(init)) != 1:
                raise ValueError("Paired initial states differ")
        try:
            previous = None
            stops = (2, 4) if args.scope == "startup" else range(INTERVAL, protocol['total_steps']+1, INTERVAL)
            candidates = []
            for stop in stops:
                extra = ["train", "--output", str(base), "--stop", str(stop)]
                if previous:
                    extra += ["--resume", str(previous)]
                command(args, base, f"train_{stop:06d}", extra)
                previous = base / f"full_iter_{stop:06d}"
                check_bundle(previous, sha256(args.root / "protocol.json"), args.arm, args.scope)
                if args.scope == "formal" or (stop == 4 and (
                        args.arm == "gt_only" or protocol.get("image_qualification_at_startup"))):
                    destination = base / "evaluation" / f"val_{stop:06d}"
                    command(args, base, f"val_{stop:06d}", ["evaluate", "--output", str(destination),
                            "--resume", str(previous), "--split", "val"])
                    metrics = read(destination / "planning_metrics.json")
                    candidates.append((stop, metrics["metrics"]["L2"]["average"]))
            if args.scope == "startup":
                for rank in range(WORLD):
                    receipt = read(base / f"resume_rank_{rank}.json")
                    if not (receipt["step"] == 2 and receipt["scheduler_step"] == 2
                            and receipt["draw_cursor"] == 16 and receipt["rng_restored"]):
                        raise ValueError("New formal recovery failed")
                    if protocol.get("rank_local_buffers") and not receipt.get("rank_buffers_restored"):
                        raise ValueError("Per-rank buffers were not restored")
                ready = dict(status="passed", protocol_sha256=sha256(args.root / "protocol.json"),
                             restored_ranks=WORLD, sampler_scheduler_resume=True, reused_native_qualification=False)
                if protocol.get("image_qualification_at_startup"):
                    if metrics["status"] != "complete" or metrics["predictions"] != 340 or metrics["eligible_samples"] != 220:
                        raise ValueError("Native image full validation incomplete")
                    ready.update(native_image_validation=True, validation_predictions=340, validation_eligible=220)
                write(base / "ready.json", ready)
            else:
                selected = select_checkpoint(candidates, protocol['total_steps'])
                selected_bundle = base / f'full_iter_{selected:06d}'
                write(base / "evaluation/selection.json", dict(status="complete", selected_step=selected,
                      candidates=candidates, criterion=protocol["selection"], test_used_for_selection=False,
                      evaluation_world_size=WORLD))
                command(args, base, "test", ["evaluate", "--output", str(base / "evaluation/test"),
                        "--resume", str(selected_bundle), "--split", "test"])
            write(base / "status.json", dict(status="complete", scope=args.scope, updated=time.time()))
        except Exception as error:
            write(base / "failure.json", dict(error=str(error), traceback=traceback.format_exc(), updated=time.time()))
            write(base / "status.json", dict(status="failed", error=str(error), scope=args.scope, updated=time.time()))
            raise


def campaign(args) -> None:
    """Hold this node throughout both qualifications and the sequential pair."""
    with (args.root / "campaign.lock").open("a") as lock, open(
            "/tmp/geniedrive-e2e-fresh-20261108.lock", "a") as node_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(node_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.root / "campaign_status.json").exists():
            raise FileExistsError("Existing campaign: do not duplicate or overwrite")
        probe = subprocess.check_output(["/opt/hyhal/bin/hy-smi", "--showpids"], text=True)
        if "No KFD PIDs currently running!" not in probe:
            raise RuntimeError("Node occupied; refusing to overlap other tasks")
        try:
            for scope in ("startup", "formal"):
                for arm in ARMS:
                    args.scope, args.arm = scope, arm
                    write(args.root / "campaign_status.json", dict(
                        status="running", scope=scope, arm=arm, pid=os.getpid(), updated=time.time()))
                    run(args)
            write(args.root / "campaign_status.json", dict(status="complete", updated=time.time()))
        except Exception as exc:
            write(args.root / "campaign_status.json", dict(status="failed", scope=args.scope,
                  arm=args.arm, error=str(exc), updated=time.time()))
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "campaign", "run", "train", "evaluate"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--scope", choices=("startup", "formal"), default="formal")
    parser.add_argument("--infos", type=Path)
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--port", type=int, default=29941)
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "campaign":
        campaign(args)
    elif args.mode == "run":
        run(args)
    else:
        import torch
        import torch.distributed as dist
        rank, world, device = (int(os.environ[key]) for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
        if world != WORLD or args.arm is None:
            raise ValueError("Expected one eight-rank arm")
        torch.cuda.set_device(device)
        dist.init_process_group("nccl")
        protocol = check_protocol(args.root)
        args.output.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            numerical_profile = None
            if protocol['model_key'] == 'gaussianad':
                from formal_support import numerical_context
                numerical_profile = stack.enter_context(numerical_context(args.root, protocol))
            if args.mode == "train":
                train(args, protocol, rank, device, numerical_profile)
            else:
                evaluate(args, protocol, rank, device, numerical_profile)
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
