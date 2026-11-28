"""Reuse unchanged pipeline gates and validate the changed formal schedules."""
import argparse
import json
from pathlib import Path

from configure_diffusiondrive_benchmark import digest
from diffusiondrive_formal_protocol import validate_protocol, validation_steps
from run_diffusiondrive_benchmark import write_json


def check(root: Path, reference: Path) -> dict:
    from mmcv import Config

    protocol = json.loads((root / "protocol.json").read_text())
    old = json.loads((reference / "protocol.json").read_text())
    validate_protocol(protocol)
    gate = json.loads((reference / "preflight.json").read_text())
    policy = json.loads((reference / "parallel/evaluation_execution.json").read_text())
    assert gate["status"] == "passed"
    assert policy["status"] == "verified" and policy["world_size"] == 8
    assert policy["protocol_sha256"] == digest(reference / "protocol.json")
    assert protocol["counts"] == old["counts"]
    assert protocol["initialization"]["sha256"] == old["initialization"]["sha256"]
    assert digest(protocol["initialization"]["path"]) == old["initialization"]["sha256"]
    assert protocol["base_code_sha256"] == old["base_code_sha256"]
    assert digest(root / "assets/resnet50-19c8e357.pth") == digest(reference / "assets/resnet50-19c8e357.pth")
    hashes = {}
    for name in ("gt_train.pkl", "mixed_train.pkl", "gt_val.pkl", "gt_test.pkl", "preparation_receipt.json"):
        hashes[name] = digest(root / "infos" / name)
        assert hashes[name] == digest(reference / "infos" / name)
    for name in ("diffusiondrive_benchmark_plugin.py", "diffusiondrive_distributed_eval.py"):
        assert digest(root / "code/scripts" / name) == digest(reference / "code/scripts" / name)
    verified = []
    for item in protocol["runs"]:
        cfg = Config.fromfile(item["config"])
        previous = Config.fromfile(str(reference / "configs" / f"{item['domain']}_seed{item['seed']}.py"))
        assert cfg.model == previous.model and cfg.optimizer == previous.optimizer
        assert cfg.lr_config == previous.lr_config and cfg.lr_config.policy == "CosineAnnealing"
        assert cfg.runner.max_iters == item["iterations"]
        assert cfg.lr_config.warmup_iters == 500
        assert cfg.load_from == protocol["initialization"]["path"] and cfg.resume_from is None
        assert cfg.work_dir == item["work_dir"] and cfg.seed == item["seed"]
        assert cfg.data.samples_per_gpu == 6 and cfg.data.workers_per_gpu == 0
        assert cfg.custom_hooks == previous.custom_hooks
        for split in ("train", "val", "test"):
            assert cfg.data[split].pipeline == previous.data[split].pipeline
            assert cfg.data[split].data_aug_conf == previous.data[split].data_aug_conf
            assert cfg.data[split].expected_camera_names == previous.data[split].expected_camera_names
        expected_train = "gt_train.pkl" if item["domain"] == "gt_only" else "mixed_train.pkl"
        assert cfg.data.train.ann_file == str(root / "infos" / expected_train)
        for split, path in item["evaluation_configs"].items():
            evaluation = Config.fromfile(path)
            assert evaluation.data.test.ann_file == str(root / "infos" / f"gt_{split}.pkl")
            assert evaluation.eval_config.ann_file == evaluation.data.test.ann_file
        verified.append(dict(name=item["name"], iterations=item["iterations"],
                             validation_steps=validation_steps(item), fresh_stage1=True))
    result = dict(status="passed", protocol_sha256=digest(root / "protocol.json"), runs=verified,
                  evidence="schedule/config validation plus unchanged prior real forward/backward gates; not a new GPU smoke",
                  reused_preflight_sha256=digest(reference / "preflight.json"),
                  reused_eval8_policy_sha256=digest(reference / "parallel/evaluation_execution.json"),
                  reference_protocol_sha256=digest(reference / "protocol.json"), infos_sha256=hashes)
    write_json(root / "preflight.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.reference)))
