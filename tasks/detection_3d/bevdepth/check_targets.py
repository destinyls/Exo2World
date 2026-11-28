"""Verify prefetched targets against the same upstream GPU target builder."""

import argparse
import json
from pathlib import Path

import torch
from dataset import FourCameraData
from model import build_model
from targets import prepare_targets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--infos", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    model = build_model().cuda()
    results = []
    for domain in ("gt", "virtual"):
        data = FourCameraData(args.infos / f"{domain}_train.jsonl")
        for i in (0, len(data.infos) // 2, len(data.infos) - 1):
            item = data.frame(i, False)
            cases = [(item["boxes"], item["labels"]), (torch.empty(0, 9), torch.empty(0, dtype=torch.long))]
            for boxes, labels in cases:
                cpu = prepare_targets([boxes], [labels])
                gpu = model.get_targets([boxes.cuda()], [labels.cuda()])
                error = 0.0
                for a_group, b_group in zip(cpu, gpu):
                    for a, b in zip(a_group, b_group):
                        torch.testing.assert_close(a, b.cpu(), rtol=1e-5, atol=2e-5)
                        error = max(error, float((a.float() - b.cpu().float()).abs().max()))
                results.append(dict(domain=domain, token=item["token"], boxes=len(boxes), max_absolute_error=error))
    receipt = dict(status="complete", cases=results, reference="upstream GPU targets", tolerance="rtol=1e-5 atol=2e-5")
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
