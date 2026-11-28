#!/usr/bin/env python3
"""Record the actual accelerator environment and exercise its native operators."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import platform
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("video", "planning", "detection"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    report = dict(status="running", task=args.task, python=platform.python_version(),
                  torch=torch.__version__, cuda=torch.version.cuda, hip=torch.version.hip,
                  packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("A real accelerator is required; CPU fallback is not a pass")
        report.update(device=torch.cuda.get_device_name(0), devices=torch.cuda.device_count())
        if torch.version.hip and args.task != "video":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            report["sdpa_backend"] = "math (legacy-model compatibility)"
        if importlib.util.find_spec("flash_attn") is not None:
            importlib.import_module("flash_attn")
        x = torch.randn(32, 32, device="cuda", requires_grad=True)
        x.square().mean().backward()
        if not torch.isfinite(x.grad).all():
            raise RuntimeError("Non-finite accelerator gradient")
        if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
            q = torch.randn(1, 4, 8, 32, device="cuda", dtype=torch.float16, requires_grad=True)
            torch.nn.functional.scaled_dot_product_attention(q, q, q).float().sum().backward()
            if not torch.isfinite(q.grad).all():
                raise RuntimeError("Accelerator SDPA backward failed")
            report["sdpa_forward_backward"] = True
        elif args.task == "video":
            raise RuntimeError("VideoGeneration requires a PyTorch version with SDPA")
        if args.task != "video":
            import mmcv
            from mmcv.ops import sigmoid_focal_loss

            if mmcv.__version__ != "1.7.2":
                raise RuntimeError(f"Expected compiled MMCV 1.7.2, found {mmcv.__version__}")
            logits = torch.randn(4, 3, device="cuda", requires_grad=True)
            targets = torch.tensor([0, 1, 2, 0], device="cuda", dtype=torch.long)
            sigmoid_focal_loss(logits, targets).sum().backward()
            if not torch.isfinite(logits.grad).all():
                raise RuntimeError("Native focal-loss backward failed")
            report["native_mmcv_focal_backward"] = True
        torch.cuda.synchronize()
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "packages"}))


if __name__ == "__main__":
    main()
