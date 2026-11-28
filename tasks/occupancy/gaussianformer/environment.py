"""Record actual isolated imports and accelerator build, without changing packages."""

import argparse
import importlib
import importlib.metadata
import json
import sys
from pathlib import Path


def describe():
    import torch
    required = {"mmcv": "2.0.1", "mmengine": "0.10.7", "mmdet": "3.0.0",
                "mmseg": "1.0.0", "mmdet3d": "1.1.1"}
    result = dict(python=sys.version, prefix=sys.prefix, packages={})
    prefix = Path(sys.prefix).resolve()
    for name, version in required.items():
        module = importlib.import_module(name)
        assert module.__version__ == version, (name, module.__version__)
        assert Path(module.__file__).resolve().is_relative_to(prefix), (name, module.__file__)
        result["packages"][name] = dict(version=module.__version__, path=module.__file__)
    import spconv._C_hip
    import spconv.pytorch
    assert Path(spconv.__file__).resolve().is_relative_to(prefix)
    result["packages"]["spconv"] = dict(version=importlib.metadata.version("spconv-rocm"),
                                           path=spconv.__file__, extension=spconv._C_hip.__file__)
    result["torch"] = dict(version=torch.__version__, path=torch.__file__, hip=torch.version.hip,
                           cuda=torch.version.cuda, device=str(torch.cuda.get_device_properties(0)))
    assert torch.version.hip and torch.cuda.is_available()
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        json.dump(describe(), stream, indent=2)


if __name__ == "__main__":
    main()
