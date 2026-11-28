"""Read-only protocol verification before preparing a new model campaign."""
import argparse
import json
from pathlib import Path

from .protocol import validate_config, validate_infos

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--infos", type=Path, required=True)
    parser.add_argument("--config", type=Path, action="append", default=[])
    args = parser.parse_args()
    receipt = validate_infos(args.infos)
    if args.config:
        from mmcv import Config
        receipt["configs"] = {str(path): validate_config(Config.fromfile(str(path))) for path in args.config}
    print(json.dumps(receipt, indent=2))
