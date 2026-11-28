"""Native-operator build check, not a model training/evaluation qualification."""

import argparse
import json
import traceback
from pathlib import Path

from tasks.occupancy_prediction.common.compat import prepare
from tasks.occupancy_prediction.gaussianformer.ops import build


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(scope="GaussianFormer native operators only; not model qualification")
    try:
        root = prepare(args.source, args.output / "source", {})
        result["operators"] = build(root, args.output / "build")
        result["status"] = "built_not_model_qualified"
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc())
    (args.output / "receipt.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    raise SystemExit(0 if result["status"] == "built_not_model_qualified" else 1)


if __name__ == "__main__":
    main()
