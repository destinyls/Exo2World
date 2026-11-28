"""Run the pinned trainer with synchronous, deterministic camera threading."""
import argparse
from pathlib import Path
import runpy
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--input-threads", type=int, choices=(2, 4, 8), required=True)
    parser.add_argument("--batch-threads", type=int, choices=(0, 2, 4), default=0)
    parser.add_argument("--compact-input", action="store_true")
    args, training_args = parser.parse_known_args()
    sys.path.insert(1, str(args.runtime.resolve()))
    from parallel_input import install
    install(args.input_threads)
    if args.batch_threads:
        from batch_input import install as install_batch
        install_batch(args.batch_threads)
    if args.compact_input:
        from compact_input import install as install_compact
        install_compact(True)
    entry = args.runtime / "tools/train.py"
    sys.argv = [str(entry), *training_args]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
