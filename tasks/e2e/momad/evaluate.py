"""MomAD entry into the shared eight-rank planning evaluator."""
import os

from common.evaluate import main

if __name__ == "__main__":
    os.environ["E2E_MODEL"] = "momad"
    main()
