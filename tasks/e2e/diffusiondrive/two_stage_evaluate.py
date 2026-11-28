"""Stage1 detection collection or Stage2 serial-noise-compatible evaluation."""
import os
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    from evaluation_compat import install as install_ddp_compat
    install_ddp_compat()
    from e2e_image_protocol import install_evaluation_contract
    install_evaluation_contract(sys.argv[1])
    if os.environ["DD_TWO_STAGE"] == "1":
        from common_evaluate import install_native
        install_native("diffusiondrive_stage1")
    else:
        from diffusiondrive_distributed_eval import install
        os.environ["DD_EVAL_AUDIT_DIR"] = os.environ["E2E_EVAL_AUDIT_DIR"]
        install()
    sys.argv[0] = str(Path.cwd() / "tools/test.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
