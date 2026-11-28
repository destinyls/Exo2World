"""Native SparseDrive/MomAD collection for detection and planning stages."""
import json
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    from evaluation_compat import install
    install()
    from e2e_image_protocol import install_evaluation_contract
    install_evaluation_contract(sys.argv[1])
    from common_evaluate import install_native
    install_native(json.loads(Path(__file__).with_name("formal_model.json").read_text())["model"])
    sys.argv[0] = str(Path.cwd() / "tools/test.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
