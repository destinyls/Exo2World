"""Run the frozen predictor with strict Transformer and LoRA load checks."""

import json
import os
import runpy
import sys
from pathlib import Path

from bundle_utils import split_checkpoint_keys, write_json


def main() -> None:
    root = Path(__file__).resolve().parent
    source = root / "runtime/occ_render"
    output = Path(os.environ["EXO2WORLD_OUTPUT"])
    defaults = json.loads((root / "inference_defaults.json").read_text())
    os.environ["EXO2WORLD_SOURCE_ROOT"] = str(source)
    sys.path.insert(0, str(source))
    from safetensors import safe_open
    from videox_fun.models import Wan2_2Transformer3DModel
    from videox_fun.utils.lora_utils import LoRANetwork

    original_transformer = Wan2_2Transformer3DModel.from_pretrained
    original_lora = LoRANetwork.load_weights

    def checked_transformer(cls, *args, **kwargs):
        model = original_transformer(*args, **kwargs)
        state = model.state_dict()
        index = json.loads((root / "transformer/diffusion_pytorch_model.safetensors.index.json").read_text())
        weight_map = index["weight_map"]
        backbone, adapters = split_checkpoint_keys(weight_map)
        missing, unexpected = sorted(set(state) - backbone), sorted(backbone - set(state))
        with safe_open(str(root / "lora.safetensors"), framework="pt", device="cpu") as tensors:
            lora_shapes = {name: tensors.get_slice(name).get_shape() for name in tensors.keys()}
        if set(adapters.values()) != set(lora_shapes) or len(adapters) != defaults["lora_tensors"]:
            raise RuntimeError("Embedded and standalone LoRA tensor names do not match")
        shapes = []
        for shard in sorted(set(weight_map.values())):
            with safe_open(str(root / "transformer" / shard), framework="pt", device="cpu") as tensors:
                for name in tensors.keys():
                    if name in state and list(state[name].shape) != tensors.get_slice(name).get_shape():
                        shapes.append(name)
                    if name in adapters and lora_shapes[adapters[name]] != tensors.get_slice(name).get_shape():
                        shapes.append(name)
        write_json(output / "transformer_load.json", {
            "missing_keys": missing, "unexpected_keys": unexpected, "shape_mismatches": shapes,
            "tensors": len(state), "embedded_lora_tensors": len(adapters),
            "lora_source": "lora.safetensors; embedded copies are not applied twice",
        })
        if missing or unexpected or shapes:
            raise RuntimeError("Incomplete Transformer load; see transformer_load.json")
        return model

    def checked_lora(self, file):
        result = original_lora(self, file)
        record = {"missing_keys": list(result.missing_keys), "unexpected_keys": list(result.unexpected_keys),
                  "modules": len(self.unet_loras), "tensors": len(self.state_dict())}
        write_json(output / "lora_load.json", record)
        if (record["missing_keys"] or record["unexpected_keys"]
                or record["modules"] != defaults["lora_modules"] or record["tensors"] != defaults["lora_tensors"]):
            raise RuntimeError("Incomplete LoRA load; see lora_load.json")
        return result

    Wan2_2Transformer3DModel.from_pretrained = classmethod(checked_transformer)
    LoRANetwork.load_weights = checked_lora
    runpy.run_path(str(root / "runtime/deployment/run_stage2_from_snapshot.py"), run_name="__main__")


if __name__ == "__main__":
    main()
