from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

OCC_RENDER_ROOT = Path(__file__).resolve().parents[1]
if str(OCC_RENDER_ROOT) not in sys.path:
    sys.path.insert(0, str(OCC_RENDER_ROOT))

try:
    import torch

    from videox_fun.pipeline.pipeline_wan_fun_control import WanFunControlPipeline
except ImportError:
    torch = None
    WanFunControlPipeline = None


@unittest.skipIf(
    WanFunControlPipeline is None,
    "pipeline inference dependencies are not installed",
)
class PromptCameraContractTest(unittest.TestCase):
    class DummyTokenizer:
        def __call__(self, prompt, **kwargs):
            batch_size = len(prompt)
            input_ids = torch.arange(4).repeat(batch_size, 1)
            attention_mask = torch.tensor(
                [[1, 1, 0, 0] if index == 0 else [1, 1, 1, 0] for index in range(batch_size)]
            )
            return types.SimpleNamespace(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

        def batch_decode(self, _tokens):
            return []

    class DummyTextEncoder:
        dtype = torch.float32 if torch is not None else None

        def __call__(self, input_ids, attention_mask):
            del attention_mask
            return (input_ids.unsqueeze(-1).float(),)

    def test_prompt_embeddings_match_camera_count(self) -> None:
        pipeline = types.SimpleNamespace(
            _execution_device=torch.device("cpu"),
            tokenizer=self.DummyTokenizer(),
            text_encoder=self.DummyTextEncoder(),
        )

        embeddings = WanFunControlPipeline._get_t5_prompt_embeds(
            pipeline,
            prompt=["short", "long"],
            num_videos_per_prompt=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        self.assertEqual(8, len(embeddings))
        self.assertEqual([2, 2, 2, 2, 3, 3, 3, 3], [item.shape[0] for item in embeddings])


if __name__ == "__main__":
    unittest.main()
