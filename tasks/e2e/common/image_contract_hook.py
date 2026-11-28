"""Native-resolution tensor and full-state guards for the MMCV runners."""
import torch
from e2e_image_protocol import check_model_images, require_checkpoint_protocol
from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class ImageProtocolContractHook(Hook):
    def __init__(self, protocol, parent=None):
        self.protocol, self.parent = protocol, parent

    def before_run(self, runner):
        if runner.iter:
            require_checkpoint_protocol(runner.meta, self.protocol)
        elif self.parent:
            meta = torch.load(self.parent, map_location="cpu", weights_only=False).get("meta", {})
            require_checkpoint_protocol(meta, self.protocol)
        if runner.meta is None:
            runner.meta = {}
        runner.meta["e2e_image_protocol"] = self.protocol
        model = runner.model.module if hasattr(runner.model, "module") else runner.model
        self.handle = model.register_forward_pre_hook(self.check_input, with_kwargs=True)

    def check_input(self, model, args, kwargs):
        check_model_images(kwargs.get("img"), self.protocol)

    def after_run(self, runner):
        self.handle.remove()
