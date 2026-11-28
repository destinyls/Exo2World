"""VideoGeneration source package, with optional separately installed ComfyUI nodes."""

from importlib.util import find_spec

if find_spec(f"{__name__}.comfyui") is not None:
    from .comfyui.comfyui_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
else:
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
