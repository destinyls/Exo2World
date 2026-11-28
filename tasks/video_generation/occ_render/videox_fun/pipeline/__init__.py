from .pipeline_wan import WanPipeline

from .pipeline_wan_fun_control import WanFunControlPipeline
from .pipeline_wan2_2_fun_control import (
    Wan2_2FunControlPipeline,
    Wan2_2FunInpaintPipeline,
    Wan2_2FunPipeline,
)

import importlib.util

if importlib.util.find_spec("paifuser") is not None:
    # --------------------------------------------------------------- #
    #   Sparse Attention
    # --------------------------------------------------------------- #
    from paifuser.ops import sparse_reset

    WanPipeline.__call__ = sparse_reset(WanPipeline.__call__)
    WanFunControlPipeline.__call__ = sparse_reset(WanFunControlPipeline.__call__)
    Wan2_2FunControlPipeline.__call__ = sparse_reset(Wan2_2FunControlPipeline.__call__)
    Wan2_2FunInpaintPipeline.__call__ = sparse_reset(Wan2_2FunInpaintPipeline.__call__)
    Wan2_2FunPipeline.__call__ = sparse_reset(Wan2_2FunPipeline.__call__)
