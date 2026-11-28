"""PolarFormer integration; imports do not register upstream plugins."""

from tasks.detection_3d.common.model_profiles import profile
from tasks.detection_3d.common.multiview_inputs import MultiViewAdapter

MODEL_NAME = "polarformer"


def adapter(*, training=False):
    return MultiViewAdapter(MODEL_NAME, profile(MODEL_NAME).policy(), training=training)


def model_config():
    from tasks.detection_3d.common.upstream_runtime import configuration

    return configuration(MODEL_NAME)

