"""Original BEVHeight with an explicit four-camera vehicle adaptation."""


def adapter(*, training=False):
    from ..bevheight_plus.inputs import HeightAdapter
    from ..common.model_profiles import profile

    return HeightAdapter("bevheight", profile("bevheight").policy(), training=training)


def model_config():
    from .runtime import configuration

    return configuration()
