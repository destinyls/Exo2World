"""BEVHeight++ vehicle-side integration; native code is isolated per process."""


def adapter(*, training=False):
    from ..common.model_profiles import profile
    from .inputs import HeightAdapter

    return HeightAdapter("bevheight_plus", profile("bevheight_plus").policy(), training=training)


def model_config():
    from .runtime import configuration

    return configuration()
