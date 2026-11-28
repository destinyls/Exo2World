"""Explicit historical experiment migrations; never enabled by default."""

from importlib import import_module

_MIGRATIONS = {
    "polarformer_budget_v1": ("polarformer", "polarformer-continuation-v1"),
    "sparsebev_lr_v1": ("sparsebev", "sparsebev-lr-continuation-v1"),
    "bevdepth_decode_v1": ("bevdepth", "bevdepth-decode-continuation-v1"),
}


def validate_migration(name, state, checkpoint, output, protocol, transition):
    """Dispatch to the frozen validator without relaxing its evidence checks."""
    if name not in _MIGRATIONS:
        raise ValueError(f"Unknown historical migration: {name}")
    model, schema = _MIGRATIONS[name]
    if protocol.get("model") != model or transition.get("schema") != schema:
        raise ValueError("Historical migration model/schema mismatch")
    module = import_module(f"{__name__}.{name}")
    module.validate_parent(state, checkpoint, output, protocol, transition)
