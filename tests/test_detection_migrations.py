from types import SimpleNamespace

import pytest

from tasks.detection_3d import migrations


@pytest.mark.parametrize("name,model,schema", [
    ("polarformer_budget_v1", "polarformer", "polarformer-continuation-v1"),
    ("sparsebev_lr_v1", "sparsebev", "sparsebev-lr-continuation-v1"),
    ("bevdepth_decode_v1", "bevdepth", "bevdepth-decode-continuation-v1"),
])
def test_dispatch_preserves_arguments_and_validation_failures(monkeypatch, name, model, schema):
    arguments = ({"step": 6000}, "parent", "child", {"model": model}, {"schema": schema})
    calls = []

    def validate(*args):
        calls.append(args)
        raise ValueError("original evidence gate")

    def load(module):
        assert module == f"tasks.detection_3d.migrations.{name}"
        return SimpleNamespace(validate_parent=validate)

    monkeypatch.setattr(migrations, "import_module", load)
    with pytest.raises(ValueError, match="original evidence gate"):
        migrations.validate_migration(name, *arguments)
    assert calls == [arguments]


@pytest.mark.parametrize("name,model,schema", [
    ("unregistered", "bevdepth", "bevdepth-decode-continuation-v1"),
    ("bevdepth_decode_v1", "sparsebev", "bevdepth-decode-continuation-v1"),
    ("sparsebev_lr_v1", "sparsebev", "bevdepth-decode-continuation-v1"),
])
def test_wrong_model_or_schema_cannot_select_a_validator(monkeypatch, name, model, schema):
    def unexpected_import(_):
        pytest.fail("Must reject before importing a model-specific validator")

    monkeypatch.setattr(migrations, "import_module", unexpected_import)
    with pytest.raises(ValueError, match="Unknown historical|model/schema mismatch"):
        migrations.validate_migration(name, {}, "parent", "child", {"model": model}, {"schema": schema})
