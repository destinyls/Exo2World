"""Retired adapters cannot be fetched, packaged or launched by current entrypoints."""

import importlib
import json
import tarfile
from pathlib import Path

import pytest

from tasks.occupancy_prediction.common.formal import validate_config
from tasks.occupancy_prediction.common.runtime import build_adapter
from tasks.occupancy_prediction.tests.test_formal import config
from tasks.occupancy_prediction.tools import fetch_sources, package

TASK = Path(__file__).resolve().parents[1]
MODELS = ("surroundocc", "tpvformer", "stcocc", "fbocc", "gaussianformer",
          "sparseocc", "occformer", "panoocc", "cotr", "opus")


def test_flashocc_is_removed_and_cannot_start(tmp_path):
    sources = json.loads((TASK / "sources.json").read_text())
    assert set(sources) == set(MODELS)
    assert not (TASK / "flashocc").exists()
    with pytest.raises(ValueError, match="Unknown occupancy model"):
        build_adapter("flashocc", tmp_path, device="cpu")
    with pytest.raises(ValueError, match="authorized"):
        validate_config(dict(config.__wrapped__(tmp_path), model="flashocc"))


@pytest.mark.parametrize("name", MODELS)
def test_remaining_adapters_import_without_flashocc(name):
    module = importlib.import_module(f"tasks.occupancy_prediction.{name}.adapter")
    assert callable(module.Adapter)


def test_fetch_rejects_retired_model_before_download(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["fetch", "--output", str(tmp_path / "upstream"),
                                    "--models", "flashocc"])
    with pytest.raises(SystemExit) as error:
        fetch_sources.main()
    assert error.value.code == 2
    assert not (tmp_path / "upstream").exists()


def test_packages_exclude_retired_source(tmp_path, monkeypatch):
    output = tmp_path / "adapters.tar.gz"
    argv = ["package", "--upstream", str(tmp_path / "upstream"), "--output", str(output),
            "--adapters-only", "--models"]
    monkeypatch.setattr("sys.argv", argv + ["flashocc"])
    with pytest.raises(ValueError, match="Unknown models"):
        package.main()
    assert not output.exists()
    monkeypatch.setattr("sys.argv", argv + list(MODELS))
    package.main()
    with tarfile.open(output) as archive:
        names = archive.getnames()
        manifest = json.load(archive.extractfile("source_manifest.json"))
    assert set(manifest["sources"]) == set(MODELS)
    assert not any("/flashocc/" in name for name in names)
    for name in MODELS:
        assert f"tasks/occupancy_prediction/{name}/adapter.py" in names
