import hashlib
import json
from pathlib import Path

import pytest

from scripts.reproduction import assets


def package():
    return dict(access="authorization_required", kind="experiment_checkpoint",
                repository="owner/private", repo_type="dataset", revision="pinned",
                remote_prefix="Checkpoints/example", training_state_included=False,
                files=[dict(name="model.pth", bytes=3, sha256=hashlib.sha256(b"abc").hexdigest())])


def test_catalog_covers_all_readmes_and_assets():
    catalog = assets.load_catalog()
    assert len(catalog["models"]) == 27
    assert sum(a["kind"] == "experiment_checkpoint" for a in catalog["assets"].values()) == 22
    for model in catalog["models"].values():
        assert (assets.ROOT / model["readme"]).is_file()
        for key in [model["initialization"], *model["datasets"], *model["checkpoints"]]:
            assert key in catalog["assets"]
    for item in catalog["assets"].values():
        if item["kind"] == "experiment_checkpoint":
            assert item["training_state_included"] is False
            assert {f["name"] for f in item["files"]} >= {
                "model.pth", "README.md", "config.json", "metrics.json", "release.json", "SHA256SUMS"}


@pytest.mark.parametrize("name", ["", ".", "../a", "/a", "a/../b", "a\\b", "a//b", "a/./b"])
def test_unsafe_path_rejected(name):
    with pytest.raises(ValueError):
        assets.safe_relative(name)


def test_private_requires_explicit_opt_in(tmp_path):
    output = tmp_path / "download"
    with pytest.raises(ValueError, match="Private asset"):
        assets.fetch(package(), output)
    assert not output.exists()


def test_existing_output_not_overwritten(tmp_path):
    (tmp_path / "keep").write_text("preserve")
    with pytest.raises(ValueError, match="new absolute"):
        assets.fetch(package(), tmp_path, allow_private=True)
    assert (tmp_path / "keep").read_text() == "preserve"


def test_fetch_private_allowlist_and_hash(tmp_path):
    cached = tmp_path / "cached"
    cached.write_bytes(b"abc")

    class FakeAPI:
        def download_file(self, **kwargs):
            assert kwargs["revision"] == "immutable"
            assert kwargs["file_path"] == "Checkpoints/example/model.pth"
            return cached

    output = tmp_path / "new"
    result = assets.fetch(package(), output, api=FakeAPI(), allow_private=True, revision="immutable")
    assert result["status"] == "verified"
    assert result["training_state_included"] is False
    assert json.loads((output / "asset_receipt.json").read_text()) == result
    (output / "model.pth").write_bytes(b"abd")
    with pytest.raises(ValueError, match="checksum mismatch"):
        assets.verify(package(), output)


def test_verify_rejects_symlink(tmp_path):
    cached = tmp_path / "cached"
    cached.write_bytes(b"abc")
    (tmp_path / "model.pth").symlink_to(cached)
    with pytest.raises(ValueError, match="unsafe asset"):
        assets.verify(package(), tmp_path)


def test_unpinned_public_digest_not_reported_verified(tmp_path):
    (tmp_path / "weights.pth").write_bytes(b"abc")
    result = assets.verify({"filename": "weights.pth"}, tmp_path)
    assert result["status"] == "downloaded_digest_recorded"
    assert not result["files"][0]["pinned_digest_checked"]


def test_sdk_error_redacted(tmp_path):
    class FakeAPI:
        def download_file(self, **kwargs):
            raise ValueError("sensitive signed URL must not be echoed")

    output = tmp_path / "new"
    with pytest.raises(RuntimeError) as error:
        assets.fetch(package(), output, api=FakeAPI(), allow_private=True)
    assert "sensitive" not in str(error.value)
    receipt = (output / "asset_receipt.json").read_text()
    assert "sensitive" not in receipt
    assert json.loads(receipt)["status"] == "failed"


def test_dataset_requires_complete_marker_and_defers_integrity(tmp_path):
    marker = tmp_path / "completion.json"
    marker.write_text(json.dumps(dict(status="complete", archives=[dict(file="part.tar")])))
    dataset = dict(access="authorization_required", kind="dataset", repository="owner/private",
                   repo_type="dataset", revision="pinned", remote_prefix="Dataset/example")

    class FakeAPI:
        calls = []

        def download_file(self, **kwargs):
            return marker

        def download_repo(self, **kwargs):
            self.calls.append(kwargs)

    api = FakeAPI()
    result = assets.fetch(dataset, tmp_path / "new", allow_private=True, api=api)
    assert result["status"] == "downloaded_pending_restore_verification"
    assert api.calls[0]["allow_patterns"][-1] == "Dataset/example/archives/*.tar"
    marker.write_text('{"status":"incomplete"}')
    with pytest.raises(RuntimeError):
        assets.fetch(dataset, tmp_path / "other", allow_private=True, api=api)
    assert len(api.calls) == 1


def test_model_init_mapping_is_explicit():
    catalog = assets.load_catalog()
    assert catalog["models"]["occformer"]["initialization"] == "resnet50_v1"
    assert catalog["models"]["law"]["initialization"] == "swin_tiny_imagenet"
    assert catalog["models"]["gaussianad"]["initialization"] == "resnet101_imagenet"


def test_runtime_interpreter_preserves_venv_symlink(tmp_path):
    import sys

    from tasks.occupancy_prediction.tools.train_campaign import runtime_command

    link = tmp_path / "venv-python"
    link.symlink_to(sys.executable)
    assert runtime_command(tmp_path, "surroundocc", link) == [str(link)]
    assert runtime_command(tmp_path, "gaussianformer") == [
        "bash", str(tmp_path / "tasks/occupancy_prediction/tools/gaussian_runtime.sh")]
    with pytest.raises(ValueError, match="absolute"):
        runtime_command(tmp_path, "surroundocc", Path("relative"))
