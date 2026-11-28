"""Adapter safety and native recipe handoffs; no production data or GPU use."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from data_tools.occupancy import cli


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    source = tmp_path / "authorized source"
    recipe = source / "dataset_build/Makefile"
    recipe.parent.mkdir(parents=True)
    # Test-only recipe exercises delegation; it is not a replacement OCC algorithm.
    recipe.write_text('sample-input:\n\t@printf done > "$(BUILD_ROOT)/marker"\n'
                      'gt-select:\n\t@exit 7\n'
                      'map-check:\n\t@printf checked\n')
    lock = tmp_path / "source.json"
    lock.write_text(json.dumps({"files": {"dataset_build/Makefile": cli.digest(recipe)}}))
    monkeypatch.setattr(cli, "SOURCE_LOCK", lock)
    raw = tmp_path / "raw data"
    raw.mkdir()
    (raw / "keep.txt").write_text("untouched")
    build = tmp_path / "new output"
    common = ["--source-root", str(source), "--raw-root", str(raw),
              "--build-root", str(build), "--static-map", str(raw / "map.npy"),
              "--scene", "scene001", "--python", sys.executable]
    return source, raw, build, common


def replace(args, option, value):
    result = list(args)
    result[result.index(option) + 1] = str(value)
    return result


def test_targets_do_not_need_source(capsys):
    assert cli.main(["targets"]) == 0
    assert "virtual-export" in capsys.readouterr().out


def test_source_tamper_is_rejected(workspace):
    source, _, _, common = workspace
    assert cli.check_source(source)["checked_files"] == 1
    (source / "dataset_build/Makefile").write_text("changed")
    with patch.object(subprocess, "run") as run:
        assert cli.main(["plan", "gt-select", *common]) == 2
        run.assert_not_called()


def test_source_symlink_is_rejected(workspace):
    source, raw, _, _ = workspace
    recipe = source / "dataset_build/Makefile"
    recipe.unlink()
    recipe.symlink_to(raw / "keep.txt")
    with pytest.raises(ValueError, match="symlink"):
        cli.check_source(source)


@pytest.mark.parametrize("char", ['$', '`', '"', '\\', '\n', '\r', '\x00'])
def test_native_make_expansion_characters_are_rejected(char):
    with pytest.raises(ValueError, match="expansion"):
        cli.safe_value("name" + char + "test")


def test_make_environment_cannot_override_protocol(workspace, monkeypatch):
    source, _, _, common = workspace
    for key in ("MAKEFLAGS", "GNUMAKEFLAGS", "MAKEFILES", "MFLAGS", "MAKEOVERRIDES"):
        monkeypatch.setenv(key, "unexpected.mk")
    monkeypatch.setenv("CALIB_SPLITS", "test")
    args = cli.parser().parse_args(["plan", "gt-export", *common])
    _, _, binding, command, env = cli.prepare(args)
    assert "-n" in command
    assert "CALIB_SPLITS=train" in command
    assert all(key not in env for key in ("MAKEFLAGS", "GNUMAKEFLAGS", "MAKEFILES", "MFLAGS", "MAKEOVERRIDES"))
    assert env["PYTHONPATH"] == str(source)
    assert binding["variables"]["WORKERS"] == "1"


def test_python_venv_symlink_is_not_resolved(workspace, tmp_path):
    _, _, _, common = workspace
    python = tmp_path / "venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    args = cli.parser().parse_args(["plan", "gt-export", *replace(common, "--python", python)])
    assert cli.prepare(args)[2]["variables"]["PYTHON"] == str(python)


@pytest.mark.parametrize("where", ["raw", "source", "ancestor", "home", "symlink"])
def test_output_protection(workspace, tmp_path, where):
    source, raw, _, common = workspace
    link = tmp_path / "link"
    link.symlink_to(raw, target_is_directory=True)
    destination = {"raw": raw / "output", "source": source / "output", "ancestor": tmp_path,
                   "home": Path.home() / "output", "symlink": link / "output"}[where]
    with patch.object(subprocess, "run") as run:
        assert cli.main(["run", "sample-input", "--execute", *replace(common, "--build-root", destination)]) == 2
        run.assert_not_called()
    assert (raw / "keep.txt").read_text() == "untouched"


def test_external_calibration_is_read_only(workspace):
    _, raw, _, common = workspace
    external = raw / "calibration.json"
    args = cli.parser().parse_args(["plan", "virtual-calibrate", *common, "--calibration", str(external)])
    with pytest.raises(ValueError, match="read-only"):
        cli.prepare(args)
    args.target = "virtual-export"
    assert cli.prepare(args)[2]["variables"]["CALIBRATION"] == str(external)


def test_run_requires_explicit_execution(workspace):
    _, _, build, common = workspace
    assert cli.main(["run", "sample-input", *common]) == 2
    assert not build.exists()


def test_plan_is_read_only_and_accepts_spaces(workspace):
    _, raw, build, common = workspace
    assert cli.main(["plan", "sample-input", *common]) == 0
    assert not build.exists()
    assert (raw / "keep.txt").read_text() == "untouched"


def test_execution_binds_inputs_preserves_logs_and_refuses_replay(workspace):
    _, raw, build, common = workspace
    assert cli.main(["run", "sample-input", "--execute", *common]) == 0
    receipt = build / ".occupancy-build/sample-input.json"
    before = receipt.read_bytes()
    assert json.loads(before)["returncode"] == 0
    assert (build / "marker").read_text() == "done"
    assert cli.main(["run", "sample-input", "--execute", *common]) == 2
    assert receipt.read_bytes() == before
    assert cli.main(["run", "map-check", "--execute", *replace(common, "--scene", "changed")]) == 2
    assert not (build / ".occupancy-build/map-check.json").exists()
    assert cli.main(["run", "map-check", "--execute", *common]) == 0
    assert (raw / "keep.txt").read_text() == "untouched"


def test_failure_receipt_and_lock(workspace):
    _, _, build, common = workspace
    assert cli.main(["run", "gt-select", "--execute", *common]) != 0
    record = json.loads((build / ".occupancy-build/gt-select.json").read_text())
    assert record["status"] == "failed" and record["returncode"] != 0
    lock = build / ".occupancy-build.lock"
    assert not lock.exists()
    lock.write_text("another process")
    assert cli.main(["run", "map-check", "--execute", *common]) == 2
    assert lock.read_text() == "another process"
    assert not (build / ".occupancy-build/map-check.json").exists()


def test_existing_unowned_output_is_not_adopted(workspace):
    _, _, build, common = workspace
    build.mkdir()
    (build / "keep.txt").write_text("existing experiment")
    assert cli.main(["run", "sample-input", "--execute", *common]) == 2
    assert list(build.iterdir()) == [build / "keep.txt"]


def test_published_source_manifest_contains_hashes_not_private_payloads():
    manifest = json.loads((Path(cli.__file__).with_name("source_manifest.json")).read_text())
    assert manifest["redistributed"] is False
    assert "dataset_build/Makefile" in manifest["files"]
    for name, sha in manifest["files"].items():
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        assert len(bytes.fromhex(sha)) == hashlib.sha256().digest_size


@pytest.mark.skipif(not os.environ.get("OCC_SOURCE_ROOT"), reason="Authorized V2X-Real snapshot is not bundled")
def test_authorized_native_export_handoffs(tmp_path):
    source = Path(os.environ["OCC_SOURCE_ROOT"])
    raw = tmp_path / "raw data"
    raw.mkdir()
    build = tmp_path / "new output"
    for target in cli.TARGETS:
        args = cli.parser().parse_args(["plan", target, "--source-root", str(source),
                                       "--raw-root", str(raw), "--build-root", str(build),
                                       "--static-map", str(raw / "map.npy"), "--scene", "scene001"])
        cwd, _, _, argv, env = cli.prepare(args)
        result = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=20)
        assert result.returncode == 0, result.stderr
        if target in ("gt-export", "virtual-export"):
            for token in ("--voxel-size 0.1", "--additional-voxel-sizes 0.2", "--generation-mode hull", "--export-fps 10"):
                assert token in result.stdout
        if target == "virtual-export":
            assert "stage2_6_pose_qc_gate/anchors.jsonl" in result.stdout
            assert "stage2_anchors/trajectory_contexts.jsonl" in result.stdout
        assert not build.exists()


def test_gnu_make_is_available():
    assert shutil.which("make"), "Install GNU Make for adapter integration tests"
