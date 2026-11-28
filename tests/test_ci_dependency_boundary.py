"""Integrated CPU tests declare Torch; accelerator environments remain separate."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_cpu_ci_declares_torch_for_integrated_model_contracts():
    requirements = (ROOT / "requirements-test-model.txt").read_text()
    assert "torch==" in requirements
    assert "-r requirements-dev.txt" in requirements
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    assert ci.count("pip install -r requirements-test-model.txt") == 2
    assert ci.count("https://download.pytorch.org/whl/cpu") == 2


def test_make_targets_and_ci_share_test_boundary():
    make = (ROOT / "Makefile").read_text()
    assert "pytest tests --ignore=tests/model" in make
    assert "pytest tests/model occ_render/tests" in make
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    assert ci.count("make test PYTHON=python") == 2
    assert "make test-model PYTHON=python" in ci
    assert len(list((ROOT / "tests/model").glob("test_*.py"))) >= 6
