# Contributing

Thank you for improving Exo2World. Contributions should be small enough to
review, reproducible, and explicit about whether they affect data geometry,
training topology, checkpoint compatibility, or visual evaluation.

## Development Setup

```bash
conda create -n exo2world-dev python=3.10 -y
conda activate exo2world-dev
pip install -r occ_render/requirements.txt
pip install -r requirements-dev.txt
pip install -e occ_render
```

Install the CUDA rasterizer only when working on condition rendering.

## Before Opening a Pull Request

```bash
python scripts/check_open_source_readiness.py
python -m unittest discover -s tests -v
python -m unittest discover -s occ_render/tests -v
git diff --check
```

GPU-dependent changes must also include the exact smoke command, hardware,
dataset subset, resolved configuration, and output artifact checks.

## Pull Request Requirements

- Use a focused branch and Conventional Commits.
- Explain the behavioral change and checkpoint compatibility.
- Add or update tests for changed pure-Python logic.
- Update documentation when configuration or data fields change.
- Do not commit data, weights, generated videos, logs, private paths, or secrets.
- Preserve camera order and coordinate-frame invariants unless the change is an
  intentional migration with tests.
- Label results honestly as static validation, engineering smoke, or held-out
  evaluation.

## Code Style

- Python follows PEP 8 and uses type hints for new public functions.
- New configuration containers should prefer immutable dataclasses.
- Use `logging` instead of new debug `print()` calls.
- Shell launchers use `set -euo pipefail` and environment-variable overrides.
- Avoid machine-specific defaults; paths must come from arguments or
  environment variables.

## Reporting Results

Do not include only a loss screenshot. Provide the full configuration, data
split, checkpoint, fixed inference samples, and any metric implementation used
to support the conclusion.
