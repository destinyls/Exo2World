PYTHON ?= python3

.PHONY: help check readiness test test-model lint package

help:
	@printf '%s\n' \
	  'make check       Run public-repository checks and lightweight tests' \
	  'make readiness   Run source, link, privacy, and syntax checks' \
	  'make test        Run dependency-free repository tests' \
	  'make test-model  Run model-side tests (requires PyTorch dependencies)' \
	  'make lint        Run Ruff on maintained public entrypoints' \
	  'make package     Build the occ_render source distribution and wheel'

check: readiness test

readiness:
	$(PYTHON) scripts/check_open_source_readiness.py

test:
	$(PYTHON) -m unittest discover -s tests -v

test-model:
	$(PYTHON) -m unittest discover -s occ_render/tests -v

lint:
	ruff check \
	  scripts/check_open_source_readiness.py \
	  tests \
	  occ_render/data_processing/audit_condition_dataset.py \
	  occ_render/data_processing/nuscenes_api_index.py \
	  occ_render/data_processing/prepare_condition_dataset.py \
	  occ_render/data_processing/refine_occ005/exo2world_geometry.py \
	  occ_render/data_processing/render_single_frame_box_gaussian.py \
	  occ_render/data_processing/render_single_frame_occ_gaussian.py \
	  occ_render/examples/wan2.2_fun/predict_occ_side_adapter.py \
	  occ_render/scripts/wan2.2_fun/audit_vae_roundtrip.py \
	  occ_render/videox_fun/utils/detail_refinement.py

package:
	$(PYTHON) -m build occ_render
