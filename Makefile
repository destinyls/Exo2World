PYTHON ?= python3
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: help check readiness test test-model test-detection test-e2e test-occupancy lint

help:
	@printf '%s\n' \
	  'make check       Run public-repository checks and lightweight tests' \
	  'make readiness   Run source, link, privacy, and syntax checks' \
	  'make test        Run lightweight CPU repository tests' \
	  'make test-model  Run model-side tests (requires PyTorch dependencies)' \
	  'make test-detection Run shared detection and adapter CPU regressions' \
	  'make test-e2e   Run E2E registry, batch and compatibility regressions' \
	  'make test-occupancy Run Occupancy CPU contracts and adapter tests' \
	  'make lint        Run Ruff on maintained public entrypoints'

check: readiness test lint

readiness:
	$(PYTHON) scripts/check_open_source_readiness.py

test:
	$(PYTHON) -m pytest tests --ignore=tests/model -q -p no:cacheprovider

test-model:
	$(PYTHON) -m pytest tests/model occ_render/tests tasks/detection_3d/common/tests tasks/detection_3d/bevdepth/tests -q -p no:cacheprovider

test-detection:
	$(PYTHON) -m pytest tasks/detection_3d/common/tests tasks/detection_3d/bevdepth/tests -q -p no:cacheprovider

test-occupancy:
	$(PYTHON) -m pytest tasks/occupancy_prediction/tests -q -p no:cacheprovider

test-e2e:
	$(PYTHON) -m pytest tests/test_e2e_batch.py tests/test_e2e_momad.py tests/test_e2e_native.py tests/test_e2e_pipeline.py tests/test_source_layout.py tests/test_model_modules.py tests/test_sparsedrive_map_free.py -q -p no:cacheprovider

lint:
	$(PYTHON) -m ruff check --no-cache \
	  scripts/check_open_source_readiness.py \
	  scripts/export_source_release.py \
	  scripts/export_vendor_sources.py \
	  scripts/source_layout.py \
	  tasks/e2e/batch.py \
	  tasks/detection_3d/campaign.py \
	  tasks/detection_3d/campaign_config.py \
	  tasks/detection_3d/common/source_identity.py \
	  tasks/detection_3d/common/sampling.py \
	  tasks/detection_3d/common/evaluation.py \
	  tasks/detection_3d/bevdepth/sampling.py \
	  tasks/detection_3d/bevformer/evaluation.py \
	  tasks/detection_3d/migrations \
	  tasks/detection_3d/sparsebev/repair.py \
	  tasks/detection_3d/bevdepth/decode_repair.py \
	  scripts/reproduction \
	  data_tools \
	  tasks/e2e/diffusiondrive/smoke.py \
	  tasks/video_generation/occ_render/smoke.py \
	  tasks/detection_3d/bevformer/qualify.py \
	  scripts/diffusiondrive_formal_protocol.py \
	  scripts/run_diffusiondrive_formal_parallel.py \
	  scripts/prepare_virtual_conditions.py \
	  tests \
	  occ_render/__init__.py \
	  occ_render/data_processing/audit_condition_dataset.py \
	  occ_render/data_processing/condition_metadata.py \
	  occ_render/data_processing/export_generated_rgb_nuscenes.py \
	  occ_render/data_processing/generated_rgb_nuscenes.py \
	  occ_render/data_processing/inference_quality.py \
	  occ_render/data_processing/nuscenes_api_index.py \
	  occ_render/data_processing/prepare_condition_dataset.py \
	  occ_render/data_processing/refine_occ005/exo2world_geometry.py \
	  occ_render/data_processing/render_single_frame_box_gaussian.py \
	  occ_render/data_processing/render_single_frame_occ_gaussian.py \
	  occ_render/data_processing/select_inference_candidate.py \
	  occ_render/data_processing/validate_generated_rgb_nuscenes.py \
	  occ_render/scripts/wan2.2_fun/audit_vae_roundtrip.py \
	  occ_render/tests/test_generated_rgb_nuscenes_export.py \
	  occ_render/tests/test_inference_quality.py \
	  occ_render/videox_fun/utils/detail_refinement.py
