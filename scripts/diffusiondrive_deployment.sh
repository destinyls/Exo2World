#!/usr/bin/env bash
# Source only: deployment values are supplied by the operator, never auto-run.
: "${DD_ROOT:?Set DD_ROOT to a new experiment directory}"
: "${DD_BASE:?Set DD_BASE to the four-camera source/environment directory}"
: "${DD_PRIOR:?Set DD_PRIOR to the runtime provenance directory}"
: "${DD_SIX:?Set DD_SIX to the initializer provenance directory}"
: "${DD_DATASETS:?Set DD_DATASETS to the dataset parent directory}"
: "${DD_IMAGE:?Set DD_IMAGE to the locally installed runtime image}"
: "${DD_NODE_GT:?Set DD_NODE_GT to the GT execution node address}"
: "${DD_NODE_MIXED:?Set DD_NODE_MIXED to the Mixed execution node address}"
: "${DD_RUN_TAG:?Set DD_RUN_TAG to a unique campaign label}"
ROOT=$DD_ROOT
BASE=$DD_BASE
PRIOR=$DD_PRIOR
SIX=$DD_SIX
IMAGE=$DD_IMAGE
export DD_NODE_GT DD_NODE_MIXED DD_DATASETS
