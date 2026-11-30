#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$WB_ROOT/deps${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$WB_ROOT/runtime-tmp/job-$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
cd "$WB_ROOT/code"
exec /Data/anas-imagenette-20261125/venv/bin/python -u run_imagenette_repo60.py \
    --reference "$WB_ROOT/code/reference" --root "$WB_ROOT" --case "$WB_CASE"
