#!/usr/bin/env bash
# Submitted directly as four dependent jobs; no training starts before the barrier.
set -euo pipefail
export WB_REPO="${WB_REPO:?Set immutable followup source directory}"
export WB_CASE_ID="${WB_CASE_ID:?Set global case ID 2..5}"
export WB_TARGET="${WB_TARGET:?Set local target index 0 or 1}"
export WB_PROTOCOL="${WB_PROTOCOL:?Set frozen target-pair protocol}"
export WB_ROOT=/Data/anas-imagenette-budget5-followups-20261126
export WB_OUTPUT="$WB_ROOT/target-$WB_CASE_ID"
export WB_DATA=/Data/anas-imagenette-20261125/data
export WB_PYTHON=/Data/anas-imagenette-20261125/venv/bin/python
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
mkdir -p "$WB_OUTPUT/scheduler"
cd "$WB_REPO"
ln -sfn "$WB_OUTPUT/scheduler/training-$SLURM_JOB_ID.log" "$WB_OUTPUT/training.log"

on_exit() {
    code=$?
    printf '%s\n' "$code" > "$WB_OUTPUT/scheduler/$SLURM_JOB_ID.shell-exit"
    if [[ "$code" != 0 && "${WB_EXPECTED_REQUEUE:-0}" != 1 ]]; then
        export WB_FAILURE_CODE="$code"
        python3 -c 'import json,os,pathlib; p=pathlib.Path(os.environ["WB_OUTPUT"])/"status.json"; old=json.loads(p.read_text()) if p.exists() else {}; old.update(phase="failed",worker_exit=int(os.environ["WB_FAILURE_CODE"]),case_id=int(os.environ["WB_CASE_ID"])); t=p.with_suffix(".failed.tmp"); t.write_text(json.dumps(old,indent=2)+"\n"); t.replace(p)'
    fi
}
trap on_exit EXIT

if [[ ! -f "$WB_OUTPUT/preflight.json" ]]; then
    srun --nodes=1 --ntasks=1 --cpus-per-task=4 --exact "$WB_PYTHON" -u \
        experiments/verify_imagenette_budget5_gpu.py --data "$WB_DATA" --output "$WB_OUTPUT" \
        --target-index "$WB_TARGET" --protocol "$WB_PROTOCOL"
fi
set +e
srun --nodes=1 --ntasks=1 --cpus-per-task=4 --exact "$WB_PYTHON" -u \
    experiments/run_imagenette_budget5.py --data "$WB_DATA" --output "$WB_OUTPUT" \
    --target-index "$WB_TARGET" --protocol "$WB_PROTOCOL" --slice-seconds 6600
code=$?
set -e
printf '%s\n' "$code" > "$WB_OUTPUT/scheduler/$SLURM_JOB_ID.python-exit"
if [[ "$code" == 75 ]]; then
    echo 'Saved exact training state or brewing restart boundary; requeueing this target.'
    export WB_EXPECTED_REQUEUE=1
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
exit "$code"
