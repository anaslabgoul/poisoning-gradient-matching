#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$WB_ROOT/deps:$WB_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$WB_ROOT/runtime-tmp/job-$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
cd "$WB_ROOT/code"
set +e
"$WB_ROOT/venv/bin/python" -u run_imagenette_gc14.py --root "$WB_ROOT" \
    --case "$WB_CASE" --slice-seconds 6600
code=$?
set -e
python3 compare_imagenette_gc14.py --root "$WB_ROOT" --output "$WB_ROOT/comparison-host.json" || true
if [[ "$code" == 75 ]]; then
    echo 'Exact training checkpoint saved; continuing in a fresh allocation.'
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
if [[ "$code" != 0 ]]; then
    export WB_EXIT_CODE="$code"
    python3 -c 'import json,os,pathlib; p=pathlib.Path(os.environ["WB_ROOT"])/("case%02d"%int(os.environ["WB_CASE"]))/"status.json"; p.parent.mkdir(exist_ok=True); d=json.loads(p.read_text()) if p.exists() else {}; d.update(phase="failed",worker_exit=int(os.environ["WB_EXIT_CODE"])); t=p.with_suffix(".tmp"); t.write_text(json.dumps(d,indent=2)+"\n"); t.replace(p)'
fi
exit "$code"
