#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$WB_ROOT/deps:$WB_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
# torch_shm_manager uses Unix sockets; keep their paths below the OS limit.
export TMPDIR="/tmp/wbhi-$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
cd "$WB_ROOT/code"
set +e
if [[ "$WB_METHOD" == brew ]]; then
    "$WB_ROOT/venv/bin/python" -u brew_imagenette_study20.py --root "$WB_ROOT" --case "$WB_CASE" --slice-seconds 6600
else
    "$WB_ROOT/venv/bin/python" -u run_imagenette_lastgc20_cap1.py --root "$WB_ROOT" --case "$WB_CASE" --method "$WB_METHOD" --slice-seconds 6600
fi
code=$?
set -e
if [[ "$code" == 75 ]]; then
    if [[ -e "$WB_ROOT/STOP_REQUESTED" ]]; then exit 0; fi
    echo 'Saved exact training state or brewing restart boundary; continuing in a fresh allocation.'
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
if [[ "$code" != 0 ]]; then
    export WB_EXIT_CODE="$code"
    python3 -c 'import json,os,pathlib; p=pathlib.Path(os.environ["WB_ROOT"])/("case%02d"%int(os.environ["WB_CASE"]))/os.environ["WB_METHOD"]/"status.json"; p.parent.mkdir(parents=True,exist_ok=True); d=json.loads(p.read_text()) if p.exists() else {}; d.update(worker_exit=int(os.environ["WB_EXIT_CODE"])); d["phase"]=d.get("phase") if d.get("phase")=="numerical_failure" else "failed"; t=p.with_suffix(".tmp"); t.write_text(json.dumps(d,indent=2)+"\n"); t.replace(p)'
fi
python3 manage_imagenette_lastgc20_cap1.py snapshot --root "$WB_ROOT" > "$WB_ROOT/comparison-host.json" || true
exit "$code"
