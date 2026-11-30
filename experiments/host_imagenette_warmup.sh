#!/usr/bin/env bash
# tmux supervises one exclusive Slurm job per host, with exact slice requeue.
set -euo pipefail
export WB_ROOT=/Data/anas-imagenette-20261125
export WB_REPO="${WB_REPO:?Set isolated source directory}"
export WB_TARGET="${WB_TARGET:?Set target index}"
export WB_NODE="${WB_NODE:?Set selected node}"
export WB_OUTPUT="$WB_ROOT/target-$WB_TARGET"
export WB_PYTHON="$WB_ROOT/venv/bin/python"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
mkdir -p "$WB_OUTPUT/scheduler"
cd "$WB_REPO"

mirror() {
    destination="$WB_REPO/artifacts/imagenette-two-targets/target-$WB_TARGET"
    mkdir -p "$destination"
    for name in status.json results.json comparison.csv manifest.json frozen.json cases.json source-ready.json preflight.json; do
        if [[ -f "$WB_OUTPUT/$name" ]]; then
            cp "$WB_OUTPUT/$name" "$destination/$name.tmp"
            mv "$destination/$name.tmp" "$destination/$name"
        fi
    done
}

if [[ "${1:-}" == worker ]]; then
    if [[ ! -f "$WB_OUTPUT/preflight.json" ]]; then
        srun --nodes=1 --ntasks=1 --cpus-per-task=4 --exact "$WB_PYTHON" -u \
            experiments/verify_imagenette_gpu.py --data "$WB_ROOT/data" \
            --output "$WB_OUTPUT" --target-index "$WB_TARGET"
    fi
    set +e
    srun --nodes=1 --ntasks=1 --cpus-per-task=4 --exact "$WB_PYTHON" -u \
        experiments/run_imagenette_warmup.py --data "$WB_ROOT/data" \
        --output "$WB_OUTPUT" --target-index "$WB_TARGET" --slice-seconds 6600
    code=$?
    set -e
    printf '%s\n' "$code" > "$WB_OUTPUT/scheduler/$SLURM_JOB_ID.python-exit"
    if [[ "$code" == 75 ]]; then
        echo 'Checkpoint saved. Requeueing the same experiment allocation.'
        scontrol requeue "$SLURM_JOB_ID"
        exit 0
    fi
    exit "$code"
fi

if [[ "${1:-}" == controller ]]; then
    exec 9>"$WB_OUTPUT/controller.lock"
    flock -n 9 || { echo 'This experiment already has a controller.'; exit 1; }
    [[ -f "$WB_ROOT/setup-ready" ]] || { echo 'Host preparation is incomplete.'; exit 1; }
    job=$(sbatch --parsable --job-name="wb-imagenette-$WB_TARGET" --partition=SallesInfo \
        --nodelist="$WB_NODE" --exclusive --nodes=1 --ntasks=1 --cpus-per-task=4 \
        --mem=24G --time=02:00:00 --requeue --signal=USR1@300 --export=ALL \
        --open-mode=append --output="$WB_OUTPUT/scheduler/training-%j.log" \
        "$WB_REPO/experiments/host_imagenette_warmup.sh" worker)
    job=${job%%;*}
    printf '%s\n' "$job" > "$WB_OUTPUT/scheduler/job-id"
    echo "Submitted target $WB_TARGET on $WB_NODE as job $job"
    while squeue -h -j "$job" 2>/dev/null | grep -q .; do
        mirror
        if [[ -f "$WB_OUTPUT/status.json" ]]; then
            "$WB_PYTHON" -c 'import json,sys; s=json.load(open(sys.argv[1])); print({k:s[k] for k in ("phase","condition","epoch","processed","restart","iteration","updated_utc") if k in s},flush=True)' "$WB_OUTPUT/status.json"
        else
            squeue -h -j "$job" -o '%i %T %N %R'
        fi
        sleep 30
    done
    mirror
    sacct -j "$job" --format=JobID,State,Elapsed,ExitCode -n
    echo "Scheduler job ended. Final report: $WB_OUTPUT/results.json"
    exit 0
fi

if [[ "${1:-}" != start ]]; then echo 'Usage: ... host_imagenette_warmup.sh start'; exit 2; fi
tmux -L wb-imagenette-20261125 new-session -d -s "target-$WB_TARGET" \
    "export WB_REPO='$WB_REPO' WB_TARGET='$WB_TARGET' WB_NODE='$WB_NODE'; cd '$WB_REPO'; bash experiments/host_imagenette_warmup.sh controller 2>&1 | tee -a '$WB_OUTPUT/controller.log'"
