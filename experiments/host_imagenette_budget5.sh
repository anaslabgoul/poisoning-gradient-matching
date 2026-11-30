#!/usr/bin/env bash
set -euo pipefail
export WB_ROOT=/Data/anas-imagenette-budget5-20261126
export WB_REPO="${WB_REPO:?Set isolated checkout}"
export WB_TARGET="${WB_TARGET:?Set target index}"
export WB_NODE="${WB_NODE:?Set selected host}"
export WB_OUTPUT="$WB_ROOT/target-$WB_TARGET"
export WB_DATA=/Data/anas-imagenette-20261125/data
export WB_PYTHON=/Data/anas-imagenette-20261125/venv/bin/python
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
mkdir -p "$WB_OUTPUT/scheduler"
cd "$WB_REPO"

mirror() {
    destination="$WB_REPO/artifacts/imagenette-budget5/target-$WB_TARGET"
    mkdir -p "$destination"
    for name in status.json results.json manifest.json frozen.json cases.json source-ready.json preflight.json reused-source.json; do
        if [[ -f "$WB_OUTPUT/$name" ]]; then
            cp "$WB_OUTPUT/$name" "$destination/$name.tmp"
            mv "$destination/$name.tmp" "$destination/$name"
        fi
    done
}

if [[ "${1:-}" == worker ]]; then
    ln -sfn "$WB_OUTPUT/scheduler/training-$SLURM_JOB_ID.log" "$WB_OUTPUT/training.log"
    if [[ ! -f "$WB_OUTPUT/preflight.json" ]]; then
        srun --nodes=1 --ntasks=1 --cpus-per-task=4 --exact "$WB_PYTHON" -u \
            experiments/verify_imagenette_budget5_gpu.py --data "$WB_DATA" \
            --output "$WB_OUTPUT" --target-index "$WB_TARGET"
    fi
    set +e
    srun --nodes=1 --ntasks=1 --cpus-per-task=4 --exact "$WB_PYTHON" -u \
        experiments/run_imagenette_budget5.py --data "$WB_DATA" --output "$WB_OUTPUT" \
        --target-index "$WB_TARGET" --slice-seconds 6600
    code=$?
    set -e
    printf '%s\n' "$code" > "$WB_OUTPUT/scheduler/$SLURM_JOB_ID.python-exit"
    if [[ "$code" == 75 ]]; then
        echo 'Saved continuation state; requeueing this target.'
        scontrol requeue "$SLURM_JOB_ID"
        exit 0
    fi
    exit "$code"
fi

if [[ "${1:-}" == controller ]]; then
    exec 9>"$WB_OUTPUT/controller.lock"
    flock -n 9 || { echo 'This target already has a controller.'; exit 1; }
    [[ -f "$WB_DATA/cache/train-uint8.npy" ]] || { echo 'Missing cached Imagenette data.'; exit 1; }
    job=$(sbatch --parsable --job-name="wb-budget5-$WB_TARGET" --partition=SallesInfo \
        --nodelist="$WB_NODE" --exclusive --nodes=1 --ntasks=1 --cpus-per-task=4 \
        --mem=24G --time=02:00:00 --requeue --signal=USR1@300 --export=ALL \
        --open-mode=append --output="$WB_OUTPUT/scheduler/training-%j.log" \
        "$WB_REPO/experiments/host_imagenette_budget5.sh" worker)
    job=${job%%;*}
    printf '%s\n' "$job" > "$WB_OUTPUT/scheduler/job-id"
    echo "Submitted user-settings K1 attack target $WB_TARGET on $WB_NODE as job $job"
    while squeue -h -j "$job" 2>/dev/null | grep -q .; do
        mirror
        if [[ -f "$WB_OUTPUT/status.json" ]]; then
            "$WB_PYTHON" -c 'import json,sys; s=json.load(open(sys.argv[1])); print({k:s[k] for k in ("phase","condition","seed","epoch","processed","restart","iteration","updated_utc") if k in s},flush=True)' "$WB_OUTPUT/status.json"
        else
            squeue -h -j "$job" -o '%i %T %N %R'
        fi
        sleep 30
    done
    mirror
    echo "Scheduler job ended. Results: $WB_OUTPUT/results.json"
    if [[ -f "$WB_OUTPUT/status.json" ]]; then cat "$WB_OUTPUT/status.json"; fi
    exit 0
fi

if [[ "${1:-}" != start ]]; then echo 'Usage: ... host_imagenette_budget5.sh start'; exit 2; fi
tmux -L wb-imagenette-budget5-20261126 new-session -d -s "target-$WB_TARGET" \
    "export WB_REPO='$WB_REPO' WB_TARGET='$WB_TARGET' WB_NODE='$WB_NODE'; cd '$WB_REPO'; bash experiments/host_imagenette_budget5.sh controller 2>&1 | tee -a '$WB_OUTPUT/controller.log'"
tmux -L wb-imagenette-budget5-20261126 new-window -t "target-$WB_TARGET" -n losses \
    "python3 -u '$WB_REPO/experiments/watch_imagenette_loss.py' --output '$WB_OUTPUT' --epochs 40"
