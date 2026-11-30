#!/usr/bin/env bash
# Detached tmux controller; all work runs in exclusive Slurm allocations.
set -eu
cd "${WB_REPO:?Set the isolated checkout}"
export WB_ROOT="${WB_ROOT:-/Data/anas-cifar100-20261122/artifacts/cifar100-ten-targets-capped-gc}"
export WB_DATA="${WB_DATA:-/Data/anas-cifar100-20261122/data}"
export WB_REPORT_MIRROR="${WB_REPORT_MIRROR:-$PWD/artifacts/cifar100-ten-targets-capped-gc}"
export WB_PROTOCOL=experiments/protocols/cifar100-ten-targets-capped-gc.json
export WB_PYTHON="${WB_PYTHON:?Set the pinned Python runtime}"
mkdir -p "$WB_ROOT/scheduler"

mirror_report() {
    mkdir -p "$WB_REPORT_MIRROR"
    for name in protocol.json cases.json results.json comparison.csv status.json source-ready.json preflight.json; do
        if [[ -f "$WB_ROOT/$name" ]]; then
            cp "$WB_ROOT/$name" "$WB_REPORT_MIRROR/$name.tmp"
            mv "$WB_REPORT_MIRROR/$name.tmp" "$WB_REPORT_MIRROR/$name"
        fi
    done
}

if [[ "${1:-}" == worker ]]; then
    task="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
    receipt="$WB_ROOT/scheduler/$task.python-exit"
    export WB_SLICE_RECEIPT="$receipt"
    : > "$receipt"
    result=0
    srun --nodes=1 --ntasks=1 --cpus-per-task=4 --exact bash -c '
        extra=(--prepare)
        if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then extra=(--target-index "$SLURM_ARRAY_TASK_ID"); fi
        "$WB_PYTHON" -u experiments/run_cifar100_capped_gc.py --protocol "$WB_PROTOCOL" \
            --output "$WB_ROOT" --data "$WB_DATA" --slice-seconds 6600 "${extra[@]}"
        code=$?
        printf "%s\n" "$code" > "$WB_SLICE_RECEIPT"
        if [[ "$code" == 75 ]]; then exit 0; fi
        exit "$code"
    ' || result=$?
    code=$(cat "$receipt")
    if [[ "$result" == 0 && "$code" == 75 ]]; then
        echo "Saved exact checkpoint; requeueing $task"
        scontrol requeue "$task"
        exit 0
    fi
    if [[ "$result" != 0 || "$code" != 0 ]]; then
        echo "Visible worker failure: scheduler=$result python=${code:-missing}"
        exit 1
    fi
    exit 0
fi

if [[ "${1:-}" == controller ]]; then
    exec 9>"$WB_ROOT/controller.lock"
    flock -n 9 || { echo 'Study controller already running.'; exit 1; }
    "$WB_PYTHON" experiments/run_cifar100_capped_gc.py --output "$WB_ROOT" --summarize-only
    common=(--parsable --partition=SallesInfo --nodelist="${WB_NODE:-gardon}" --exclusive
        --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=02:00:00 --requeue
        --export=ALL --open-mode=append)
    source_id=$(sbatch "${common[@]}" --job-name=wb-c100-source \
        --output="$WB_ROOT/scheduler/source-%j.log" "$PWD/experiments/host_cifar100_capped_gc.sh" worker)
    source_id=${source_id%%;*}
    echo "Source job: $source_id" | tee -a "$WB_ROOT/scheduler/jobs.log"
    # Submit all targets immediately. They start after the source job succeeds;
    # source failure cancels the dependency instead of leaving targets pending forever.
    array_id=$(sbatch "${common[@]}" --job-name=wb-c100-gc --array=0-9%1 \
        --dependency="afterok:$source_id" --kill-on-invalid-dep=yes \
        --output="$WB_ROOT/scheduler/target-%A_%a.log" "$PWD/experiments/host_cifar100_capped_gc.sh" worker)
    array_id=${array_id%%;*}
    printf 'Target array: %s\n' "$array_id" | tee -a "$WB_ROOT/scheduler/jobs.log"
    while squeue -h -j "$source_id,$array_id" 2>/dev/null | grep -q .; do
        "$WB_PYTHON" experiments/run_cifar100_capped_gc.py --output "$WB_ROOT" --summarize-only
        mirror_report
        sleep 60
    done
    "$WB_PYTHON" experiments/run_cifar100_capped_gc.py --output "$WB_ROOT" --summarize-only
    mirror_report
    echo 'Scheduler jobs ended. Inspect all ten result/status rows.'
    exit 0
fi

if [[ "${1:-}" != start ]]; then echo 'Usage: ... host_cifar100_capped_gc.sh start'; exit 2; fi
tmux -L "${WB_TMUX_SOCKET:-wb-cifar100-20261122}" new-session -d \
    -s "${WB_TMUX_SESSION:-cifar100-gc}" \
    "export WB_REPO='$WB_REPO' WB_ROOT='$WB_ROOT' WB_DATA='$WB_DATA' WB_REPORT_MIRROR='$WB_REPORT_MIRROR' WB_PYTHON='$WB_PYTHON' WB_NODE='${WB_NODE:-gardon}'; cd '$PWD' && bash experiments/host_cifar100_capped_gc.sh controller >> '$WB_ROOT/controller.log' 2>&1"
