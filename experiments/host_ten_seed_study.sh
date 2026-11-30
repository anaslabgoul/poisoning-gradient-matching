#!/usr/bin/env bash
# One pre-submitted Slurm array, one matched seed per task; tmux supervises.
set -u
cd "${WB_REPO:?Set WB_REPO to the isolated experiment checkout}" || exit 1
export WB_ROOT="${WB_ROOT:-$PWD/artifacts/ten-seed-target-7171}"
export WB_PYTHON="${WB_PYTHON:?Set the pinned benchmark Python}"
export WB_PROTOCOL=experiments/protocols/ten-seed-target-7171.json
mkdir -p "$WB_ROOT/scheduler"

if [[ "${1:-}" == worker ]]; then
    task="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    export WB_SLICE_RECEIPT="$WB_ROOT/scheduler/$task.python-exit"
    : > "$WB_SLICE_RECEIPT"
    result=0
    srun --nodes=1 --ntasks=1 --cpus-per-task=4 --exact bash -c '
        "$WB_PYTHON" -u experiments/run_ten_seed_study.py --protocol "$WB_PROTOCOL" \
            --data "$HOME/data" --output "$WB_ROOT" \
            --seed-index "$SLURM_ARRAY_TASK_ID" --slice-seconds 6000
        code=$?
        printf "%s\n" "$code" > "$WB_SLICE_RECEIPT"
        if [[ "$code" == 75 ]]; then exit 0; fi
        exit "$code"
    ' || result=$?
    code=$(cat "$WB_SLICE_RECEIPT")
    if [[ "$result" == 0 && "$code" == 75 ]]; then
        echo "Exact checkpoint saved; requeueing this seed task: $task"
        scontrol requeue "$task" || exit 1
        exit 0
    fi
    if [[ "$result" != 0 || "$code" != 0 ]]; then
        echo "Seed task failed visibly: scheduler=$result python=${code:-missing}"
        exit 1
    fi
    exit 0
fi

if [[ "${1:-}" == controller ]]; then
    exec 9>"$WB_ROOT/controller.lock"
    flock -n 9 || { echo 'Another controller owns this study.'; exit 1; }
    "$WB_PYTHON" experiments/run_ten_seed_study.py --protocol "$WB_PROTOCOL" \
        --output "$WB_ROOT" --summarize-only || exit 1
    # Submit every seed up front. Pending seed tasks do not depend on tmux or SSH.
    # --requeue makes workers eligible for scheduler recovery after node failure.
    result=0
    sbatch --wait --parsable --job-name=wb-ten-seeds --partition=SallesInfo \
        --nodelist="${WB_NODE:-lituanie}" --exclusive --nodes=1 --ntasks=1 --cpus-per-task=4 \
        --mem=12G --time=02:00:00 --array=0-9%1 --requeue --export=ALL \
        --open-mode=append --output="$WB_ROOT/scheduler/slurm-%A_%a.log" \
        "$PWD/experiments/host_ten_seed_study.sh" worker \
        >> "$WB_ROOT/scheduler/jobs.log" 2>> "$WB_ROOT/scheduler/errors.log" || result=$?
    "$WB_PYTHON" experiments/run_ten_seed_study.py --protocol "$WB_PROTOCOL" \
        --output "$WB_ROOT" --summarize-only || exit 1
    echo "Seed array finished with scheduler status $result. Inspect all thirty report rows."
    exit "$result"
fi

if [[ "${1:-}" != start ]]; then
    echo 'Usage: WB_REPO=... WB_PYTHON=... bash experiments/host_ten_seed_study.sh start'
    exit 2
fi
tmux -L "${WB_TMUX_SOCKET:-wb-ten-seeds-20261120}" new-session -d -s "${WB_TMUX_SESSION:-ten-seeds}" \
    "cd '$PWD' && bash experiments/host_ten_seed_study.sh controller >> '$WB_ROOT/controller.log' 2>&1"
