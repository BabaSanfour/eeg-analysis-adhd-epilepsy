#!/usr/bin/env bash
#SBATCH --job-name=eeg_pack
#SBATCH --nodes=1
#SBATCH --time=24:00:00
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=hamza.abdelhedi@umontreal.ca

# For clusters that give whole nodes (trillium): run the TASKS array tasks of a stage script
# from one queue shared by every node of this job's array. Each node runs PACK tasks at a
# time, each with an equal share of the cores (TASK_CPUS overrides the share); when a task
# ends, its slot takes the next task nobody has taken, so no node idles while tasks remain.
# Size the array (number of nodes) to the work; the stage scripts skip task ids past their
# range. Each line of the log starts with its task id. Fails if any task fails. A task
# runs once per job: to run failed or cut-off tasks again, submit a new job (the stage
# scripts resume what is done); a requeued job finds its tasks taken.
#   cluv submit trillium cluster/pack.sh --array=1-2 -- \
#       SCRIPT=cluster/11_batch_run_dim_reduction.sh PACK=6 TASKS=21 EPOCHS_DESC=base \
#       CONFIGS_DIR=configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects

set -euo pipefail
# cluv passes VAR=value as arguments: export them for this script and the tasks.
for assignment in "$@"; do export "$assignment"; done
PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
: "${SCRIPT:?Set SCRIPT=cluster/<stage script>.sh}" "${PACK:?Set PACK=<tasks at once>}"
: "${TASKS:?Set TASKS=<number of tasks of SCRIPT>}"
cpus=${SLURM_CPUS_ON_NODE:-$(nproc)}
task_cpus=${TASK_CPUS:-$((cpus / PACK))}
# Record this array's node count and id before SLURM_ARRAY_TASK_COUNT is overwritten for $SCRIPT.
pack_nodes=${SLURM_ARRAY_TASK_COUNT:-1}
pack_node=${SLURM_ARRAY_TASK_ID:-1}
# The stage scripts check the array size against their task count.
export SLURM_ARRAY_TASK_COUNT=$TASKS
# A task is taken by creating its directory: mkdir is atomic, also on a shared file system.
queue=${SCRATCH:-$HOME}/pack_queue/${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-$$}}
mkdir -p "$queue/done"

slot() {
    local task status=0
    for task in $(seq 1 "$TASKS"); do
        if ! mkdir "$queue/$task" 2>/dev/null; then
            [[ -d $queue/$task ]] && continue
            echo "pack: cannot claim task $task in $queue" >&2
            return 1
        fi
        SLURM_ARRAY_TASK_ID=$task SLURM_CPUS_PER_TASK=$task_cpus \
            bash "$PROJECT_ROOT/$SCRIPT" > >(sed -u "s/^/[$task] /") 2>&1 || status=1
    done
    return $status
}

status=0
pids=()
for _ in $(seq 1 "$PACK"); do slot & pids+=($!); done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
# Each node records its finish under $queue/done (or $queue/failed if any task failed).
# Only once every node of the array has succeeded does one node claim $queue atomically
# with mv and remove it, so early finishers never clear the queue while other nodes are
# still running and failures keep the queue for inspection.
shopt -s nullglob
if (( status == 0 )); then
    touch "$queue/done/$pack_node"
    done_nodes=("$queue/done"/*)
    if [[ ! -d $queue/failed ]] \
        && (( ${#done_nodes[@]} >= pack_nodes )) \
        && mv "$queue" "$queue.rm" 2>/dev/null; then
        rm -rf "$queue.rm"
    fi
else
    mkdir -p "$queue/failed"
    touch "$queue/failed/$pack_node"
fi
exit $status
