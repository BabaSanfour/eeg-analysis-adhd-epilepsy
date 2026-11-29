#!/usr/bin/env bash
# Shared environment + helpers for the EEG cluster scripts.
#
# This file is *sourced*, never submitted. Each numbered SLURM script keeps its
# own `#SBATCH` header for what the stage needs (time, CPUs, memory, array), and
# everything below `set -euo pipefail` -- path defaults, venv activation,
# BLAS/cache pinning, and the small guard helpers -- lives here.
#
# Nothing here or in the headers names a cluster. Jobs are submitted with
# `cluv submit <cluster> cluster/<script>` from the project root: cluv syncs the
# code, builds the venv with `uv sync`, and adds what differs per cluster
# (account, GPU request, log folder, working directory) from `[tool.cluv]` in
# pyproject.toml. The job starts in the project directory, hence `$PWD` below.
#
# The same layout is used on every cluster:
#   /project/rrg-kjerbi/shared/eeg-adhdh-epilepsy   inputs (BIDS, csv)
#   $SCRATCH/eeg-epilepsy-adhd                      outputs, reports, model cache
#   $SCRATCH/eeg-epilepsy-adhd/results              group-level results (not BIDS derivatives)

# --- Job variables -----------------------------------------------------------
# `cluv submit <cluster> <script> -- MODELS=cbramod COHORT_CONFIG=...` passes
# variables as script arguments; export them before the defaults are read.
for _assignment in "$@"; do
    export "$_assignment"
done

# --- Shared path defaults --------------------------------------------------
# `:=` only assigns when unset, so `--export=ALL,VAR=...` (or an exported
# environment variable) still overrides any of these.
: "${PROJECT_ROOT:=$PWD}"
: "${VENV_PATH:=$PROJECT_ROOT/.venv}"
: "${DATA_ROOT:=/project/rrg-kjerbi/shared/eeg-adhdh-epilepsy}"
: "${BIDS_ROOT:=$DATA_ROOT/BIDS}"
# Subject labels of every analysis stage; stage 01 writes them from PATIENTS_CSV.
: "${METADATA_PATH:=$BIDS_ROOT/participants.tsv}"
# MATCHED=1: the analyses match each cohort's groups on sex, age and their match_covariates (--matched)
# and write to <dataset_name>_matched. Submit a script once without and once with it;
# a cohort with one group (checks/) cannot be matched.
MATCHED_ARGS=()
if [[ "${MATCHED:-0}" == 1 ]]; then
    MATCHED_ARGS=(--matched)
fi
# OVERWRITE=1 makes a dimensionality-reduction run start again (fits, evals and their
# inventories) instead of resuming, e.g. after a change to the scoring code.
OVERWRITE_ARGS=()
if [[ "${OVERWRITE:-0}" == 1 ]]; then
    OVERWRITE_ARGS=(--overwrite)
fi
# Dimensionality reduction runs each scope as its own array task (SCOPES); REPORTS_ONLY=1
# then rebuilds each run's reports from the scopes' inventories (submit it after them).
if [[ "${REPORTS_ONLY:-0}" == 1 ]]; then
    SCOPES=(reports)
else
    read -r -a SCOPES <<< "${SCOPES:-EO_baseline EC_baseline pooled_all}"
fi
# Sets SCOPE_ARGS for one entry of SCOPES.
dra_scope_args() {
    if [[ "$1" == reports ]]; then SCOPE_ARGS=(--reports-only); else SCOPE_ARGS=(--scope "$1"); fi
}
: "${PATIENTS_CSV:=$DATA_ROOT/csv/patients_metadata_clean.csv}"
: "${RAW_ROOT:=$DATA_ROOT/raw_data}"
: "${SCRATCH_ROOT:=$SCRATCH/eeg-epilepsy-adhd}"
: "${REPORTS_ROOT:=$SCRATCH_ROOT/reports}"
# Group-level results (dimensionality reduction, decoding, variance diagnostics) are not
# BIDS derivatives: they live outside the dataset, on scratch.
: "${RESULTS_ROOT:=$SCRATCH_ROOT/results}"
: "${VARIANCE_DIAGNOSTICS_ROOT:=$RESULTS_ROOT/variance_diagnostics}"
# The per-recording embedding files (stage 08), one coco-pipe-<model> dataset per
# model; the epoch variant is in their desc label.
: "${EMBEDDING_SCRATCH_ROOT:=$SCRATCH_ROOT/BIDS/derivatives}"
# The same datasets on the project, holding the files of every recording (aggregates)
# and the archives of the per-recording files.
: "${EMBEDDING_PROJECT_ROOT:=$BIDS_ROOT/derivatives}"
# A script that submits a follow-up job reuses the account it runs under.
if [ -n "${SLURM_JOB_ACCOUNT:-}" ]; then
    export SBATCH_ACCOUNT="${SBATCH_ACCOUNT:-$SLURM_JOB_ACCOUNT}"
fi
# Model weights are downloaded once on a login node (cluster/README.md); jobs
# read that cache and never the network, which some compute nodes do not have.
export HF_HOME="${HF_HOME:-$SCRATCH_ROOT/hf_home}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
# Report scripts (plotly, ...) are cached like the weights: home is read-only on
# some compute nodes.
export COCO_PIPE_REPORT_ASSET_CACHE="${COCO_PIPE_REPORT_ASSET_CACHE:-$SCRATCH_ROOT/coco_pipe_report_assets}"

# --- Epoch variant -----------------------------------------------------------
# Every stage from 05 on runs once per epoch variant written by stage 04:
# EPOCHS_DESC=base (every epoch) or baserejected (the epochs overlapping a BAD_
# annotation dropped), e.g. `cluv submit fir cluster/05_... -- EPOCHS_DESC=base`.
# Each variant has its own outputs and reports, so the two never mix. Descriptor
# shards are per subject on scratch; the merged tables and the shard archive go to
# the project (07, 07b).
dra_epochs_variant() {
    case "${EPOCHS_DESC:-}" in
        base|baserejected) ;;
        *) echo "Set EPOCHS_DESC=base or EPOCHS_DESC=baserejected (after --)." >&2; exit 1 ;;
    esac
    export EPOCHS_DESC
    # The conditions stage 05 extracts and stage 06 expects: the ones the analyses use.
    : "${DESCRIPTOR_CONDITIONS:=EO_baseline EC_baseline}"
    : "${DESCRIPTOR_SHARDS_ROOT:=$SCRATCH_ROOT/BIDS/derivatives/signal_features/descriptors_$EPOCHS_DESC}"
    : "${DESCRIPTORS_ROOT:=$BIDS_ROOT/derivatives/signal_features/descriptors_$EPOCHS_DESC}"
    : "${DIM_REDUCTION_ROOT:=$RESULTS_ROOT/dim_reduction_$EPOCHS_DESC}"
    : "${DECODING_ROOT:=$RESULTS_ROOT/decoding_$EPOCHS_DESC}"
    case "$REPORTS_ROOT" in
        */"$EPOCHS_DESC") ;;
        *) REPORTS_ROOT="$REPORTS_ROOT/$EPOCHS_DESC" ;;
    esac
}

# --- venv + interpreter env + scratch caches -------------------------------
# cd into the project, activate the venv, and point numba/MNE/matplotlib caches
# at node-local scratch so they neither pollute nor contend on $HOME.
dra_activate() {
    cd "$PROJECT_ROOT"
    # shellcheck disable=SC1091
    source "$VENV_PATH/bin/activate"
    export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
    export PYTHONNOUSERSITE=1
    export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/numba_cache"
    export MNE_HOME="${SLURM_TMPDIR:-/tmp}/mne_home"
    export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_config"
    export TRITON_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/triton"
    # GPU nodes are shared: with another user's MPS daemon on the node, CUDA finds its
    # pipe in the default folder and waits for ever, so each job has its own.
    export CUDA_MPS_PIPE_DIRECTORY="${SLURM_TMPDIR:-/tmp}/mps_pipe"
    export CUDA_MPS_LOG_DIRECTORY="${SLURM_TMPDIR:-/tmp}/mps_log"
    mkdir -p "$NUMBA_CACHE_DIR" "$MNE_HOME" "$MPLCONFIGDIR" "$TRITON_CACHE_DIR" \
        "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
}

# --- Native-library thread pinning -----------------------------------------
# Pin BLAS/NumExpr/Numba to $1 (default 1). Pin to 1 when joblib owns the outer
# task parallelism; pass the core count for one task that wants native threads.
dra_pin_threads() {
    local n="${1:-1}"
    export OMP_NUM_THREADS="$n" MKL_NUM_THREADS="$n" \
           OPENBLAS_NUM_THREADS="$n" NUMEXPR_NUM_THREADS="$n" \
           NUMBA_NUM_THREADS="$n"
}

# --- Guards ----------------------------------------------------------------
require_dir()  { [ -d "$1" ] || { echo "Directory not found: $1" >&2; exit 1; }; }
require_file() { [ -f "$1" ] || { echo "File not found: $1" >&2; exit 1; }; }

# Fail the job when the BIDS validator finds an error in the dataset at $1. Without
# `--max-rows -1` it reads only part of participants.tsv and reports a false
# PARTICIPANT_ID_MISMATCH. Call it after `dra_activate`: the validator is in the venv.
validate_bids() {
    bids-validator-deno "$1" --max-rows -1
}

# Fail fast when a stale `#SBATCH --array` bound != the real task count ($1),
# which would otherwise silently drop the trailing tasks.
guard_array_size() {
    local expected="$1"
    if [ -n "${SLURM_ARRAY_TASK_COUNT:-}" ] && [ "$SLURM_ARRAY_TASK_COUNT" -ne "$expected" ]; then
        echo "ERROR: array size $SLURM_ARRAY_TASK_COUNT != expected $expected." >&2
        echo "Update '#SBATCH --array=1-$expected' (or narrow the inputs)." >&2
        exit 1
    fi
}
