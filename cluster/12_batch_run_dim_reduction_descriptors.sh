#!/usr/bin/env bash
#SBATCH --job-name=eeg_dimred_desc
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
# array = cohorts x scopes, 110 x 3 (REPORTS_ONLY=1: 110)
#SBATCH --array=1-330
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=hamza.abdelhedi@umontreal.ca

set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"
dra_epochs_variant

# One array task = one cohort config. The analysis config sweeps every descriptor
# analysis mode in-process (loading each condition once), so --array equals the
# cohort count (guarded below) instead of cohorts x modes.
CONFIGS_DIR=${CONFIGS_DIR:-$PROJECT_ROOT/configs/cohorts}
ANALYSIS_CONFIG=${ANALYSIS_CONFIG:-$PROJECT_ROOT/configs/analyses/dim_reduction/descriptors.yaml}
OVERWRITE=${OVERWRITE:-0}

# Descriptor runs use the two canonical granularities. Passing both the matching
# table and an explicit representation keeps this launcher hash-identical to the
# one-cohort integration launcher.
DESC_ROOT="$DESCRIPTORS_ROOT/combined"
REPRESENTATIONS=(${REPRESENTATIONS:-epoch recording})

require_dir "$BIDS_ROOT"
require_file "$METADATA_PATH"
require_dir "$CONFIGS_DIR"
require_file "$ANALYSIS_CONFIG"

dra_activate
dra_pin_threads 1
THREADS=${SLURM_CPUS_PER_TASK:-16}

# One array task = one cohort config x one scope (SCOPES, in env.sh).
mapfile -t CONFIGS < <(find "$CONFIGS_DIR" -name "*.yaml" | sort)
TOTAL_TASKS=$((${#CONFIGS[@]} * ${#SCOPES[@]}))
TASK_ID=${SLURM_ARRAY_TASK_ID:-1}
guard_array_size "$TOTAL_TASKS"
if (( TASK_ID < 1 || TASK_ID > TOTAL_TASKS )); then
    echo "Array task $TASK_ID is outside valid task range 1-$TOTAL_TASKS; nothing to do."
    exit 0
fi
config="${CONFIGS[$(((TASK_ID - 1) / ${#SCOPES[@]}))]}"
scope="${SCOPES[$(((TASK_ID - 1) % ${#SCOPES[@]}))]}"
dra_scope_args "$scope"

echo "================================================================================"
echo "DESCRIPTOR DIM REDUCTION ARRAY TASK $TASK_ID / $TOTAL_TASKS"
echo "Config:   $config"
echo "Scope:    $scope"
echo "Analysis: $ANALYSIS_CONFIG (analysis_modes sweep in-process)"
echo "================================================================================"

for rep in "${REPRESENTATIONS[@]}"; do
    table_path="$DESC_ROOT/sensor_${rep}_features.parquet"
    require_file "$table_path"
    echo "Representation: $rep"
    echo "Table:          $table_path"

    cmd=(
        python -m eeg_adhd_epilepsy.analysis.dimensionality_reduction
        --bids_root "$BIDS_ROOT"
        --desc "$EPOCHS_DESC"
        --derivative_root "$DIM_REDUCTION_ROOT"
        --reports_root "$REPORTS_ROOT"
        --metadata "$METADATA_PATH"
        --cohort_config "$config" "${MATCHED_ARGS[@]}" "${OVERWRITE_ARGS[@]}"
        --analysis_config "$ANALYSIS_CONFIG"
        --descriptor_table_path "$table_path"
        --representation "$rep" "${SCOPE_ARGS[@]}"
        --n_jobs "$THREADS"
    )

    if [ "$OVERWRITE" = "1" ]; then
        cmd+=(--overwrite)
    fi

    "${cmd[@]}"
done
