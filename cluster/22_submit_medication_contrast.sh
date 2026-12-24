#!/usr/bin/env bash
#SBATCH --job-name=eeg_medication
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=hamza.abdelhedi@umontreal.ca
set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"
dra_epochs_variant

# Medication contrasts:
# - MODE=run (default): embeddings + descriptors per cohort x matching scheme (array-capable).
# - MODE=grid: descriptors-only multi-scheme grid (single job, ~15-20 min, no embeddings required).
MODE=${MODE:-run}
ANALYSIS_CONFIG=${ANALYSIS_CONFIG:-$PROJECT_ROOT/configs/analyses/decoding/medication_contrast.yaml}
DEFAULT_COHORT=$PROJECT_ROOT/configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects/total.yaml
TABLE="$DESCRIPTORS_ROOT/combined/sensor_recording_features.parquet"

require_file "$METADATA_PATH"
require_file "$ANALYSIS_CONFIG"
require_file "$TABLE"

if [[ "$MODE" == grid ]]; then
    COHORT_CONFIG=${COHORT_CONFIG:-$DEFAULT_COHORT}
    GRID_OUTPUT=${GRID_OUTPUT:-$RESULTS_ROOT/decoding_summary/medication_contrast_grid.json}
    require_file "$COHORT_CONFIG"
    mkdir -p "$(dirname "$GRID_OUTPUT")"
    EXTRA_ARGS=(--output "$GRID_OUTPUT" --embedding_models)  # empty list means descriptors only
    if [[ -n ${GRID_SCHEMES:-} ]]; then
        read -r -a _grid_schemes <<< "$GRID_SCHEMES"
        EXTRA_ARGS+=(--schemes "${_grid_schemes[@]}")
    fi
elif [[ "$MODE" == run ]]; then
    # Medication contrasts from the saved frozen embeddings: unmedicated vs medicated ADHD,
    # each against controls at equal size and covariate make-up, the normalisation axis, and
    # methylphenidate vs lisdexamfetamine, and the transfer tests. One array task per family /
    # stratum config of pooled ADHD vs controls (or COHORT_CONFIG alone) x matching scheme (the
    # covariates the draws are matched on; MATCH alone overrides). Writes summary.json,
    # draws.csv and the widened config under
    # $DECODING_ROOT/<cohort>/medication_contrast_cfg-<hash>/ (the hash covers the scheme).
    mapfile -t CONFIGS < <(find "$PROJECT_ROOT/configs/cohorts/medicated_adhd_vs_controls/pooled" -name "*.yaml" | sort)
    # Outside an array (and without COHORT_CONFIG), the main cohort only.
    [[ -z ${COHORT_CONFIG:-} && -z ${SLURM_ARRAY_TASK_ID:-} ]] && COHORT_CONFIG=$DEFAULT_COHORT
    [[ -n ${COHORT_CONFIG:-} ]] && CONFIGS=("$COHORT_CONFIG")
    # epilepsy first in each scheme: an unfillable cell drops the last covariates first
    SCHEMES=(none epilepsy,asm_resistant autism age_group sex age_group,sex
        epilepsy,asm_resistant,age_group,sex autism,age_group,sex
        epilepsy,asm_resistant,autism,age_group,sex)
    [[ -n ${MATCH:-} ]] && SCHEMES=("$MATCH")
    TASK_ID=${SLURM_ARRAY_TASK_ID:-1}
    if (( TASK_ID > ${#CONFIGS[@]} * ${#SCHEMES[@]} )); then
        echo "Task $TASK_ID past the ${#CONFIGS[@]} configs x ${#SCHEMES[@]} schemes; nothing to do."
        exit 0
    fi
    COHORT_CONFIG=${CONFIGS[$(( (TASK_ID - 1) / ${#SCHEMES[@]} ))]}
    SCHEME=${SCHEMES[$(( (TASK_ID - 1) % ${#SCHEMES[@]} ))]}
    require_dir "$EMBEDDING_PROJECT_ROOT"
    require_file "$COHORT_CONFIG"
    EXTRA_ARGS=(--embedding_derivative_root "$EMBEDDING_PROJECT_ROOT" --derivative_root "$DECODING_ROOT" --match "$SCHEME")
    if [[ -n ${BASE_MODELS:-} ]]; then
        read -r -a _base_models <<< "$BASE_MODELS"
        EXTRA_ARGS+=(--embedding_models "${_base_models[@]}")
    fi
else
    echo "Unsupported MODE='$MODE' (expected 'run' or 'grid')." >&2
    exit 1
fi

dra_activate
THREADS=${SLURM_CPUS_PER_TASK:-16}
dra_pin_threads 1
echo "Mode: $MODE  Cohort: $COHORT_CONFIG"

python -m eeg_adhd_epilepsy.analysis.medication_contrast "$MODE" \
    --cohort_config "$COHORT_CONFIG" \
    --analysis_config "$ANALYSIS_CONFIG" \
    --bids_root "$BIDS_ROOT" \
    --metadata "$METADATA_PATH" \
    --desc "$EPOCHS_DESC" \
    --descriptor_table_path "$TABLE" \
    --n_draws "${N_DRAWS:-100}" \
    --n_jobs "$THREADS" \
    "${EXTRA_ARGS[@]}"
