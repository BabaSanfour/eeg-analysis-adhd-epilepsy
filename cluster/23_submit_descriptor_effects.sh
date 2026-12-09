#!/usr/bin/env bash
#SBATCH --job-name=eeg_descriptor_effects
#SBATCH --account=rrg-kjerbi_cpu
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=1-436
#SBATCH --mail-type=NONE
set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"

# Child-level descriptor effect sizes, TBR equivalence, and aperiodic group x age
# interaction. One array task per (cohort config x epoch variant x matched mode):
# 109 cohort configs (excluding checks/) x 2 variants (base, baserejected) x 2 match
# modes (unmatched, matched) = 436 units. Writes effects.csv, summary.json, _SUCCESS,
# and (for cohorts spanning >= 2 age groups) age_interaction.csv under
# $DECODING_ROOT/<cohort>[_matched]/descriptor_effects_cfg-<hash>/.
CONFIGS_DIR=${CONFIGS_DIR:-$PROJECT_ROOT/configs/cohorts}
if [[ -n ${COHORT_CONFIG:-} ]]; then
    CONFIGS=("$COHORT_CONFIG")
else
    mapfile -t CONFIGS < <(find "$CONFIGS_DIR" -not -path '*/checks/*' -name "*.yaml" | sort)
fi

if [[ -n ${EPOCHS_DESC:-} ]]; then
    VARIANTS=("$EPOCHS_DESC")
else
    read -r -a VARIANTS <<< "${VARIANTS:-base baserejected}"
fi

if [[ -n ${MATCHED:-} ]]; then
    MATCH_MODES=("$MATCHED")
else
    read -r -a MATCH_MODES <<< "${MATCH_MODES:-0 1}"
fi

N_CONFIGS=${#CONFIGS[@]}
N_VARIANTS=${#VARIANTS[@]}
N_MATCH=${#MATCH_MODES[@]}
TOTAL_TASKS=$((N_CONFIGS * N_VARIANTS * N_MATCH))
TASK_ID=${SLURM_ARRAY_TASK_ID:-1}
guard_array_size "$TOTAL_TASKS"

if (( TASK_ID < 1 || TASK_ID > TOTAL_TASKS )); then
    echo "Array task $TASK_ID is outside valid task range 1-$TOTAL_TASKS; nothing to do."
    exit 0
fi

idx=$((TASK_ID - 1))
matched_flag=${MATCH_MODES[$((idx % N_MATCH))]}
EPOCHS_DESC=${VARIANTS[$(((idx / N_MATCH) % N_VARIANTS))]}
COHORT_CONFIG=${CONFIGS[$((idx / (N_MATCH * N_VARIANTS)))]}

dra_epochs_variant

MATCHED_ARGS=()
if [[ "$matched_flag" == 1 ]]; then
    MATCHED_ARGS=(--matched)
fi

ANALYSIS_CONFIG=${ANALYSIS_CONFIG:-$PROJECT_ROOT/configs/analyses/descriptor_effects.yaml}
TABLE="$DESCRIPTORS_ROOT/combined/sensor_recording_features.parquet"

require_file "$METADATA_PATH"
require_file "$COHORT_CONFIG"
require_file "$ANALYSIS_CONFIG"
require_file "$TABLE"

dra_activate
THREADS=${SLURM_CPUS_PER_TASK:-4}
dra_pin_threads 1
echo "Task $TASK_ID/$TOTAL_TASKS  Cohort: $COHORT_CONFIG  Variant: $EPOCHS_DESC  Matched: $matched_flag"

python -m eeg_adhd_epilepsy.analysis.descriptor_effects \
    --cohort_config "$COHORT_CONFIG" "${MATCHED_ARGS[@]}" \
    --analysis_config "$ANALYSIS_CONFIG" \
    --bids_root "$BIDS_ROOT" \
    --metadata "$METADATA_PATH" \
    --desc "$EPOCHS_DESC" \
    --descriptor_table_path "$TABLE" \
    --derivative_root "$DECODING_ROOT" \
    --n_jobs "$THREADS"
