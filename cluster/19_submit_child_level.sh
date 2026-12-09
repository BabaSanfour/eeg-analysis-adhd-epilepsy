#!/usr/bin/env bash
#SBATCH --job-name=eeg_child_level
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=hamza.abdelhedi@umontreal.ca
set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"
dra_epochs_variant

# Child-level decoding: one example per child from all of its windows (mean pooling,
# attention pooling, descriptors, early and late fusion, stacking), from the saved frozen
# embeddings and the recording descriptor table. Each model is a resumable decoding unit;
# writes runs/sweep_runs.json, scores.csv, summary.json and the attention weights under
# $DECODING_ROOT/<cohort>[_matched]/child_level_cfg-<hash>/.
COHORT_CONFIG=${COHORT_CONFIG:-$PROJECT_ROOT/configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects/total.yaml}
ANALYSIS_CONFIG=${ANALYSIS_CONFIG:-$PROJECT_ROOT/configs/analyses/decoding/child_level.yaml}
TABLE="$DESCRIPTORS_ROOT/combined/sensor_recording_features.parquet"

require_dir "$EMBEDDING_PROJECT_ROOT"
require_file "$METADATA_PATH"
require_file "$COHORT_CONFIG"
require_file "$ANALYSIS_CONFIG"
require_file "$TABLE"

dra_activate
THREADS=${SLURM_CPUS_PER_TASK:-16}
# the units run in parallel, one thread each
dra_pin_threads 1
echo "Cohort: $COHORT_CONFIG  Analysis: $ANALYSIS_CONFIG"

MODEL_ARGS=()
if [[ -n ${BASE_MODELS:-} ]]; then
    read -r -a _base_models <<< "$BASE_MODELS"
    MODEL_ARGS=(--embedding_models "${_base_models[@]}")
fi

python -m eeg_adhd_epilepsy.analysis.child_level \
    --cohort_config "$COHORT_CONFIG" "${MATCHED_ARGS[@]}" "${OVERWRITE_ARGS[@]}" \
    --analysis_config "$ANALYSIS_CONFIG" \
    --bids_root "$BIDS_ROOT" \
    --metadata "$METADATA_PATH" \
    --desc "$EPOCHS_DESC" \
    --embedding_derivative_root "$EMBEDDING_PROJECT_ROOT" \
    "${MODEL_ARGS[@]}" \
    --descriptor_table_path "$TABLE" \
    --derivative_root "$DECODING_ROOT" \
    --n_jobs "$THREADS"
