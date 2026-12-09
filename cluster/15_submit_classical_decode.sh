#!/usr/bin/env bash
#SBATCH --job-name=eeg_classical_decode
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
# 1-2: descriptors (epoch, recording); 3: metadata; 4-23: 10 models x 2 representations
# (4-13 epoch, 14-23 recording). Intended --time per task type when submitting subsets:
# descriptor tasks 08:00:00, epoch-level embedding tasks 06:00:00,
# recording-level embedding and metadata tasks 01:00:00.
#SBATCH --array=1-23
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=hamza.abdelhedi@umontreal.ca

set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"
dra_epochs_variant

# Tasks 1-2 decode the descriptor baseline (epoch, then recording); task 3 decodes the
# metadata-only model (the matching covariates on the recording table's rows). Remaining
# tasks decode one saved foundation model and representation (4-9 epoch, 10-15 recording),
# including every transform declared by foundation_embeddings.yaml. A separate dependency
# job writes shared reports.
COHORT_CONFIG=${COHORT_CONFIG:-$PROJECT_ROOT/configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects/total.yaml}
CLASSICAL_ANALYSIS_CONFIG=${CLASSICAL_ANALYSIS_CONFIG:-$PROJECT_ROOT/configs/analyses/decoding/classical.yaml}
FOUNDATION_ANALYSIS_CONFIG=${FOUNDATION_ANALYSIS_CONFIG:-$PROJECT_ROOT/configs/analyses/decoding/foundation_embeddings.yaml}
METADATA_ANALYSIS_CONFIG=${METADATA_ANALYSIS_CONFIG:-$PROJECT_ROOT/configs/analyses/decoding/metadata.yaml}

read -r -a BASE_MODELS <<< "${BASE_MODELS:-cbramod labram reve luna steegformer_large steegformer_largev2 universal_brain_xtiny universal_brain_tiny universal_brain_small universal_brain_base}"
REPRESENTATIONS=(${REPRESENTATIONS:-epoch recording})

# Descriptor tables (dataset paths -> supplied here, not in the analysis config).
DESC_ROOT="$DESCRIPTORS_ROOT/combined"

require_dir "$BIDS_ROOT"
require_file "$METADATA_PATH"
require_file "$COHORT_CONFIG"

MODEL_COUNT=${#BASE_MODELS[@]}
REPRESENTATION_COUNT=${#REPRESENTATIONS[@]}
TOTAL_TASKS=$((REPRESENTATION_COUNT + 1 + MODEL_COUNT * REPRESENTATION_COUNT))
TASK_ID=${SLURM_ARRAY_TASK_ID:-1}
guard_array_size "$TOTAL_TASKS"

if (( TASK_ID < 1 || TASK_ID > TOTAL_TASKS )); then
    echo "Array task $TASK_ID is outside valid task range 1-$TOTAL_TASKS; nothing to do."
    exit 0
fi

dra_activate
dra_pin_threads 1
THREADS=${SLURM_CPUS_PER_TASK:-16}

common_args=(
    --cohort_config "$COHORT_CONFIG" "${MATCHED_ARGS[@]}"
    --bids_root "$BIDS_ROOT"
    --derivative_root "$DECODING_ROOT"
    --reports_root "$REPORTS_ROOT"
    --metadata "$METADATA_PATH"
    --desc "$EPOCHS_DESC"
    --n_jobs "$THREADS"
    --no-write-shared-comparison-report
)

echo "================================================================================"
echo "CLASSICAL DECODING ARRAY TASK $TASK_ID / $TOTAL_TASKS"
echo "Cohort: $COHORT_CONFIG"

if (( TASK_ID <= REPRESENTATION_COUNT )); then
    require_file "$CLASSICAL_ANALYSIS_CONFIG"
    representation=${REPRESENTATIONS[$((TASK_ID - 1))]}
    table_path="$DESC_ROOT/sensor_${representation}_features.parquet"
    require_file "$table_path"
    echo "Input:          descriptors"
    echo "Analysis:       $CLASSICAL_ANALYSIS_CONFIG"
    echo "Representation: $representation"
    echo "Table:          $table_path"

    python -m eeg_adhd_epilepsy.analysis.classical_decoding \
        "${common_args[@]}" \
        --analysis_config "$CLASSICAL_ANALYSIS_CONFIG" \
        --descriptor_table_path "$table_path" \
        --representation "$representation"
    exit 0
fi

if (( TASK_ID == REPRESENTATION_COUNT + 1 )); then
    require_file "$METADATA_ANALYSIS_CONFIG"
    table_path="$DESC_ROOT/sensor_recording_features.parquet"
    require_file "$table_path"
    echo "Input:          metadata (the matching covariates)"
    echo "Analysis:       $METADATA_ANALYSIS_CONFIG"
    echo "Representation: recording"
    echo "Table:          $table_path"

    python -m eeg_adhd_epilepsy.analysis.classical_decoding \
        "${common_args[@]}" \
        --analysis_config "$METADATA_ANALYSIS_CONFIG" \
        --descriptor_table_path "$table_path" \
        --representation recording
    exit 0
fi

require_file "$FOUNDATION_ANALYSIS_CONFIG"
require_dir "$EMBEDDING_PROJECT_ROOT"

foundation_index=$((TASK_ID - REPRESENTATION_COUNT - 2))
model_index=$((foundation_index % MODEL_COUNT))
representation_index=$((foundation_index / MODEL_COUNT))
model=${BASE_MODELS[$model_index]}
representation=${REPRESENTATIONS[$representation_index]}

echo "Input:          foundation_embeddings"
echo "Analysis:       $FOUNDATION_ANALYSIS_CONFIG"
echo "Model:          $model"
echo "Representation: $representation"
echo "Transforms:     none, fold-local leace"
echo "Embedding root: $EMBEDDING_PROJECT_ROOT"

python -m eeg_adhd_epilepsy.analysis.classical_decoding \
    "${common_args[@]}" \
    --analysis_config "$FOUNDATION_ANALYSIS_CONFIG" \
    --embedding_derivative_root "$EMBEDDING_PROJECT_ROOT" \
    --embedding_model_key "$model" \
    --representation "$representation"
