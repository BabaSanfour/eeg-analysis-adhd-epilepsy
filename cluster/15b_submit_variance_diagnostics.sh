#!/usr/bin/env bash
#SBATCH --job-name=eeg_variance_diagnostics
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=1-10
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=hamza.abdelhedi@umontreal.ca

# Model-free subject and label variance diagnostics of the six saved foundation
# embedding spaces (raw and cross-fitted LEACE) for one cohort and epoch variant.
# Run after stage 10 (merged window embeddings on the project) and before stage 16,
# which reads $VARIANCE_DIAGNOSTICS_ROOT/$EPOCHS_DESC/<model>/variance_diagnostics.csv.

set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"
dra_epochs_variant

COHORT_CONFIG=${COHORT_CONFIG:-$PROJECT_ROOT/configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects/total.yaml}
FOUNDATION_ANALYSIS_CONFIG=${FOUNDATION_ANALYSIS_CONFIG:-$PROJECT_ROOT/configs/analyses/decoding/foundation_embeddings.yaml}

read -r -a BASE_MODELS <<< "${BASE_MODELS:-cbramod labram reve luna steegformer_large steegformer_largev2 universal_brain_xtiny universal_brain_tiny universal_brain_small universal_brain_base}"

require_dir "$BIDS_ROOT"
require_dir "$EMBEDDING_PROJECT_ROOT"
require_file "$METADATA_PATH"
require_file "$COHORT_CONFIG"
require_file "$FOUNDATION_ANALYSIS_CONFIG"

MODEL_COUNT=${#BASE_MODELS[@]}
TASK_ID=${SLURM_ARRAY_TASK_ID:-1}
guard_array_size "$MODEL_COUNT"

if (( TASK_ID < 1 || TASK_ID > MODEL_COUNT )); then
    echo "Array task $TASK_ID is outside valid task range 1-$MODEL_COUNT; nothing to do."
    exit 0
fi

model=${BASE_MODELS[$((TASK_ID - 1))]}

dra_activate
dra_pin_threads "${SLURM_CPUS_PER_TASK:-8}"

echo "================================================================================"
echo "VARIANCE DIAGNOSTICS ARRAY TASK $TASK_ID / $MODEL_COUNT"
echo "Cohort:         $COHORT_CONFIG"
echo "Analysis:       $FOUNDATION_ANALYSIS_CONFIG"
echo "Model:          $model"
echo "Epoch variant:  $EPOCHS_DESC"
echo "Embedding root: $EMBEDDING_PROJECT_ROOT"
echo "Output root:    $VARIANCE_DIAGNOSTICS_ROOT"

common_args=(
    --cohort_config "$COHORT_CONFIG" "${MATCHED_ARGS[@]}"
    --analysis_config "$FOUNDATION_ANALYSIS_CONFIG"
    --bids_root "$BIDS_ROOT"
    --metadata "$METADATA_PATH"
    --embedding_derivative_root "$EMBEDDING_PROJECT_ROOT"
    --embedding_model_key "$model"
    --desc "$EPOCHS_DESC"
    --variance_diagnostics_root "$VARIANCE_DIAGNOSTICS_ROOT"
)

for transform in none leace; do
    echo " -> Transform: $transform"
    python -m eeg_adhd_epilepsy.analysis.variance_diagnostics \
        "${common_args[@]}" \
        --diagnostic_transform "$transform"
done
