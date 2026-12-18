#!/usr/bin/env bash
#SBATCH --job-name=eeg_ft_med_contrast
#SBATCH --time=12:00:00
#SBATCH --array=1-24
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=hamza.abdelhedi@umontreal.ca

set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"
dra_epochs_variant

# Fine-tuned EEG foundation-model medication contrasts (Stage 22 on GPU).
#
# Default grid (fast 4 models, SPLIT_DRAWS=0):
#   3 cohorts (01_all_subjects/{total,female,male}) x 4 models x 2 train modes = 24 tasks
#   per EPOCHS_DESC (48 across base + baserejected).
# ST-EEGFormer grid (1 draw per job, SPLIT_DRAWS=1):
#   --array=1-60 -- MODELS="steegformer_large steegformer_largev2" SPLIT_DRAWS=1 EPOCHS_DESC=base
#   3 cohorts x 2 models x 2 train modes x 5 draws = 60 tasks per EPOCHS_DESC (120 across both).
# Universal Brain Model grid (4 sizes, SPLIT_DRAWS=0):
#   --array=1-24 -- MODELS="universal_brain_xtiny universal_brain_tiny universal_brain_small universal_brain_base" UBM_EPOCHS_ROOT=... EPOCHS_DESC=base
# Pilot (1 draw, CBraMod full+lora on total/base):
#   --array=1-2 -- COHORT_CONFIG=configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects/total.yaml MODELS=cbramod N_DRAWS=1 EPOCHS_DESC=base

COHORT_DIR="$PROJECT_ROOT/configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects"
if [[ -n ${COHORT_CONFIG:-} ]]; then
    COHORTS=("$COHORT_CONFIG")
elif [[ -n ${COHORTS:-} ]]; then
    read -r -a COHORTS <<< "$COHORTS"
else
    COHORTS=("$COHORT_DIR/total.yaml" "$COHORT_DIR/female.yaml" "$COHORT_DIR/male.yaml")
fi

read -r -a MODELS <<< "${MODELS:-cbramod labram reve luna}"
read -r -a TRAIN_MODES <<< "${TRAIN_MODES:-full lora}"
N_DRAWS=${N_DRAWS:-5}
SPLIT_DRAWS=${SPLIT_DRAWS:-0}
ANALYSIS_CONFIG=${ANALYSIS_CONFIG:-$PROJECT_ROOT/configs/analyses/decoding/finetune_medication_contrast.yaml}

N_COHORTS=${#COHORTS[@]}
N_MODELS=${#MODELS[@]}
N_MODES=${#TRAIN_MODES[@]}
DRAW_SLOTS=$(( SPLIT_DRAWS == 1 ? N_DRAWS : 1 ))
TOTAL_TASKS=$(( N_COHORTS * N_MODELS * N_MODES * DRAW_SLOTS ))
TASK_ID=${SLURM_ARRAY_TASK_ID:-1}
guard_array_size "$TOTAL_TASKS"

if (( TASK_ID < 1 || TASK_ID > TOTAL_TASKS )); then
    echo "Array task $TASK_ID is outside valid task range 1-$TOTAL_TASKS; nothing to do."
    exit 0
fi

idx=$(( TASK_ID - 1 ))
draw_idx=$(( idx % DRAW_SLOTS ))
idx=$(( idx / DRAW_SLOTS ))
train_mode=${TRAIN_MODES[$(( idx % N_MODES ))]}
idx=$(( idx / N_MODES ))
model=${MODELS[$(( idx % N_MODELS ))]}
cohort_config=${COHORTS[$(( idx / N_MODELS ))]}

require_dir "$BIDS_ROOT"
require_file "$METADATA_PATH"
require_file "$cohort_config"
require_file "$ANALYSIS_CONFIG"
dra_activate

EXTRA_ARGS=()
if (( SPLIT_DRAWS == 1 )); then
    EXTRA_ARGS+=(--draws "$draw_idx")
elif [[ -n ${DRAWS:-} ]]; then
    read -r -a _draws <<< "$DRAWS"
    EXTRA_ARGS+=(--draws "${_draws[@]}")
fi
if [[ -n ${MATCH:-} ]]; then
    EXTRA_ARGS+=(--match "$MATCH")
fi
if [[ -n ${UBM_EPOCHS_ROOT:-} ]]; then
    EXTRA_ARGS+=(--ubm_epochs_root "$UBM_EPOCHS_ROOT")
fi
if [[ "${SUMMARIZE_ONLY:-0}" == 1 ]]; then
    EXTRA_ARGS+=(--summarize_only)
fi

echo "Task $TASK_ID/$TOTAL_TASKS  Cohort: $cohort_config  Desc: $EPOCHS_DESC  Model: $model  Mode: $train_mode  SplitDraws: $SPLIT_DRAWS (slot $draw_idx)"

python -m eeg_adhd_epilepsy.analysis.finetune_medication_contrast \
    --cohort_config "$cohort_config" \
    --analysis_config "$ANALYSIS_CONFIG" \
    --bids_root "$BIDS_ROOT" \
    --metadata "$METADATA_PATH" \
    --desc "$EPOCHS_DESC" \
    --derivative_root "$DECODING_ROOT" \
    --model_key "$model" \
    --train_mode "$train_mode" \
    --n_draws "$N_DRAWS" \
    "${OVERWRITE_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
