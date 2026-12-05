#!/usr/bin/env bash
#SBATCH --job-name=eeg_merge_embeddings
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=hamza.abdelhedi@umontreal.ca

# All-recordings embedding files of one model on the project: for both epoch variants
# and every weight set, the per-recording files on scratch (stage 08) become one file
# per label and view, each label checked against its manifest first; then the dataset
# files, once, describing every file there. Each label's files
# are first copied to the node's $SLURM_TMPDIR by 8 threads and merged from there: on
# Lustre, opening a thousand small files one at a time is what takes the time (LUNA,
# 57 GB, read in place: 1 h 30, 9% CPU). Then 10b archives the per-recording files,
# and 09 reads the all-recordings window files. VIEWS (default all) merges only these
# views, e.g. VIEWS='window channel patch cov' for ST-EEGFormer, whose token files are
# not kept (pass the same VIEWS to 10b).
#   cluv submit fir cluster/10_submit_merge_foundation_embeddings.sh -- MODEL=cbramod
#   cluv submit fir cluster/10_submit_merge_foundation_embeddings.sh --mem=32G --time=20:00:00 -- MODEL=reve

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"

FOUNDATION_CONFIG=${FOUNDATION_CONFIG:-$PROJECT_ROOT/configs/foundation_extraction.yaml}
: "${MODEL:?Set MODEL=<model key> (after --).}"

require_file "$FOUNDATION_CONFIG"
require_dir "$BIDS_ROOT"
require_dir "$EMBEDDING_SCRATCH_ROOT/coco-pipe-$MODEL"
require_dir "$VENV_PATH"

dra_activate
dra_pin_threads "${SLURM_CPUS_PER_TASK:-1}"
read -r -a views <<< "${VIEWS:-}"

python -m eeg_adhd_epilepsy.analysis.merge_foundation_embeddings \
    --config "$FOUNDATION_CONFIG" \
    --bids_root "$BIDS_ROOT" \
    --source_root "$EMBEDDING_SCRATCH_ROOT" \
    --derivatives_root "$EMBEDDING_PROJECT_ROOT" \
    --model "$MODEL" ${views[@]+--views "${views[@]}"} \
    --stage_dir "${SLURM_TMPDIR:?}/stage" \
    --n_jobs "${SLURM_CPUS_PER_TASK:-1}"
validate_bids "$EMBEDDING_PROJECT_ROOT/coco-pipe-$MODEL"
