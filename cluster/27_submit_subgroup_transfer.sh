#!/usr/bin/env bash
#SBATCH --job-name=eeg_subgroup_transfer
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --mail-type=NONE
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"

CONFIG_PATH=${CONFIG_PATH:-$PROJECT_ROOT/configs/analyses/decoding/subgroup_transfer.yaml}
EXTRACT_DIR=${EXTRACT_DIR:-$RESULTS_ROOT/decoding_extract}
SUMMARY_DIR=${SUMMARY_DIR:-$RESULTS_ROOT/decoding_summary}
CHANCE_SUMMARY=${CHANCE_SUMMARY:-$SUMMARY_DIR/cross_scope_chance.parquet}
FITS_PARQUET=${FITS_PARQUET:-$EXTRACT_DIR/fits.parquet}
PREDICTIONS_DIR=${PREDICTIONS_DIR:-$EXTRACT_DIR/predictions}
PARTICIPANTS_TSV=${PARTICIPANTS_TSV:-$BIDS_ROOT/participants.tsv}
OUTPUT_DIR=${OUTPUT_DIR:-$RESULTS_ROOT/subgroup_transfer}

require_file "$CONFIG_PATH"
require_file "$CHANCE_SUMMARY"
require_file "$FITS_PARQUET"
require_file "$PARTICIPANTS_TSV"
require_dir "$PREDICTIONS_DIR"
mkdir -p "$OUTPUT_DIR"

dra_activate
dra_pin_threads "${SLURM_CPUS_PER_TASK:-4}"

echo "Config: $CONFIG_PATH  Chance: $CHANCE_SUMMARY  Output: $OUTPUT_DIR"
python -m eeg_adhd_epilepsy.analysis.subgroup_transfer \
    --config "$CONFIG_PATH" \
    --chance-summary "$CHANCE_SUMMARY" \
    --fits-parquet "$FITS_PARQUET" \
    --predictions-dir "$PREDICTIONS_DIR" \
    --participants-tsv "$PARTICIPANTS_TSV" \
    --output-dir "$OUTPUT_DIR"
