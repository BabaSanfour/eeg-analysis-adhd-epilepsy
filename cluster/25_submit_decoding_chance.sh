#!/usr/bin/env bash
#SBATCH --job-name=eeg_decoding_chance
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --array=0-23
#SBATCH --mail-type=NONE
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"

# Sharded summary and chance-table computation from extracted per-cell predictions.
# Default MODE=shard runs a Slurm array writing shards under SHARDS_DIR;
# merge afterwards with:
#   cluv submit <cluster> cluster/25_submit_decoding_chance.sh --array=0 --time=00:30:00 -- MODE=merge
MODE=${MODE:-shard}
CONFIG_PATH=${CONFIG_PATH:-$PROJECT_ROOT/configs/analyses/decoding/summary.yaml}
EXTRACT_DIR=${EXTRACT_DIR:-$RESULTS_ROOT/decoding_extract}
FITS_PARQUET=${FITS_PARQUET:-$EXTRACT_DIR/fits.parquet}
PREDICTIONS_DIR=${PREDICTIONS_DIR:-$EXTRACT_DIR/predictions}
OUTPUT_DIR=${OUTPUT_DIR:-$RESULTS_ROOT/decoding_summary}
SHARDS_DIR=${SHARDS_DIR:-$OUTPUT_DIR/shards}
N_SHARDS=${N_SHARDS:-24}
SHARD_IDX=${SLURM_ARRAY_TASK_ID:-0}

require_file "$CONFIG_PATH"
mkdir -p "$OUTPUT_DIR" "$SHARDS_DIR"

dra_activate
THREADS=${SLURM_CPUS_PER_TASK:-16}
dra_pin_threads 1

if [[ "$MODE" == "merge" ]]; then
    echo "Merging $N_SHARDS chance shards from $SHARDS_DIR into $OUTPUT_DIR"
    python -m eeg_adhd_epilepsy.analysis.decoding_summary merge \
        --config "$CONFIG_PATH" \
        --shards-dir "$SHARDS_DIR" \
        --output-dir "$OUTPUT_DIR" \
        --n-shards "$N_SHARDS"
    exit 0
fi

require_file "$FITS_PARQUET"
require_dir "$PREDICTIONS_DIR"

echo "Shard $((SHARD_IDX + 1))/$N_SHARDS  Predictions: $PREDICTIONS_DIR  Output: $SHARDS_DIR"

python -m eeg_adhd_epilepsy.analysis.decoding_summary chance-tables \
    --config "$CONFIG_PATH" \
    --fits-parquet "$FITS_PARQUET" \
    --predictions-dir "$PREDICTIONS_DIR" \
    --output-dir "$SHARDS_DIR" \
    --shard-idx "$SHARD_IDX" \
    --n-shards "$N_SHARDS" \
    --n-jobs "$THREADS"
