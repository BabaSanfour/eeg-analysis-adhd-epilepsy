#!/usr/bin/env bash
#SBATCH --job-name=eeg_attribution_summary
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --mail-type=NONE
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"

CONFIG_PATH=${CONFIG_PATH:-$PROJECT_ROOT/configs/analyses/decoding/attribution.yaml}
EXTRACT_DIR=${EXTRACT_DIR:-$RESULTS_ROOT/decoding_extract}
FITS_PARQUET=${FITS_PARQUET:-$EXTRACT_DIR/fits.parquet}
PREDICTIONS_DIR=${PREDICTIONS_DIR:-$EXTRACT_DIR/predictions}
OUTPUT_DIR=${OUTPUT_DIR:-$RESULTS_ROOT/attribution}
N_JOBS=${N_JOBS:-${SLURM_CPUS_PER_TASK:-8}}

require_file "$CONFIG_PATH"
require_file "$FITS_PARQUET"
require_dir "$PREDICTIONS_DIR"
require_dir "$RESULTS_ROOT"
mkdir -p "$OUTPUT_DIR"

dra_activate
dra_pin_threads 1

echo "Config: $CONFIG_PATH  Output: $OUTPUT_DIR  Jobs: $N_JOBS"
python -m eeg_adhd_epilepsy.analysis.attribution_summary \
    --config "$CONFIG_PATH" \
    --fits-parquet "$FITS_PARQUET" \
    --predictions-dir "$PREDICTIONS_DIR" \
    --results-root "$RESULTS_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --n-jobs "$N_JOBS"
