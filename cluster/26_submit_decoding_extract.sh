#!/usr/bin/env bash
#SBATCH --job-name=eeg_decoding_extract
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --mail-type=NONE
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"

CONFIG_PATH=${CONFIG_PATH:-$PROJECT_ROOT/configs/analyses/decoding/extract.yaml}
OUTPUT_DIR=${OUTPUT_DIR:-$RESULTS_ROOT/decoding_extract}

require_file "$CONFIG_PATH"
require_dir "$RESULTS_ROOT"
mkdir -p "$OUTPUT_DIR"

dra_activate
dra_pin_threads "${SLURM_CPUS_PER_TASK:-4}"

echo "Config: $CONFIG_PATH  Results: $RESULTS_ROOT  Output: $OUTPUT_DIR"
eeg-decoding-extract \
    --config "$CONFIG_PATH" \
    --results-root "$RESULTS_ROOT" \
    --output-dir "$OUTPUT_DIR"
