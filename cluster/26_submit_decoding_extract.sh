#!/usr/bin/env bash
#SBATCH --job-name=eeg_decoding_extract
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --mail-type=NONE
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"

# Extract fits.parquet and per-cell predictions/<cell>.parquet from completed decoding sweeps.
# Override RESULTS_ROOT, OUTPUT_DIR, CONFIG_PATH, or SELECTION_CONFIG after `--`.
CONFIG_PATH=${CONFIG_PATH:-$PROJECT_ROOT/configs/analyses/decoding/extract.yaml}
OUTPUT_DIR=${OUTPUT_DIR:-$RESULTS_ROOT/decoding_extract}

require_file "$CONFIG_PATH"
require_file "$METADATA_PATH"
require_dir "$RESULTS_ROOT"
mkdir -p "$OUTPUT_DIR"

dra_activate
dra_pin_threads "${SLURM_CPUS_PER_TASK:-4}"

EXTRA_ARGS=()
if [ -n "${SELECTION_CONFIG:-}" ]; then
    require_file "$SELECTION_CONFIG"
    EXTRA_ARGS+=(--selection-config "$SELECTION_CONFIG")
fi

echo "Config: $CONFIG_PATH  Results: $RESULTS_ROOT  Output: $OUTPUT_DIR"

python -m eeg_adhd_epilepsy.analysis.decoding_extract \
    --config "$CONFIG_PATH" \
    --participants-tsv "$METADATA_PATH" \
    --results-root "$RESULTS_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    "${EXTRA_ARGS[@]}"
