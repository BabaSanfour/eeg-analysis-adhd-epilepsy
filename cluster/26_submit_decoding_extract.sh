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
# Override RESULTS_ROOT, OUTPUT_DIR, CONFIG_PATH, SELECTION_CONFIG, or filter vars after `--`.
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
if [ -n "${VARIANTS:-}" ]; then
    read -r -a _vals <<< "$VARIANTS"
    EXTRA_ARGS+=(--variant "${_vals[@]}")
fi
if [ -n "${VARIANT_DIRS:-}" ]; then
    read -r -a _vals <<< "$VARIANT_DIRS"
    for _spec in "${_vals[@]}"; do
        EXTRA_ARGS+=(--variant-dir "$_spec")
    done
fi
if [ -n "${COHORTS:-}" ]; then
    read -r -a _vals <<< "$COHORTS"
    EXTRA_ARGS+=(--cohort "${_vals[@]}")
fi
if [ -n "${COHORT_PREFIXES:-}" ]; then
    read -r -a _vals <<< "$COHORT_PREFIXES"
    EXTRA_ARGS+=(--cohort-prefix "${_vals[@]}")
fi
if [ -n "${TARGETS:-}" ]; then
    read -r -a _vals <<< "$TARGETS"
    EXTRA_ARGS+=(--target "${_vals[@]}")
fi
if [ -n "${SCOPES:-}" ]; then
    read -r -a _vals <<< "$SCOPES"
    EXTRA_ARGS+=(--scope "${_vals[@]}")
fi
if [ -n "${KINDS:-}" ]; then
    read -r -a _vals <<< "$KINDS"
    EXTRA_ARGS+=(--kind "${_vals[@]}")
fi

echo "Config: $CONFIG_PATH  Results: $RESULTS_ROOT  Output: $OUTPUT_DIR"

python -m eeg_adhd_epilepsy.analysis.decoding_extract \
    --config "$CONFIG_PATH" \
    --participants-tsv "$METADATA_PATH" \
    --results-root "$RESULTS_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    "${EXTRA_ARGS[@]}"
