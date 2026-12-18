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

# Sharded chance-band and five-part fair-score computation on saved per-child score matrices.
# Override MATRIX_DIR and OUTPUT_DIR after `--` on `cluv submit` when needed.
MATRIX_DIR=${MATRIX_DIR:-$RESULTS_ROOT/decoding_summary/matrices}
OUTPUT_DIR=${OUTPUT_DIR:-$RESULTS_ROOT/decoding_summary/chance_shards}
N_SHARDS=${N_SHARDS:-24}
SHARD_IDX=${SLURM_ARRAY_TASK_ID:-0}
N_SHUFFLES=${N_SHUFFLES:-1000}
N_REPEATS=${N_REPEATS:-200}
N_BOOTSTRAP=${N_BOOTSTRAP:-200}
COVERAGE_FRACTION=${COVERAGE_FRACTION:-0.80}

require_dir "$MATRIX_DIR"
mkdir -p "$OUTPUT_DIR"

dra_activate
THREADS=${SLURM_CPUS_PER_TASK:-16}
dra_pin_threads 1

echo "Shard $((SHARD_IDX + 1))/$N_SHARDS  Matrices: $MATRIX_DIR  Output: $OUTPUT_DIR"

python -m eeg_adhd_epilepsy.analysis.decoding_summary shard \
    --config "$PROJECT_ROOT/configs/analyses/decoding/summary.yaml" \
    --matrix-dir "$MATRIX_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --shard-idx "$SHARD_IDX" \
    --n-shards "$N_SHARDS" \
    --n-jobs "$THREADS" \
    --n-shuffles "$N_SHUFFLES" \
    --n-repeats "$N_REPEATS" \
    --n-bootstrap "$N_BOOTSTRAP" \
    --coverage-fraction "$COVERAGE_FRACTION"
