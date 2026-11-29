#!/usr/bin/env bash
#SBATCH --job-name=eeg_archive_dimred
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=hamza.abdelhedi@umontreal.ca

# Archive every finished run folder of one epoch variant to the project, at its path
# under the scratch root: $SCRATCH_ROOT/<path>/<run> -> $DATA_ROOT/<path>/<run>.tar.zst.
# RUNS=dim_reduction (default): a run is finished once the REPORTS_ONLY job of 11-13 has
# written its _RUN_SUCCESS; submit this after it (--dependency=afterany).
# RUNS=decoding: submit after 16 (it reads the saved predictions) with RUN_DIRS set to
# one cohort's folders, e.g. RUN_DIRS='<dataset_name>/*'. Its runs end in _SUCCESS or
# _PARTIAL (a skipped unit makes a run partial), and 15 writes _PARTIAL while it runs,
# so only that cohort's folders are taken.
# Once the archive lists as many files as the folder, the folder's artifacts/ (one entry
# per fit) are deleted; its tables, config and status stay on scratch. A rerun into a
# pruned folder fits again. Jobs running at once skip each other's folders.
# An archive already on the project is never replaced, so a partial rerun cannot
# overwrite a complete archive: REPLACE=1 replaces it, for a folder restored from its
# archive and refitted (e.g. one scope rerun after a fix).
# Where compute nodes see the project read-only (trillium), the archives are staged
# under $SCRATCH_ROOT/archive and the artifacts kept; cluster/14c_move_archives.sh, on a
# login node, then moves them to the project and deletes the artifacts.

set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-$PWD}
source "$PROJECT_ROOT/cluster/env.sh"
dra_epochs_variant
RUN_DIRS=${RUN_DIRS:-*/*}
case ${RUNS:-dim_reduction} in
    dim_reduction) root=$DIM_REDUCTION_ROOT; markers=(_RUN_SUCCESS) ;;
    decoding)
        [[ $RUN_DIRS != '*/*' ]] || { echo "RUNS=decoding needs RUN_DIRS" >&2; exit 1; }
        root=$DECODING_ROOT; markers=(_SUCCESS _PARTIAL) ;;
    *) echo "RUNS must be dim_reduction or decoding, not $RUNS" >&2; exit 1 ;;
esac
require_dir "$root"
if [[ -w $DATA_ROOT ]]; then archive_root=$DATA_ROOT; else archive_root=$SCRATCH_ROOT/archive; fi

runs=()
for name in "${markers[@]}"; do
    for marker in "$root"/$RUN_DIRS/"$name"; do
        if [[ -e $marker ]]; then runs+=("$(dirname "$marker")"); fi
    done
done

status=0
# A job killed mid-archive (time limit) frees the folder and leaves nothing partial.
current=""
trap '[[ -z $current ]] || { rm -f "$tmp"; rmdir "$current/.archiving"; }' EXIT
trap 'exit 1' TERM INT
for run in ${runs[@]+"${runs[@]}"}; do
    archive=$archive_root/${run#"$SCRATCH_ROOT"/}.tar.zst
    [[ -d $run/artifacts ]] || continue
    # A staged archive waits for 14c.
    if [[ $archive_root != "$DATA_ROOT" && -e $archive ]]; then continue; fi
    if [[ -e $archive && ${REPLACE:-0} != 1 ]]; then
        echo "$archive exists; kept (REPLACE=1 replaces it)" >&2
        status=1
        continue
    fi
    mkdir "$run/.archiving" 2>/dev/null || continue
    current=$run
    tmp=$(dirname "$archive")/.$(basename "$archive").partial
    mkdir -p "$(dirname "$archive")"
    files=$(find "$run" -type f | wc -l)
    # A failed archive (quota) frees the folder and leaves nothing partial.
    if ! tar -C "$(dirname "$run")" --exclude=.archiving -cf - "$(basename "$run")" |
        zstd -T"${SLURM_CPUS_PER_TASK:-1}" -3 -q -o "$tmp"; then
        rm -f "$tmp"
        rmdir "$run/.archiving"
        current=""
        echo "$run: archive failed; kept" >&2
        status=1
        continue
    fi
    archived=$(zstd -q -dc "$tmp" | tar -tvf - | grep -c '^-' || true)
    # The run list is taken at the start: a run reopened since (a scope job clears its
    # marker) is being fitted again, so its archive is dropped and its artifacts kept.
    reopened=1
    for name in "${markers[@]}"; do [[ -e $run/$name ]] && reopened=0; done
    if (( reopened )); then
        rm -f "$tmp"
        echo "$run: reopened while archiving; kept" >&2
    elif (( files == archived )); then
        mv -f "$tmp" "$archive"
        if [[ $archive_root == "$DATA_ROOT" ]]; then rm -rf "$run/artifacts"; fi
        echo "$archive: $files files"
    else
        rm -f "$tmp"
        echo "$run: $files files but $archived archived; kept" >&2
        status=1
    fi
    rmdir "$run/.archiving"
    current=""
done
exit $status
