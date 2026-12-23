# Cluster (SLURM) submission scripts

Scripts are numbered in execution order. Each script activates the venv, sets
thread/cache env, validates its inputs, and runs one stage. No script names a
cluster: jobs are submitted with [cluv](https://github.com/mila-iqia/cluv) from
the project root on your own machine.

```bash
uv tool install cluster-uv      # once
cluv login fir trillium trillium-gpu   # opens the SSH connections (asks for MFA)

# CPU stage, on fir; every stage from 05 runs once per epoch variant
cluv submit fir cluster/07_submit_merge_descriptors.sh -- EPOCHS_DESC=base
cluv submit fir cluster/07_submit_merge_descriptors.sh -- EPOCHS_DESC=baserejected

# GPU stage, on fir: the rrg allocation there is CPU only, so def-kjerbi, plus
# the GPU slice, CPUs and memory
cluv submit fir cluster/17_submit_foundation_decode.sh --account=def-kjerbi \
    --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1 --cpus-per-task=1 --mem=32G

# GPU stage, on trillium: one full H100 with 24 cores (from [tool.cluv]), shared
# by several fits at once
cluv submit trillium-gpu cluster/17_submit_foundation_decode.sh -- FOUNDATION_N_JOBS=4

# CPU stage on whole nodes (trillium, def-kjerbi; fir, rrg-kjerbi_cpu): cluster/pack.sh
# runs the TASKS tasks of a stage script (its full array size) from one queue shared by
# the nodes of its array, PACK at a time per node; a slot that finishes takes the next
# task nobody has taken (TASK_CPUS gives each task more than its share of the cores)
# (TASKS = the script's array size, e.g. 7 configs x 3 scopes = 21 for one family)
cluv submit trillium cluster/pack.sh --array=1-2 -- \
    SCRIPT=cluster/11_batch_run_dim_reduction.sh PACK=6 TASKS=21 EPOCHS_DESC=base \
    CONFIGS_DIR=configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects

# variables of a script go after `--`; paths are relative to the project root
cluv submit fir cluster/17_submit_foundation_decode.sh --array=1 ... \
    -- MODELS=cbramod COHORT_CONFIG=configs/cohorts/checks/finetune_eo_vs_ec.yaml
```

`cluv submit` needs a clean git tree. It pushes the commit, checks it out in
`$HOME/eeg_analysis_adhd_epilepsy` on the cluster, runs `uv sync` there (the
environment is `uv.lock`), and submits with the account and GPU request of that
cluster from `[tool.cluv]` in `pyproject.toml`. Slurm logs go to
`$SCRATCH/logs/eeg_analysis_adhd_epilepsy/<cluster>_<jobid>/` and are copied back
to `logs/` here by `cluv sync`.

Every cluster has the same layout: inputs under
`/project/rrg-kjerbi/shared/eeg-adhdh-epilepsy` (`BIDS/`, `csv/`), outputs under
`$SCRATCH/eeg-epilepsy-adhd`. trillium-gpu takes GPU stages only (08, 17), trillium
the CPU stages through `pack.sh`; their compute nodes have no internet. Jobs on every cluster read model weights
from `$HF_HOME` and the report scripts from a cache on scratch; fill both once per
cluster, on a login node:

```bash
cd ~/eeg_analysis_adhd_epilepsy
HF_HOME=$SCRATCH/eeg-epilepsy-adhd/hf_home .venv/bin/python -c "
from coco_pipe.decoding import get_foundation_model_spec
from huggingface_hub import snapshot_download
for key in 'cbramod labram reve luna steegformer_large steegformer_largev2'.split():
    spec = get_foundation_model_spec(key)
    snapshot_download(spec.hub_repo, revision=spec.checkpoint_revision)"
COCO_PIPE_REPORT_ASSET_CACHE=$SCRATCH/eeg-epilepsy-adhd/coco_pipe_report_assets \
    .venv/bin/python -c "from coco_pipe.report._assets import vendor_assets; vendor_assets()"
```

## Order

| # | Script | Stage | Shape |
|---|--------|-------|-------|
| 01 | `01_submit_to_bids.sh` | raw → BIDS + pre-base QC | single (all subjects) |
| 02 | `02_tar_raw_data.sh` | archive raw data | single |
| 03 | `03_submit_base_cleaning.sh` | BIDS → `desc-base` derivatives + QC | single (all subjects) |
| 04 | `04_submit_epochs.sh` | `desc-base` → condition epochs | single |
| 04b | `04b_submit_consolidate_epochs.sh` | epochs of one variant → one `task-clinical_desc-<variant>_cond-<condition>_epo.joblib` per condition in `derivatives/preproc` (project), read by 11 and 17 instead of the FIF files when it exists; rerun after 04 | single (per variant) |
| 05 | `05_submit_extract_descriptors_array.sh` | epochs → descriptor shards (scratch) | array (per metadata row) |
| 06 | `06_verify_descriptors.sh` | audit shard completeness + QC before merge | single |
| 07 | `07_submit_merge_descriptors.sh` | shards → combined tables (project) | single |
| 07b | `07b_submit_archive_descriptors.sh` | shards → one validated `shards.tar.zst` on the project; scratch shards deleted | single |
| 08 | `08_submit_foundation_embeddings.sh` | epochs → per-recording embedding files, one `coco-pipe-<model>` dataset per model (scratch) | single (per variant, one H100 shared by 12 processes, each a model and some of its weight sets) |
| 09 | `09_submit_align_subject_embeddings.sh` | all-recordings window file (project, from 10) → LEACE-erased window file of every recording (project) | array (per weight set of one model and variant, CPU; after 10) |
| 10 | `10_submit_merge_foundation_embeddings.sh` | per-recording embedding files (scratch) → one file per label and view of every recording, manifests, dataset files (project) | single (per model, both variants and every weight set) |
| 10b | `10b_submit_archive_embeddings.sh` | per-recording embedding files → one `desc-<label>_shards.tar.zst` per label on the project; scratch copy deleted after the entry-count check | single (per model) |
| 11 | `11_batch_run_dim_reduction.sh` | raw 2D/3D dim-reduction | array (per cohort) |
| 12 | `12_batch_run_dim_reduction_descriptors.sh` | descriptor 2D/3D dim-reduction | array (per cohort) |
| 13 | `13_batch_run_dim_reduction_foundation.sh` | foundation 2D/3D dim-reduction | array (cohorts × raw/aligned spaces × representations) |
| 14b | `14b_submit_archive_dim_reduction.sh` | finished dim-reduction (`RUNS=dim_reduction`, pruning `artifacts/`) or decoding (`RUNS=decoding`, keeping scratch tables) run folders → one `.tar.zst` each on the project | single (after each 11-13 reports job, or 16/18) |
| 14c | `14c_move_archives.sh` | archives 14b staged on scratch (trillium) → the project; their `artifacts/` deleted | login node, `bash`, not submitted |
| 15 | `15_submit_classical_decode.sh` | descriptor + saved-foundation classical decoding | array (descriptor + models × representations) |
| 15b | `15b_submit_variance_diagnostics.sh` | subject/label variance diagnostics of the saved foundation embeddings (raw and cross-fitted LEACE) | array (per model; after stage 10, before stage 16) |
| 16 | `16_submit_compare_classical_decode.sh` | aggregate stage-15 decoding results | single (run after stages 15 and 15b) |
| 17 | `17_submit_foundation_decode.sh` | direct foundation decoding | array (per model, GPU) |
| 18 | `18_submit_compare_foundation_decode.sh` | aggregate stage-17 decoding results | single (run after stage 17) |
| 19 | `19_submit_child_level.sh` | child-level decoding (mean / attention pooling, descriptor fusion, stacking; each model a resumable unit) | single (after stages 08 and 06) |
| 20 | `20_submit_main_decoding.sh` | stages 15–18 one-cohort integration runner | single (CPU/GPU branches via `sbatch`) |
| 22 | `22_submit_medication_contrast.sh` | medication contrasts (unmedicated vs medicated ADHD against controls, normalisation axis, drugs) | array (per pooled family / stratum config × matching scheme) |
| 25 | `25_submit_decoding_chance.sh` | empirical chance bands (1,000 diagnosis shuffles) on saved per-child score matrices | array (sharded across score matrices) |
| 26 | `26_submit_decoding_extract.sh` | extract `fits.parquet` and per-cell `predictions/*.parquet` from completed decoding sweeps | single (filterable via YAML selection) |

Stages 01, 03, 04, 07 and 10 end by running the BIDS validator on the dataset they
wrote (`validate_bids` in `env.sh`); the job fails when it reports an error. Each
derivative tree has a `.bidsignore` for the files BIDS does not define.


## Common environment variables

| Variable | Meaning | Default |
|----------|---------|---------|
| `PROJECT_ROOT` | repo checkout on the cluster | the job's working directory |
| `DATA_ROOT` | shared inputs | `/project/rrg-kjerbi/shared/eeg-adhdh-epilepsy` |
| `BIDS_ROOT` | BIDS dataset root | `$DATA_ROOT/BIDS` |
| `METADATA_PATH` | subject labels read by the analyses | `$BIDS_ROOT/participants.tsv` |
| `PATIENTS_CSV` | patient metadata stage 01 writes `participants.tsv` from | `$DATA_ROOT/csv/patients_metadata_clean.csv` |
| `RAW_ROOT` | raw recordings (01 only) | `$DATA_ROOT/raw_data` |
| `VENV_PATH` | virtualenv | `$PROJECT_ROOT/.venv` |
| `SCRATCH_ROOT` | scratch root for outputs | `$SCRATCH/eeg-epilepsy-adhd` |
| `HF_HOME` | model weights cache | `$SCRATCH_ROOT/hf_home` |
| `REPORTS_ROOT` | generated reports | `$SCRATCH_ROOT/reports` |
| `EPOCHS_DESC` | epoch variant of stages 04b-20: `base` or `baserejected` (required) | — |
| `DESCRIPTOR_SHARDS_ROOT` | per-subject descriptor shards (05, 06) | `$SCRATCH_ROOT/BIDS/derivatives/signal_features/descriptors_$EPOCHS_DESC` |
| `DESCRIPTORS_ROOT` | merged descriptor tables and shard archive (07, 07b) | `$BIDS_ROOT/derivatives/signal_features/descriptors_$EPOCHS_DESC` |
| `EMBEDDING_SCRATCH_ROOT` | per-recording embedding files (08), in `coco-pipe-<model>/` | `$SCRATCH_ROOT/BIDS/derivatives` |
| `EMBEDDING_PROJECT_ROOT` | the all-recordings embedding files (09, 10) and their archives (10b), read by 13, 15, 19, 20 | `$BIDS_ROOT/derivatives` |
| `RESULTS_ROOT` | group-level results, outside the BIDS dataset | `$SCRATCH_ROOT/results` |
| `DECODING_ROOT` | decoding checkpoints/results | `$RESULTS_ROOT/decoding_$EPOCHS_DESC` |
| `DIM_REDUCTION_ROOT` | dim-reduction checkpoints/results | `$RESULTS_ROOT/dim_reduction_$EPOCHS_DESC` |
| `VARIANCE_DIAGNOSTICS_ROOT` | variance diagnostics, read by the comparison reports (16, 20) | `$RESULTS_ROOT/variance_diagnostics` |
| `OVERWRITE` | `1` to force reprocessing (01, 11, 12, 13, 19, 20) | `0` |
| `MATCHED` | `1` to match each cohort's groups on sex, age (years) and the cohort's `match_covariates` (`--matched`, outputs `<dataset_name>_matched`; 11-20). Submit once without and once with it, with the same configs and `--array` bounds | `0` |

Stage 04 writes two epoch variants: `desc-base` (every epoch) and
`desc-baserejected` (the epochs overlapping a `BAD_` annotation dropped). Every
stage from 05 runs once per variant (`EPOCHS_DESC`), into its own roots and its
own reports folder (`$REPORTS_ROOT/$EPOCHS_DESC`), so the two never mix. A model
that re-epochs the continuous recording drops, with `baserejected`, the same
epochs stage 04 does.

For 1–30 Hz sensitivity descriptor runs, `cluster/05_submit_extract_descriptors_array.sh`
takes `CONFIG_PATH=configs/descriptors_30hz.yaml`. Set `DESCRIPTOR_SHARDS_ROOT` as well
(e.g. `DESCRIPTOR_SHARDS_ROOT=$SCRATCH_ROOT/BIDS/derivatives/signal_features/descriptors_${EPOCHS_DESC}_30hz`)
so the 1–30 Hz shards do not write into the default 1–45 Hz folder; pass the matching
`DESCRIPTOR_SHARDS_ROOT` and `DESCRIPTORS_ROOT` to stages 06 and 07.

`BIDS_ROOT` remains the input dataset on project storage. The decoding and
dimensionality-reduction roots are independent output locations, so moving those
two derivative trees to scratch does not change run hashes or prevent checkpoint
resume.

Stage 08 is one job per variant on trillium-gpu: eight processes share the H100,
each running one model with some of its weight sets (`PROCESSES` in the script).
A resubmission skips every recording whose files already hold its windows, made
with the same settings (the files' `config_hash`), and rewrites any other. Each
label's `desc-<label>_manifest.json` lists the recordings written, done, skipped
(no EO or EC epochs) and failed; a failed recording fails the job. After extraction,
submit stage 10 merge manually; then 10b archive and 09 alignment, in any order (09
reads the merged window files on the project, not the per-recording ones).

## Two-config analysis stages (09, 11–13, 15–18)

Analysis stages take a **cohort** config (`configs/cohorts/...`, the dataset +
clinical question) **and** an **analysis** config (`configs/analyses/<type>/...`,
the method). See `../configs/README.md`.

- **09 (subject erasure)** writes, per weight set, the window vectors with
  subject identity erased by LEACE, fitted on every window with its condition,
  for the descriptive plots (decoding fits LEACE in its folds). EA and RA are not
  used: per-subject recentering removes diagnosis by construction, and a
  reference over mixed conditions adds the recording protocol (HANDOFF, fix 5).
- **10 (foundation merge)** writes one model's all-recordings file per label and
  view, checked against each label's manifest, and the dataset files.
- **11 / 12 / 13 (dim-reduction)** sweep every cohort under `CONFIGS_DIR`
  (default `configs/cohorts`) paired with the input-specific `ANALYSIS_CONFIG`
  (`configs/analyses/dim_reduction/{raw,descriptors,foundation}.yaml`). The
  analysis config now drives the full mode sweep **in-process** (one process
  loads each condition once and reduces every analysis mode), so the `--array`
  bound is `cohorts × scopes` for 11/12, and `scopes × cohorts × representation
  spaces × representations` for 13 (epoch/recording, run separately). Each base
  model contributes `none` and `leace`; explicit
  pooling variants such as `reve_pool-attention` are raw-only. A
  guard fails the job loudly if `#SBATCH --array=1-N` is stale; set `CONFIGS_DIR`
  to a subtree (or `BASE_MODELS` / `ALIGNMENT_TRANSFORMS` /
  `RAW_ONLY_MODELS` / `REPRESENTATIONS` for 13) to narrow the sweep.
- **14b (dim-reduction and decoding archive)** runs after each `REPORTS_ONLY=1` job of
  11-13 (`--dependency=afterany`) with `RUNS=dim_reduction` (default), or after 16/18 with
  `RUNS=decoding` and `RUN_DIRS='<dataset_name>/*'`. Every finished run folder (`_RUN_SUCCESS`
  for dim-reduction; `_SUCCESS` or `_PARTIAL` for decoding, replacing any existing archive)
  goes to the project as one `.tar.zst` at its path under the scratch root. In dim-reduction
  mode, once the archive lists as many files as the folder and the run is still closed,
  `artifacts/` is deleted while `runs/` inventories stay on scratch; in decoding mode, the
  compact run tables and `runs/` stay intact on scratch. Unfinished folders are left alone.
  On trillium, compute nodes see the project read-only: 14b stages the archives under
  `$SCRATCH_ROOT/archive` and keeps the artifacts. Then run `bash cluster/14c_move_archives.sh`
  on a login node: it rsyncs them to the project and, for each archive whose project copy
  has the same size, deletes the staged file and the folder's `artifacts/`. Rerun it to
  finish a cut-off move.
- **17 (direct foundation decoding)** trains on epochs and reports both levels
  from one run: every metric per epoch, and as `<metric>_by_recording` on the mean
  probability of each recording's test epochs.
- **15 (classical decoding)** runs one descriptor baseline plus every configured
  base foundation model × representation. Each foundation task evaluates raw and
  fold-local LEACE in the same run, so both use identical folds. Array tasks suppress the
  shared report to avoid concurrent writes.
- **16 (classical comparison)** reads every completed stage-15 result and writes
  the shared head-to-head and foundation-transform reports.
- **17 (foundation decoding)** runs one GPU task per configured model using raw
  EEG epochs. Each task evaluates the configured fine-tuning modes (`full` and `lora` for
  pretrained foundation models; `full` across 10 random seeds for supervised CNNs),
  while suppressing the shared report to avoid concurrent writes.
- **18 (foundation comparison)** reads every completed stage-17 result and writes
  `foundation_decoding_comparison.html` and CSV outputs containing full-fine-tuning,
  LoRA, and capability results for every model, and refreshes the cohort head-to-head
  report.
- **20 (main smoke runner)** runs the hardcoded
  `medicated_adhd_vs_controls/pooled/01_all_subjects/total.yaml` cohort
  serially: descriptor decoding, saved-embedding transforms at both
  representations (epoch, recording), direct epoch-level linear/full/LoRA
  decoding, and both shared comparison stages. A representative default
  (`cbramod`) keeps it bounded; expand `SAVED_MODELS` or `DIRECT_MODELS` for
  backend-wide coverage. It
  intentionally leaves account/time/memory/CPU/GPU resources to the `sbatch`
  command; submit the CPU and GPU branches separately to avoid mixed-allocation
  waste. They are for end-to-end checks of the main cohort, not the full cohort
  grid. Stage 20 exposes descriptor and saved-embedding classical decoding only
  through the independent `descriptors` and `embeddings` modes.

For script 20, submit the CPU and GPU branches separately:

```bash
sbatch --account=rrg-kjerbi --time=24:00:00 --cpus-per-task=16 --mem=128G \
  cluster/20_submit_main_decoding.sh descriptors

sbatch --account=rrg-kjerbi --time=24:00:00 --cpus-per-task=16 --mem=128G \
  cluster/20_submit_main_decoding.sh embeddings

sbatch --account=def-kjerbi --time=24:00:00 --cpus-per-task=8 --mem=128G \
  --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1 \
  cluster/20_submit_main_decoding.sh foundation
```

## Foundation stages (08–10, 13, 15–18, 20)

Stages **08**, **17**, and the foundation branch of **20** need a GPU
(`--gres=gpu:1`). Stages **09** (alignment), **10** (merge), **13**
(foundation dim-reduction), **15** (classical decoding over saved embeddings),
**16** (classical comparison), and **18** (foundation comparison) are CPU-only.
For **20**, pass `--gres`
only when submitting `foundation` or `all`; use separate `descriptors`,
`embeddings` and `foundation` submissions to avoid reserving a GPU for classical
decoding.

Submit stage 15 and its comparison dependency explicitly:

```bash
stage15_job=$(sbatch --parsable cluster/15_submit_classical_decode.sh)
sbatch --dependency=afterok:"$stage15_job" \
  cluster/16_submit_compare_classical_decode.sh
```

Submit stage 17 and its comparison dependency the same way:

```bash
stage17_job=$(sbatch --parsable cluster/17_submit_foundation_decode.sh)
sbatch --dependency=afterok:"$stage17_job" \
  cluster/18_submit_compare_foundation_decode.sh
```

## Local runs

For a local, single-machine run (no SLURM), use the direct stage targets in the
top-level `Makefile` — see the repo README.
