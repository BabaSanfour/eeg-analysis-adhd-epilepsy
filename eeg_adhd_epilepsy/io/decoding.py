"""Pure decoding-artifact I/O: extracted predictions and saved sweep results."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from coco_pipe.decoding import read_sweep
from coco_pipe.io import read_json, read_table

logger = logging.getLogger(__name__)


def load_cell_predictions(
    predictions_dir: Path, *, cohort: str, target: str, matched: bool, scope: str, kind: str
) -> dict[tuple[str, str], pd.DataFrame]:
    """Read one extracted per-cell predictions parquet grouped by ``(fit, Model)``."""
    tag = "matched" if matched else "unmatched"
    fn = f"{cohort}__{target}__{tag}__{scope}__{kind}.parquet"
    preds = read_table(Path(predictions_dir).expanduser() / fn, drop_all_empty=False)
    keys = [preds["fit"].astype(str), preds["Model"].astype(str)]
    return {(str(f), str(m)): part for (f, m), part in preds.groupby(keys, sort=False)}


def saved_result(sweep: Any, fit: str) -> tuple[Any, str]:
    """A fit of a run's :class:`~coco_pipe.decoding.Sweep`, or ``None`` and why: no record,
    or its last run failed (a model that raised inside the fit makes a failed record)."""
    rows = sweep.results[sweep.results["fit"] == fit]
    failed = rows[rows["status"] != "success"]
    if not failed.empty:
        return None, str(failed["reason"].iloc[0])
    if rows.empty:
        return None, "no successful run"
    return sweep.result(fit), ""


def load_fit_predictions(
    cohort_root: Path, target: str, include: str | None = None, exclude: str | None = None
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield ``(name, predictions)`` for every saved fit of ``target`` under ``cohort_root`` whose
    last run succeeded (a failed unit is skipped with its reason)."""
    for runs_path in sorted(Path(cohort_root).glob("*/runs/sweep_runs.json")):
        sweep = read_sweep(runs_path.parent.parent)
        if sweep.results.empty or "fit" not in sweep.results.columns:
            continue
        selected: dict[str, str] = {}
        for fit, rows in sweep.results.groupby("fit"):
            fit_id = str(fit)
            name = f"{sweep.root.name}/{fit_id}"
            if f"_{target}_" not in Path(fit_id).name:
                continue
            if (include and not re.search(include, name)) or (exclude and re.search(exclude, name)):
                continue
            failed = rows[rows["status"] != "success"]
            if not failed.empty:
                logger.warning("%s skipped: %s", name, failed["reason"].iloc[0])
                continue
            selected[fit_id] = name
        if not selected:
            continue
        preds = sweep.predictions(sweep.results[sweep.results["fit"].astype(str).isin(selected)])
        if preds.empty:
            continue
        for fit_id, fit_preds in preds.groupby(preds["fit"].astype(str), sort=True):
            # probability columns of classes this fit lacks are empty (other fits fill them)
            yield selected[fit_id], fit_preds.dropna(axis=1, how="all")


def load_sfs10_fold_selections(
    fits_df: pd.DataFrame,
    results_root: str | Path,
    *,
    group: Mapping[str, Any],
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, int]:
    """Read SFS-10 fold picks via ``coco_pipe.decoding.read_sweep`` -> ``(picked, n_folds)``."""
    sub_fits = fits_df.query(
        "matched and kind == 'descriptors' and representation == 'recording' "
        "and status == 'success' and analysis_mode == 'flat' and selection_mode == 'sfs' "
        f"and cohort == {str(group['cohort'])!r} and target == {str(group['target'])!r}"
    )
    sub_fits = sub_fits[sub_fits["scope"].isin(config["scopes"])]
    sweeps: dict[Path, Any] = {}
    root, fold_frames, n_folds = Path(results_root).expanduser(), [], 0
    for fit_idx, (_, fit_row) in enumerate(sub_fits.iterrows()):
        variant, _, cohort_name, run_name, raw_fit = str(fit_row["fit"]).split("__", 4)
        run_dir = root / str(config["variants"][variant]) / f"{cohort_name}_matched" / run_name
        if run_dir not in sweeps:
            sweeps[run_dir] = read_sweep(run_dir)
        selected = sweeps[run_dir].result(raw_fit).get_selected_features(str(fit_row["model"]))
        n_folds += int(selected["Fold"].nunique())
        picked = selected.loc[selected["Selected"].astype(bool), ["Fold", "FeatureName"]]
        fold_frames.append(picked.assign(fit_idx=fit_idx))
    return pd.concat(fold_frames, ignore_index=True), n_folds


def load_medication_contrast_grid(path: Path) -> dict[str, Any]:
    """Load the multi-scheme medication-contrast JSON grid."""
    src = Path(path).expanduser()
    return {**dict(read_json(src)), "source_file": str(src)}
