"""Child-level decoding summaries, chance bands, five-part fair scores, and figure inputs."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from coco_pipe.decoding import safe_group_n_splits
from coco_pipe.io import read_json, read_table, save_npz, write_json
from coco_pipe.utils import permute_labels_within_strata, resolve_n_jobs, run_task_batch
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold

from eeg_adhd_epilepsy.analysis.cohort_summary import (
    select_bids_cohort_ids,
    usable_subjects_from_features,
)
from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL, descriptor_feature_columns
from eeg_adhd_epilepsy.analysis.privacy import assert_no_identifiers
from eeg_adhd_epilepsy.analysis.utils.ensemble import (
    child_column,
    child_unit_predictions,
    multiclass_ovr_auc,
    proba_columns,
    ranked_auc,
)
from eeg_adhd_epilepsy.io.bids import read_participants
from eeg_adhd_epilepsy.io.report_paths import resolve_report_path
from eeg_adhd_epilepsy.metadata.cohort import (
    patient_id_col,
    validate_binary_flag_column,
    validate_clinical_columns,
)
from eeg_adhd_epilepsy.metadata.patients import AGE_GROUP_LABELS
from eeg_adhd_epilepsy.utils.artifacts import require_columns, require_key, write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = [
    "ANALYSIS_KEY_COLS",
    "BALANCED_ACCURACY_COLS",
    "analysis_key",
    "assert_no_identifiers",
    "build_analysis_summaries",
    "build_cohort_counts",
    "build_decoding_figure_inputs",
    "build_histogram_data",
    "build_null_curves",
    "build_schematic_counts",
    "build_score_matrix",
    "chance_band_for_highest_auc",
    "classify_curve_position",
    "classify_guessing_position",
    "compute_multiclass_ovr_null_curve",
    "drop_incomplete_pairs",
    "eval_log_interp_bounds",
    "five_part_fair_score",
    "guessing_bounds_auc",
    "highest_score_over_analyses",
    "summarize_binary_cutoff_accuracy",
    "summarize_histogram_group",
    "summarize_score_matrix",
]

ANALYSIS_KEY_COLS = (
    "variant",
    "representation",
    "analysis_mode",
    "unit_name",
    "selection_mode",
    "reduction_mode",
    "model",
)
BALANCED_ACCURACY_COLS = (
    "bal_acc_pct",
    "bal_acc_ci95_lo",
    "bal_acc_ci95_hi",
    "sens_pct",
    "spec_pct",
)


def analysis_key(row: Mapping[str, Any] | pd.Series) -> str:
    """Canonical pipe-delimited analysis identifier for a summary row."""
    vals = (
        str(row[col]) if (col in row and pd.notna(row[col])) else "" for col in ANALYSIS_KEY_COLS
    )
    return "|".join(vals)


def guessing_bounds_auc(n_children: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """95% analytical guessing bounds for equal-group AUC at total size ``n_children``."""
    n = np.asarray(n_children, dtype=float)
    half = 1.96 * np.sqrt((n + 1.0) / (3.0 * n * n))
    return 0.5 - half, 0.5 + half


def classify_guessing_position(n_children: np.ndarray, aucs: np.ndarray) -> np.ndarray:
    """Classify each analysis AUC as ``'above'``, ``'below'``, or ``'inside'`` guessing bounds."""
    lo, hi = guessing_bounds_auc(n_children)
    vals = np.asarray(aucs, dtype=float)
    return np.where(vals > hi, "above", np.where(vals < lo, "below", "inside"))


def compute_multiclass_ovr_null_curve(
    n_grid: np.ndarray,
    *,
    shares: Sequence[float],
    n_shuffles: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Empirical 2.5th/97.5th percentiles of macro OvR AUC smoothed on the log-log scale."""
    grid = np.asarray(n_grid, dtype=float)
    raw_shares = np.asarray(shares, dtype=float)
    if grid.size == 0:
        raise ValueError("n_grid must be non-empty.")
    if len(raw_shares) < 2 or float(raw_shares.sum()) <= 0.0:
        raise ValueError("shares must have at least two classes and positive sum.")
    if n_shuffles <= 0:
        raise ValueError("n_shuffles must be positive.")

    norm_shares = raw_shares / raw_shares.sum()
    n_classes = len(norm_shares)
    rng = np.random.default_rng(seed)
    lo_raw = np.empty(len(grid), dtype=float)
    hi_raw = np.empty(len(grid), dtype=float)
    for idx, n_val in enumerate(grid):
        n_tot = int(round(float(n_val)))
        counts = [max(2, int(round(n_tot * float(s)))) for s in norm_shares[:-1]]
        counts.append(max(2, n_tot - sum(counts)))
        n_eff = sum(counts)
        ranks = [rankdata(col) for col in rng.dirichlet(np.ones(n_classes), size=n_eff).T]
        perm = np.argsort(rng.random((n_shuffles, n_eff)), axis=1)
        macro = np.zeros(n_shuffles, dtype=float)
        offset = 0
        for cls_idx, n_cls in enumerate(counts):
            rank_sum = ranks[cls_idx][perm[:, offset : offset + n_cls]].sum(axis=1)
            macro += (rank_sum - n_cls * (n_cls + 1) * 0.5) / (n_cls * (n_eff - n_cls))
            offset += n_cls
        lo_raw[idx], hi_raw[idx] = np.percentile(macro / float(n_classes), [2.5, 97.5])
    half_width = 0.5 * (hi_raw - lo_raw)
    log_n = np.log(grid)
    smoothed_hw = np.exp(np.polyval(np.polyfit(log_n, np.log(half_width), deg=2), log_n))
    return 0.5 - smoothed_hw, 0.5 + smoothed_hw, float(np.max(np.abs(smoothed_hw - half_width)))


def eval_log_interp_bounds(
    n_arr: np.ndarray,
    grid_n: Sequence[float] | np.ndarray,
    grid_lo: Sequence[float] | np.ndarray,
    grid_hi: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate tabulated chance bounds linearly in ``log(N)``."""
    gn = np.asarray(grid_n, dtype=float)
    if gn.size == 0:
        raise ValueError("grid_n must be non-empty.")
    lx = np.log(np.clip(np.asarray(n_arr, dtype=float), gn[0], gn[-1]))
    lg = np.log(gn)
    return (
        np.interp(lx, lg, np.asarray(grid_lo, dtype=float)),
        np.interp(lx, lg, np.asarray(grid_hi, dtype=float)),
    )


def classify_curve_position(
    n_children: np.ndarray, aucs: np.ndarray, *, curve: Mapping[str, Any] | None = None
) -> np.ndarray:
    """Classify analysis AUCs against analytical or precomputed empirical chance curves."""
    if curve is None:
        return classify_guessing_position(n_children, aucs)
    lo, hi = eval_log_interp_bounds(n_children, curve["grid_n"], curve["grid_lo"], curve["grid_hi"])
    vals = np.asarray(aucs, dtype=float)
    return np.where(vals > hi, "above", np.where(vals < lo, "below", "inside"))


def build_null_curves(
    summaries: pd.DataFrame,
    *,
    n_points: int,
    n_shuffles: int,
    seed: int,
    grid_min: float,
    grid_max: float,
) -> dict[str, dict[str, Any]]:
    """Precompute empirical macro OvR chance curves for multiclass targets in ``summaries``."""
    if summaries.empty:
        raise ValueError("Cannot build null curves from an empty summaries table.")
    require_columns(summaries, ("target", "n_children", "n_neg", "n_pos", "n_c2"), "summaries")
    multiclass = summaries.loc[summaries["n_c2"].notna() & (summaries["n_c2"] > 0)]
    if multiclass.empty:
        return {}
    grid_n = np.geomspace(float(grid_min), float(grid_max), int(n_points))
    curves: dict[str, dict[str, Any]] = {}
    for target, grp in multiclass.groupby("target", sort=True):
        denom = grp["n_children"].to_numpy(dtype=float)
        if not np.any(denom > 0):
            raise ValueError(f"Multiclass target {target!r} has zero positive child-count rows.")
        ok = denom > 0
        raw = [
            float(np.median(grp.loc[ok, col].to_numpy(dtype=float) / denom[ok]))
            for col in ("n_neg", "n_pos", "n_c2")
        ]
        if sum(raw) <= 0.0:
            raise ValueError(f"Multiclass target {target!r} has zero class proportions.")
        shares = tuple(val / sum(raw) for val in raw)
        lo, hi, resid = compute_multiclass_ovr_null_curve(
            grid_n, shares=shares, n_shuffles=int(n_shuffles), seed=int(seed)
        )
        curves[str(target)] = {
            "kind": "empirical_ovr",
            "shares": list(shares),
            "n_shuffles": int(n_shuffles),
            "grid_n": grid_n.tolist(),
            "grid_lo": lo.tolist(),
            "grid_hi": hi.tolist(),
            "max_residual": resid,
        }
    return curves


def drop_incomplete_pairs(
    scores: xr.DataArray,
    *,
    require_balanced_labels: bool | None = None,
    max_dropped_pairs: int | None = None,
) -> xr.DataArray:
    """Drop incomplete matched pairs, count dropped pairs, and mask partial rows per analysis."""
    y = np.asarray(scores.coords["y"], dtype=int)
    pairs = np.asarray(scores.coords[MATCH_PAIR_COL])
    is_multiclass = scores.ndim == 3 or not np.all(np.isin(y, [0, 1]))
    balanced = (
        (not is_multiclass) if require_balanced_labels is None else bool(require_balanced_labels)
    )
    frame = pd.DataFrame({"pair": pairs, "pos": y == 1, "neg": y == 0, "ok": y >= 0, "cnt": 1})
    stats = frame.groupby("pair", sort=False).agg(
        ok=("ok", "all"), pos=("pos", "sum"), neg=("neg", "sum"), cnt=("cnt", "sum")
    )
    if balanced:
        valid = stats.index[stats["ok"] & (stats["pos"] > 0) & (stats["pos"] == stats["neg"])]
    else:
        valid = stats.index[stats["ok"] & (stats["cnt"] >= 2) & (stats["cnt"] % 2 == 0)]
    n_dropped_pairs = int(len(stats) - len(valid))
    if max_dropped_pairs is not None and n_dropped_pairs > int(max_dropped_pairs):
        raise ValueError(
            f"Dropped {n_dropped_pairs} incomplete/unbalanced pair(s) (max {max_dropped_pairs})."
        )
    kept = scores.isel(child=frame["pair"].isin(valid).to_numpy())
    if kept.sizes["child"] == 0:
        raise ValueError("drop_incomplete_pairs left zero valid children.")
    _, inv = np.unique(np.asarray(kept.coords[MATCH_PAIR_COL]), return_inverse=True)
    raw = kept.to_numpy().astype(np.float64, copy=False)
    arr = np.atleast_2d(raw)
    nonfin = ~np.isfinite(arr) if arr.ndim == 2 else ~np.all(np.isfinite(arr), axis=-1)
    bad = np.zeros((int(inv.max()) + 1, arr.shape[0]), dtype=np.int32)
    np.add.at(bad, inv, nonfin.T)
    mask = bad[inv].T > 0
    if arr.ndim == 3:
        masked = np.where(mask[..., None], np.nan, arr)
    else:
        masked = np.where(mask, np.nan, arr)
    out = kept.copy(data=masked[0] if kept.ndim == 1 else masked)
    out.attrs["n_dropped_pairs"] = n_dropped_pairs
    return out


def _matrix_aucs(arr: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute ROC-AUC (or macro OvR AUC when ``arr`` is 3D) over 1D or 2D labels."""
    if arr.ndim == 2:
        return ranked_auc(arr, labels)
    lab = np.atleast_2d(labels)
    total = np.zeros((arr.shape[0], lab.shape[0]), dtype=np.float64)
    n_cls = arr.shape[2]
    for cls_idx in range(n_cls):
        total += ranked_auc(arr[:, :, cls_idx], (lab == cls_idx).astype(np.float64))
    out = total / float(n_cls)
    return out[:, 0] if np.asarray(labels).ndim == 1 else out


def highest_score_over_analyses(
    summary_df: pd.DataFrame,
    *,
    cohort: str,
    target: str,
    matched: bool,
    scope: str,
    kind: str,
    coverage_fraction: float = 0.80,
    max_dropped_rows: int = 0,
) -> dict[str, Any]:
    """Highest per-child AUC over analyses covering at least ``coverage_fraction``."""
    require_columns(
        summary_df,
        (
            "cohort",
            "target",
            "matched",
            "scope",
            "kind",
            "n_children",
            "n_pos",
            "n_neg",
            "child_auc",
            *ANALYSIS_KEY_COLS,
        ),
        "summary_df",
    )
    mask = (
        (summary_df["cohort"] == cohort)
        & (summary_df["target"] == target)
        & (summary_df["matched"].astype(bool) == bool(matched))
        & (summary_df["scope"] == scope)
        & (summary_df["kind"] == kind)
    )
    sub = summary_df.loc[mask]
    if sub.empty:
        raise ValueError(
            f"No analyses for ({cohort}, {target}, matched={matched}, {scope}, {kind})."
        )
    kept = sub.loc[sub["n_children"] >= coverage_fraction * float(sub["n_children"].max())]
    n_dropped_rows = int(kept["child_auc"].isna().sum())
    if n_dropped_rows > max_dropped_rows:
        raise ValueError(
            f"Dropped {n_dropped_rows} analysis row(s) with NaN child_auc (max {max_dropped_rows})."
        )
    kept = kept.dropna(subset=["child_auc"])
    if kept.empty:
        raise ValueError(
            f"No usable analyses meet coverage >= {coverage_fraction} "
            f"for ({cohort}, {target}, {scope})."
        )
    best = kept.loc[kept["child_auc"].idxmax()]
    return {
        "cohort": cohort,
        "target": target,
        "matched": bool(matched),
        "scope": scope,
        "kind": kind,
        "n_total": int(len(sub)),
        "n_kept": int(len(kept)),
        "n_dropped_rows": n_dropped_rows,
        "n_children_best": int(best["n_children"]),
        "n_pos_best": int(best["n_pos"]),
        "n_neg_best": int(best["n_neg"]),
        "highest_auc": float(best["child_auc"]),
        "highest_analysis": analysis_key(best),
    }


def chance_band_for_highest_auc(
    scores: xr.DataArray, *, n_shuffles: int = 1000, seed: int = 0
) -> dict[str, Any]:
    """Highest observed AUC, 95th-percentile chance ceiling, and permutation p-value."""
    has_pair = MATCH_PAIR_COL in scores.coords
    data = drop_incomplete_pairs(scores) if has_pair else scores
    y = np.asarray(data.coords["y"], dtype=np.int8)
    strata = np.asarray(data.coords[MATCH_PAIR_COL]) if has_pair else np.zeros(len(y), np.int8)
    rng = np.random.default_rng(seed)
    perms = [permute_labels_within_strata(y, strata, random_state=rng) for _ in range(n_shuffles)]
    aucs = _matrix_aucs(data.to_numpy(), np.vstack([y, *perms]))
    best_i = int(np.nanargmax(aucs[:, 0]))
    hi = float(aucs[best_i, 0])
    if n_shuffles <= 0:
        return {
            "highest_auc": hi,
            "best_index": best_i,
            "chance_p95": float("nan"),
            "p_value": float("nan"),
            "above_chance": False,
            "null_highest": np.array([], np.float64),
        }
    null_hi = np.nanmax(aucs[:, 1:], axis=0)
    p95 = float(np.percentile(null_hi, 95, method="higher"))
    p_val = float((int(np.sum(null_hi >= hi)) + 1) / (n_shuffles + 1))
    return {
        "highest_auc": hi,
        "best_index": best_i,
        "chance_p95": p95,
        "p_value": p_val,
        "above_chance": bool(hi > p95),
        "null_highest": null_hi,
    }


def _oof_auc(arr: np.ndarray, y: np.ndarray, groups: np.ndarray, n_parts: int, seed: int) -> float:
    n_sp = safe_group_n_splits(y, groups, requested=n_parts, stratified=True)
    cv = StratifiedGroupKFold(n_splits=n_sp, shuffle=True, random_state=seed)
    oof_shape = (len(y), arr.shape[2]) if arr.ndim == 3 else (len(y),)
    oof = np.full(oof_shape, np.nan, dtype=np.float64)
    for tr, te in cv.split(np.zeros(len(y)), y, groups):
        tr_arr = arr[:, tr] if arr.ndim == 2 else arr[:, tr, :]
        best_idx = int(np.nanargmax(_matrix_aucs(tr_arr, y[tr])))
        oof[te] = arr[best_idx, te]
    if arr.ndim == 3:
        return float(multiclass_ovr_auc(oof, y))
    return float(ranked_auc(oof, y))


def five_part_fair_score(
    scores: xr.DataArray,
    *,
    n_parts: int = 5,
    n_repeats: int = 200,
    n_bootstrap: int = 200,
    seed: int = 0,
) -> dict[str, float]:
    """k-part out-of-fold selection AUC and unit-level bootstrap 95% CI."""
    has_pair = MATCH_PAIR_COL in scores.coords
    data = drop_incomplete_pairs(scores) if has_pair else scores
    arr, y = data.to_numpy(), np.asarray(data.coords["y"], dtype=np.int8)
    groups = np.asarray(data.coords[MATCH_PAIR_COL]) if has_pair else np.arange(len(y))
    rng = np.random.default_rng(seed)
    rep = [_oof_auc(arr, y, groups, n_parts, int(rng.integers(0, 2**31))) for _ in range(n_repeats)]
    g_idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    boot = np.full(n_bootstrap, np.nan, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = np.concatenate([g_idx[p] for p in rng.integers(0, len(g_idx), size=len(g_idx))])
        classes = np.unique(y[idx])
        if (
            len(classes) >= 2
            and min(len(np.unique(groups[idx][y[idx] == c])) for c in classes) >= 2
        ):
            boot[b] = _oof_auc(
                arr[:, idx], y[idx], groups[idx], n_parts, int(rng.integers(0, 2**31))
            )
    valid = boot[np.isfinite(boot)]
    lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
    return {
        "fair_auc": float(np.nanmean(rep)),
        "fair_ci95_low": float(lo),
        "fair_ci95_high": float(hi),
    }


def summarize_histogram_group(
    labels: np.ndarray, scores: np.ndarray, *, non_adhd_quantile: float = 0.80
) -> dict[str, float | int]:
    """Per-child histogram AUC, non-ADHD quantile threshold, and ADHD flag share."""
    y, sc = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    ok = np.isfinite(sc) & np.isin(y, [0, 1])
    s_neg, s_pos = sc[ok & (y == 0)], sc[ok & (y == 1)]
    if len(s_neg) == 0 or len(s_pos) == 0:
        raise ValueError(
            "summarize_histogram_group requires non-empty positive and negative samples."
        )
    thr = float(np.quantile(s_neg, non_adhd_quantile, method="higher"))
    return {
        "n_adhd": int(len(s_pos)),
        "n_non_adhd": int(len(s_neg)),
        "auc": float(ranked_auc(sc[ok], y[ok])),
        "threshold_at_80_non_adhd": thr,
        "actual_non_adhd_cleared_pct": 100.0 * float(np.mean(s_neg <= thr)),
        "pct_adhd_flagged": 100.0 * float(np.mean(s_pos > thr)),
    }


def summarize_binary_cutoff_accuracy(
    y: np.ndarray,
    scores: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Fixed-cutoff sensitivity, specificity, balanced accuracy, and bootstrap 95% CI."""
    y_arr, s_arr = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    ok = np.isfinite(s_arr) & np.isin(y_arr, [0, 1])
    y_ok, s_ok = y_arr[ok], s_arr[ok]
    if len(y_ok) == 0 or not (np.any(y_ok == 1) and np.any(y_ok == 0)):
        raise ValueError(
            "summarize_binary_cutoff_accuracy requires finite observations from both classes."
        )
    pred = (s_ok >= threshold).astype(int)
    sens = 100.0 * float(np.mean(pred[y_ok == 1] == 1))
    spec = 100.0 * float(np.mean(pred[y_ok == 0] == 0))
    lo = hi = float("nan")
    if n_bootstrap > 0:
        uids = np.asarray(groups)[ok] if groups is not None else np.arange(len(y_ok))
        _, inv = np.unique(uids, return_inverse=True)
        n_units = int(inv.max()) + 1
        pos = (y_ok == 1).astype(np.int64)
        neg = (y_ok == 0).astype(np.int64)
        unit_pos = np.bincount(inv, pos, n_units)
        unit_neg = np.bincount(inv, neg, n_units)
        unit_tp = np.bincount(inv, pos * (pred == 1), n_units)
        unit_tn = np.bincount(inv, neg * (pred == 0), n_units)
        rng, boot = np.random.default_rng(seed), []
        for _ in range(n_bootstrap):
            mult = np.bincount(rng.integers(0, n_units, size=n_units), minlength=n_units)
            pt, nt = float(mult @ unit_pos), float(mult @ unit_neg)
            if pt > 0 and nt > 0:
                boot.append(50.0 * (float(mult @ unit_tp) / pt + float(mult @ unit_tn) / nt))
        if not boot:
            raise ValueError("Bootstrap failed to sample both classes in any resample.")
        lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    return dict(zip(BALANCED_ACCURACY_COLS, (0.5 * (sens + spec), lo, hi, sens, spec), strict=True))


def summarize_score_matrix(task: Mapping[str, Any]) -> dict[str, Any]:
    """Highest AUC, chance band, best-row counts, cutoff balanced accuracy, and fair score."""
    npz_path = Path(require_key(task, "npz_path", "summarize_score_matrix_task"))
    with np.load(npz_path) as loaded:
        coords: dict[str, Any] = {"y": ("child", np.asarray(loaded["y"], dtype=np.int8))}
        if MATCH_PAIR_COL in loaded:
            coords[MATCH_PAIR_COL] = ("child", np.asarray(loaded[MATCH_PAIR_COL]))
        s_raw = np.asarray(loaded["S"], dtype=np.float64)
        dims = ("analysis", "child", "class") if s_raw.ndim == 3 else ("analysis", "child")
        scores = xr.DataArray(s_raw, dims=dims, coords=coords)

    meta_path = npz_path.with_name(f"{npz_path.stem}_meta.parquet")
    meta = read_table(meta_path, drop_all_empty=False)
    require_columns(
        meta,
        ("cohort", "target", "scope", "kind", "variant", "coverage_frac", *ANALYSIS_KEY_COLS),
        str(meta_path),
    )
    cov = float(require_key(task, "coverage_fraction", "summarize_score_matrix_task"))
    kept = meta["coverage_frac"].to_numpy(dtype=float) >= cov
    meta_k, scores_k = meta.loc[kept].reset_index(drop=True), scores.isel(analysis=kept)
    if meta_k.empty:
        raise ValueError(f"No analyses meet coverage >= {cov} in {npz_path}.")

    for key_col in ("cohort", "target", "scope", "kind"):
        if int(meta_k[key_col].nunique()) != 1:
            raise ValueError(
                f"{meta_path}: expected unique {key_col!r}, got {meta_k[key_col].nunique()}."
            )
    target_name = str(meta_k.iloc[0]["target"])

    vals_arr = scores_k.to_numpy()
    axes = tuple(range(1, vals_arr.ndim))
    has_fin = np.any(np.isfinite(vals_arr), axis=axes)
    n_dropped_rows = int((~has_fin).sum())
    max_dropped_rows = int(require_key(task, "max_dropped_rows", "summarize_score_matrix_task"))
    if n_dropped_rows > max_dropped_rows:
        raise ValueError(
            f"{npz_path}: {n_dropped_rows} analysis row(s) have no finite predictions "
            f"(max {max_dropped_rows})."
        )
    if n_dropped_rows:
        meta_k = meta_k.loc[has_fin].reset_index(drop=True)
        scores_k = scores_k.isel(analysis=has_fin)

    matched = MATCH_PAIR_COL in scores_k.coords
    max_dropped_pairs = task.get("max_dropped_pairs")
    if matched:
        req_bal = bool(require_key(task, "require_balanced_labels", "summarize_score_matrix_task"))
        data = drop_incomplete_pairs(
            scores_k,
            require_balanced_labels=req_bal,
            max_dropped_pairs=None if max_dropped_pairs is None else int(max_dropped_pairs),
        )
        n_dropped_pairs = int(data.attrs["n_dropped_pairs"])
    else:
        data = scores_k
        n_dropped_pairs = 0

    seed = int(require_key(task, "seed", "summarize_score_matrix_task"))
    n_shuffles = int(require_key(task, "n_shuffles", "summarize_score_matrix_task"))
    n_parts = int(require_key(task, "n_parts", "summarize_score_matrix_task"))
    n_repeats = int(require_key(task, "n_repeats", "summarize_score_matrix_task"))
    n_bootstrap = int(require_key(task, "n_bootstrap", "summarize_score_matrix_task"))
    ba_n_bootstrap = int(require_key(task, "ba_n_bootstrap", "summarize_score_matrix_task"))
    search_variant = str(require_key(task, "search_variant", "summarize_score_matrix_task"))

    chance = chance_band_for_highest_auc(data, n_shuffles=n_shuffles, seed=seed)
    fair = five_part_fair_score(
        data,
        n_parts=n_parts,
        n_repeats=n_repeats,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    best_idx = chance["best_index"]
    best = meta_k.iloc[best_idx]
    best_row = data.to_numpy()[best_idx]
    fin = np.isfinite(best_row) if best_row.ndim == 1 else np.all(np.isfinite(best_row), axis=-1)
    y_all = np.asarray(data.coords["y"], dtype=int)
    y_best = y_all[fin]
    if data.ndim == 3:
        class_counts = [int(np.sum(y_best == cls)) for cls in range(int(data.sizes["class"]))]
        n_pos, n_neg = class_counts[1], class_counts[0]
        counts_label = "/".join(map(str, class_counts))
        cutoff = dict.fromkeys(BALANCED_ACCURACY_COLS, float("nan"))
    else:
        n_pos, n_neg = int(np.sum(y_best == 1)), int(np.sum(y_best == 0))
        counts_label = f"{n_pos}/{n_neg}"
        pair_arr = np.asarray(data.coords[MATCH_PAIR_COL]) if matched else None
        cutoff = summarize_binary_cutoff_accuracy(
            y_all,
            best_row,
            groups=pair_arr,
            n_bootstrap=ba_n_bootstrap,
            seed=seed,
        )
    return {
        "cohort": str(best["cohort"]),
        "target": target_name,
        "matched": matched,
        "scope": str(best["scope"]),
        "kind": str(best["kind"]),
        "variant": str(best["variant"]),
        "search_variant": search_variant,
        "n_analyses_total": int(len(meta)),
        "n_analyses_kept": int(len(meta_k)),
        "n_dropped_rows": n_dropped_rows,
        "n_dropped_pairs": n_dropped_pairs,
        "n_children_best": len(y_best),
        "n_pos_best": n_pos,
        "n_neg_best": n_neg,
        "counts_label": counts_label,
        "highest_auc": chance["highest_auc"],
        "chance_p95": chance["chance_p95"],
        "p_highest": chance["p_value"],
        "above_chance": chance["above_chance"],
        "best_analysis": analysis_key(best),
        **cutoff,
        **fair,
    }


def _covariate_block(frame: pd.DataFrame) -> dict[str, int]:
    epi = frame["epilepsy"].astype(int)
    res = frame["asm_resistant"].astype(int)
    aut = frame["autism"].astype(int)
    sex = frame["sex"].astype(str).str.strip().str.upper()
    age = frame["age_group"].astype(str).str.strip()
    return {
        "n_children": int(len(frame)),
        "n_epilepsy": int((epi == 1).sum()),
        "n_asm_resistant": int(((epi == 1) & (res == 1)).sum()),
        "n_epilepsy_not_resistant": int(((epi == 1) & (res == 0)).sum()),
        "n_autism": int((aut == 1).sum()),
        "n_female": int((sex == "F").sum()),
        "n_male": int((sex == "M").sum()),
        **{
            f"n_age_{lbl.replace('-', '_')}": int((age == lbl).sum())
            for lbl in AGE_GROUP_LABELS[1:]
        },
    }


def _validate_fit_predictions(
    fits_df: pd.DataFrame, preds_by_key: Mapping[tuple[str, str], pd.DataFrame]
) -> None:
    require_columns(fits_df, ("fit", "model"), "fits_df")
    if fits_df.empty:
        raise ValueError("fits_df must be non-empty.")
    missing: list[tuple[str, str]] = []
    for _, row in fits_df.iterrows():
        key = (str(row["fit"]), str(row["model"]))
        sub = preds_by_key.get(key)
        if sub is None or sub.empty:
            missing.append(key)
    if missing:
        raise ValueError(f"Missing or empty predictions for {len(missing)} fit(s): {missing[:5]}.")


def build_score_matrix(
    fits_df: pd.DataFrame, preds_by_key: Mapping[tuple[str, str], pd.DataFrame], *, matched: bool
) -> tuple[xr.DataArray, pd.DataFrame]:
    """Aggregate fit predictions into an anonymous score matrix (2D binary or 3D multiclass)."""
    _validate_fit_predictions(fits_df, preds_by_key)
    fit_rows, per_fit, y_map, pair_map, n_cls = [], [], {}, {}, 2
    for _, row in fits_df.iterrows():
        sub = preds_by_key[(str(row["fit"]), str(row["model"]))]
        pcols = proba_columns(sub)
        is_mc = len(pcols) > 2
        units = child_unit_predictions(sub)
        n_cls = max(n_cls, len(pcols)) if is_mc else n_cls
        per_fit.append((units, pcols if is_mc else None))
        fit_rows.append(dict(row))
        for ukey, y_val in zip(units["unit_key"], units["y"].astype(int), strict=True):
            if ukey in y_map and y_map[ukey] != y_val:
                raise ValueError("Conflicting target labels for an inference unit across fits.")
            y_map[ukey] = y_val
        if matched:
            require_columns(sub, ("Group",), "matched predictions")
            # Map bare child/unit row -> matched pair Group using explicit columns
            if "inference_unit" in sub.columns:
                raw_keys = sub["inference_unit"].astype(str)
            elif any(isinstance(uk, tuple) for uk in units["unit_key"]):
                col = child_column(sub)
                raw_keys = list(zip(sub[col].astype(str), sub["y_true"].astype(int), strict=True))
            else:
                raw_keys = sub[child_column(sub)].astype(str)
            pair_map.update(dict(zip(raw_keys, sub["Group"], strict=True)))

    unit_keys = sorted(y_map)
    if not unit_keys:
        raise ValueError("No child inference units found when building score matrix.")
    col_idx = {ukey: idx for idx, ukey in enumerate(unit_keys)}
    shape = (len(per_fit), len(unit_keys), n_cls) if n_cls > 2 else (len(per_fit), len(unit_keys))
    mat = np.full(shape, np.nan, dtype=np.float64)
    for row_idx, (units, pcols) in enumerate(per_fit):
        c_idx = [col_idx[ukey] for ukey in units["unit_key"]]
        mat[row_idx, c_idx] = (
            units[pcols].to_numpy(float) if pcols is not None else units["score"].to_numpy(float)
        )
    dims: tuple[str, ...] = ("analysis", "child", "class") if n_cls > 2 else ("analysis", "child")
    n_fin = np.sum(np.all(np.isfinite(mat), axis=-1) if n_cls > 2 else np.isfinite(mat), axis=1)
    max_fin = int(n_fin.max()) if len(n_fin) else 0
    if max_fin == 0:
        raise ValueError("Score matrix contains zero finite predictions across all analyses.")
    coords: dict[str, Any] = {"y": ("child", np.array([y_map[uk] for uk in unit_keys], np.int8))}
    if matched:
        coords[MATCH_PAIR_COL] = ("child", np.array([pair_map[uk] for uk in unit_keys]))
    meta = pd.DataFrame(fit_rows)
    meta["coverage_frac"] = n_fin / float(max_fin)
    return xr.DataArray(mat, dims=dims, coords=coords), meta


def build_analysis_summaries(
    fits_df: pd.DataFrame,
    preds_by_key: Mapping[tuple[str, str], pd.DataFrame],
    *,
    null_curve_cfg: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute per-analysis child AUCs, counts, and guessing-curve positions."""
    _validate_fit_predictions(fits_df, preds_by_key)
    rows: list[dict[str, Any]] = []
    for _, row in fits_df.iterrows():
        sub = preds_by_key[(str(row["fit"]), str(row["model"]))]
        pcols = proba_columns(sub)
        base = {k: v for k, v in row.items() if k != "fit"}
        units = child_unit_predictions(sub)
        if len(pcols) > 2:
            y_mc, p_mat = units["y"].to_numpy(int), units[pcols].to_numpy(float)
            ok = np.all(np.isfinite(p_mat), axis=1) & (y_mc >= 0)
            y_ok = y_mc[ok]
            rows.append(
                {
                    **base,
                    "n_children": len(y_ok),
                    "n_pos": int(np.sum(y_ok == 1)),
                    "n_neg": int(np.sum(y_ok == 0)),
                    "n_c2": int(np.sum(y_ok == 2)),
                    "child_auc": multiclass_ovr_auc(p_mat[ok], y_ok),
                }
            )
            continue

        y, sc = units["y"].to_numpy(int), units["score"].to_numpy(float)
        ok = np.isfinite(sc) & np.isin(y, [0, 1])
        n_pos, n_neg = int(np.sum(y[ok] == 1)), int(np.sum(y[ok] == 0))
        if not (n_pos and n_neg):
            raise ValueError("Binary fit requires both positive and negative finite child scores.")
        auc = float(ranked_auc(sc[ok], y[ok]))
        n_obs = n_pos + n_neg
        n_ch = int(units.loc[ok, "child"].nunique())
        rows.append(
            {
                **base,
                "n_children": n_ch,
                "n_obs": n_obs,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "n_c2": float("nan"),
                "child_auc": auc,
            }
        )

    frame = pd.DataFrame(rows)
    is_mc = frame["n_c2"].notna() & (frame["n_c2"] > 0)
    frame["guessing_position"] = ""
    if (~is_mc).any():
        frame.loc[~is_mc, "guessing_position"] = classify_guessing_position(
            frame.loc[~is_mc, "n_children"].to_numpy(float),
            frame.loc[~is_mc, "child_auc"].to_numpy(float),
        )
    if is_mc.any() and null_curve_cfg is not None:
        curves = build_null_curves(
            frame.loc[is_mc],
            n_points=int(require_key(null_curve_cfg, "n_points", "null_curves")),
            n_shuffles=int(require_key(null_curve_cfg, "n_shuffles", "null_curves")),
            seed=int(require_key(null_curve_cfg, "seed", "null_curves")),
            grid_min=float(require_key(null_curve_cfg, "grid_min", "null_curves")),
            grid_max=float(require_key(null_curve_cfg, "grid_max", "null_curves")),
        )
        for target, curve in curves.items():
            mask = frame["target"].astype(str) == target
            frame.loc[mask, "guessing_position"] = classify_curve_position(
                frame.loc[mask, "n_children"].to_numpy(float),
                frame.loc[mask, "child_auc"].to_numpy(float),
                curve=curve,
            )
    return frame


def build_cohort_counts(
    participants_df: pd.DataFrame,
    *,
    raw_total: int,
    analysed_ids: Sequence[str],
    cohort_ids: Sequence[str],
) -> dict[str, Any]:
    """Build anonymous cohort exclusion counts, covariates, and UpSet overlap counts."""
    id_col = patient_id_col(participants_df)
    require_columns(
        participants_df,
        (id_col, "adhd", "epilepsy", "autism", "asm_resistant", "age_group", "sex"),
        "participants_df",
    )
    if int(participants_df[id_col].isna().sum()):
        raise ValueError(f"participants_df: column {id_col!r} contains missing values.")
    dedup = participants_df.drop_duplicates(subset=[id_col]).copy()
    dedup[id_col] = dedup[id_col].astype(str)
    sub = dedup.loc[dedup[id_col].isin(set(map(str, cohort_ids)))].copy()
    if sub.empty:
        raise ValueError("Selected cohort_ids matched zero rows in participants_df.")
    for col in ("adhd", "epilepsy", "autism", "asm_resistant"):
        sub[col] = validate_binary_flag_column(
            sub[col], col, "participants_df", allow_missing=False
        ).astype(int)
    if "adhd_med" in sub.columns:
        if int(sub["adhd_med"].isna().sum()):
            raise ValueError("participants_df: column 'adhd_med' contains missing values.")
        sub["adhd_med"] = sub["adhd_med"].astype(str).str.strip().str.lower()
    else:
        validate_clinical_columns(
            sub,
            "participants_df",
            binary_cols=("adhd", "epilepsy", "autism", "asm_resistant", "psychostimulant"),
            allow_missing_binary=(),
            allow_missing_demographics=False,
        )
        med = sub["psychostimulant_category"].astype(str).str.strip().str.lower()
        on_s = sub["psychostimulant"].astype(int)
        sub["adhd_med"] = np.where(
            on_s == 1, np.where(med == "no psychostimulant", "other", med), "none"
        )

    grp_cols = ["adhd", "epilepsy", "autism", "adhd_med"]
    upset = (
        sub.groupby(grp_cols, as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .query("count > 0")
        .sort_values(by=["count", *grp_cols], ascending=[False, False, True, True, True])
        .reset_index(drop=True)
    )
    analysed = int(dedup[id_col].isin(set(map(str, analysed_ids))).sum())
    return {
        "raw_total": int(raw_total),
        "analysed_total": analysed,
        "excluded_total": int(raw_total) - analysed,
        "cohort_total": int(len(sub)),
        "adhd": _covariate_block(sub.loc[sub["adhd"] == 1]),
        "non_adhd": _covariate_block(sub.loc[sub["adhd"] == 0]),
        "all": _covariate_block(sub),
        "upset": upset.to_dict("records"),
    }


def build_histogram_data(
    matrices_by_cell: Mapping[tuple[str, str, bool, str], tuple[xr.DataArray, pd.DataFrame]],
    chance_df: pd.DataFrame,
    group_specs: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Select each group's best cell and precompute anonymous code-keyed histogram data."""
    require_columns(
        chance_df,
        (
            "kind",
            "cohort",
            "target",
            "above_chance",
            "highest_auc",
            "scope",
            "matched",
            "best_analysis",
        ),
        "chance_summary",
    )
    desc = chance_df.loc[chance_df["kind"] == "descriptors"]
    out: dict[str, dict[str, Any]] = {}
    for spec in group_specs:
        gkey = str(require_key(spec, "group_key", "group_spec"))
        cohort = str(require_key(spec, "cohort", f"group_spec[{gkey}]"))
        target = str(require_key(spec, "target", f"group_spec[{gkey}]"))
        grp = desc.loc[(desc["cohort"] == cohort) & (desc["target"] == target)]
        if grp.empty:
            raise ValueError(
                f"No chance_summary rows for histogram group {gkey!r} ({cohort}, {target})."
            )
        pool = grp.loc[grp["above_chance"].astype(bool)] if grp["above_chance"].any() else grp
        best = pool.loc[pool["highest_auc"].idxmax()]
        scope, matched = str(best["scope"]), bool(best["matched"])
        scores, meta = matrices_by_cell[(cohort, target, matched, scope)]
        data = drop_incomplete_pairs(scores) if matched else scores
        keys = [analysis_key(r) for _, r in meta.iterrows()]
        vec = data.to_numpy()[keys.index(str(best["best_analysis"]))]
        ok = np.isfinite(vec)
        labels, vals = np.asarray(data.coords["y"], dtype=int)[ok], vec[ok]
        out[gkey] = {
            "group_key": gkey,
            "cohort": cohort,
            "scope": scope,
            "matched": matched,
            "above_chance": bool(best["above_chance"]),
            "labels": [int(v) for v in labels],
            "scores": [float(v) for v in vals],
            **summarize_histogram_group(labels, vals),
        }
    return out


def build_schematic_counts(
    fits_df: pd.DataFrame,
    classical_config_path: Path,
    *,
    n_target_analyses: int,
    n_window_features: int,
    n_recording_features: int,
    window_seconds: int,
    coverage_fraction: float,
    n_shuffles: int,
) -> dict[str, Any]:
    """Extract workflow schematic counts from ``fits.parquet`` and ``classical.yaml``."""
    require_columns(
        fits_df,
        ("status", "scope", "analysis_mode", "unit_name", "subfamily", "kind", "model"),
        "fits_df",
    )
    succ = fits_df.loc[fits_df["status"] == "success"]
    if succ.empty:
        raise ValueError("fits_df contains zero successful fits.")
    cfg = load_yaml_config(classical_config_path)
    scopes = [s for s in succ["scope"].dropna().unique() if str(s) != "pooled"]
    mode = succ["analysis_mode"]
    return {
        "n_eye_states": len(scopes),
        "n_electrodes": int(succ.loc[mode == "sensor", "unit_name"].nunique()),
        "window_seconds": int(window_seconds),
        "n_feature_types": int(succ.loc[mode == "descriptor", "unit_name"].nunique()),
        "n_subfamilies": int(succ.loc[mode == "subfamily", "subfamily"].nunique()),
        "n_window_features": int(n_window_features),
        "n_recording_features": int(n_recording_features),
        "n_analyses_total": int(len(succ)),
        "n_target_analyses": int(n_target_analyses),
        "n_analysis_kinds": int(succ.loc[succ["kind"] == "descriptors", "analysis_mode"].nunique()),
        "n_models": int(succ["model"].nunique()),
        "n_cv_folds": int(cfg["cv"]["n_splits"]),
        "coverage_fraction": float(coverage_fraction),
        "n_shuffles": int(n_shuffles),
    }


def build_decoding_figure_inputs(
    *,
    fits_parquet: Path,
    predictions_parquet: Path,
    participants_tsv: Path,
    classical_config_yaml: Path,
    output_dir: Path,
    group_specs: Sequence[Mapping[str, Any]],
    raw_total: int,
    analysed_ids: Sequence[str],
    cohort_ids: Sequence[str],
    n_window_features: int,
    n_recording_features: int,
    summary_cfg: Mapping[str, Any],
    split_variants_cohorts: Sequence[str] = (),
) -> dict[str, Path]:
    """Build all derived figure inputs directly from repo decoding outputs and write them."""
    mat_dir = output_dir / "matrices"
    mat_dir.mkdir(parents=True, exist_ok=True)
    fits_df = read_table(fits_parquet, drop_all_empty=False)
    require_columns(
        fits_df,
        (
            "fit",
            "model",
            "status",
            "cohort",
            "target",
            "matched",
            "scope",
            "kind",
            "variant",
            *ANALYSIS_KEY_COLS,
        ),
        str(fits_parquet),
    )
    preds = read_table(predictions_parquet, drop_all_empty=False)
    require_columns(preds, ("fit", "Model", "y_true"), str(predictions_parquet))
    p_keys = [preds["fit"].astype(str), preds["Model"].astype(str)]
    preds_by_key = {(str(f), str(m)): part for (f, m), part in preds.groupby(p_keys, sort=False)}
    succ = fits_df.loc[fits_df["status"] == "success"]
    null_curve_cfg = require_key(summary_cfg, "null_curves", "decoding_summary_cfg")
    summaries = build_analysis_summaries(succ, preds_by_key, null_curve_cfg=null_curve_cfg)

    n_shuf = int(require_key(summary_cfg, "n_shuffles", "decoding_summary_cfg"))
    n_repeats = int(require_key(summary_cfg, "n_repeats", "decoding_summary_cfg"))
    n_bootstrap = int(require_key(summary_cfg, "n_bootstrap", "decoding_summary_cfg"))
    ba_n_bootstrap = int(require_key(summary_cfg, "ba_n_bootstrap", "decoding_summary_cfg"))
    n_parts = int(require_key(summary_cfg, "n_parts", "decoding_summary_cfg"))
    coverage_fraction = float(require_key(summary_cfg, "coverage_fraction", "decoding_summary_cfg"))
    window_seconds = int(require_key(summary_cfg, "window_seconds", "decoding_summary_cfg"))
    max_dropped_rows = int(require_key(summary_cfg, "max_dropped_rows", "decoding_summary_cfg"))
    unbalanced_targets = set(
        str(t) for t in require_key(summary_cfg, "unbalanced_pair_targets", "decoding_summary_cfg")
    )

    matrices, chance_rows = {}, []
    group_cols = ["cohort", "target", "matched", "scope", "kind"]
    split_set, idx = set(split_variants_cohorts), 0
    for (coh, tgt, mat, sc, kind), grp in succ.groupby(group_cols, sort=True):
        is_mat = bool(mat)
        sub_runs = [(grp, "all")]
        if str(coh) in split_set and str(kind) == "descriptors":
            sub_runs.extend((vg, str(vn)) for vn, vg in grp.groupby("variant", sort=True))
        for sub, sv in sub_runs:
            scores, meta = build_score_matrix(sub, preds_by_key, matched=is_mat)
            assert_no_identifiers(meta.columns, "score_matrix_meta")
            suffix = "" if sv == "all" else f"__{sv}"
            stem = f"{coh}__{tgt}__{'m' if is_mat else 'u'}__{sc}__{kind}{suffix}"
            npz_p = mat_dir / f"{stem}.npz"
            write_table(meta, mat_dir / f"{stem}_meta.parquet")
            extra = {MATCH_PAIR_COL: np.asarray(scores.coords[MATCH_PAIR_COL])} if is_mat else {}
            s_arr, y_arr = scores.to_numpy().astype(float), np.asarray(scores.coords["y"], np.int8)
            save_npz(npz_p, S=s_arr, y=y_arr, **extra)
            if sv == "all" and str(kind) == "descriptors":
                matrices[(str(coh), str(tgt), is_mat, str(sc))] = (scores, meta)
            task = {
                "npz_path": npz_p,
                "n_shuffles": n_shuf if str(kind) == "descriptors" else 0,
                "n_parts": n_parts,
                "n_repeats": n_repeats,
                "n_bootstrap": n_bootstrap,
                "ba_n_bootstrap": ba_n_bootstrap,
                "coverage_fraction": coverage_fraction,
                "max_dropped_rows": max_dropped_rows,
                "require_balanced_labels": str(tgt) not in unbalanced_targets,
                "seed": idx,
                "search_variant": sv,
            }
            chance_rows.append(summarize_score_matrix(task))
            idx += 1

    chance_df = pd.DataFrame(chance_rows)
    targets = {str(g["target"]) for g in group_specs}
    n_tgt = int(((summaries["target"].isin(targets)) & (summaries["kind"] == "descriptors")).sum())
    cohort = build_cohort_counts(
        read_participants(participants_tsv),
        raw_total=raw_total,
        analysed_ids=analysed_ids,
        cohort_ids=cohort_ids,
    )
    schematic = build_schematic_counts(
        fits_df,
        classical_config_yaml,
        n_target_analyses=n_tgt,
        n_window_features=n_window_features,
        n_recording_features=n_recording_features,
        window_seconds=window_seconds,
        coverage_fraction=coverage_fraction,
        n_shuffles=n_shuf,
    )
    hists = build_histogram_data(matrices, chance_df, group_specs)
    null_curves = build_null_curves(
        summaries,
        n_points=int(null_curve_cfg["n_points"]),
        n_shuffles=int(null_curve_cfg["n_shuffles"]),
        seed=int(null_curve_cfg["seed"]),
        grid_min=float(null_curve_cfg["grid_min"]),
        grid_max=float(null_curve_cfg["grid_max"]),
    )
    assert_no_identifiers(list(cohort["upset"][0]) if cohort["upset"] else [], "cohort_counts")
    for info in hists.values():
        assert_no_identifiers(list(info), "histogram_data")
    out: dict[str, Path] = {}
    for name, df in (("analysis_summaries", summaries), ("chance_summary", chance_df)):
        assert_no_identifiers(df.columns, name)
        out[name] = write_table(df, output_dir / f"{name}.parquet")
    for name, obj in (
        ("cohort_counts", cohort),
        ("histogram_data", hists),
        ("schematic_counts", schematic),
    ):
        out[name] = write_json(output_dir / f"{name}.json", obj)
    if null_curves:
        out["null_curves"] = write_json(output_dir / "null_curves.json", null_curves)
    return out


def _count_descriptor_features(path: Path) -> int:
    cols = read_table(path, drop_all_empty=False).columns
    return len(descriptor_feature_columns(cols))


def _run_shard(args: argparse.Namespace) -> Path:
    cfg = load_yaml_config(Path(args.config).expanduser().resolve())
    unbalanced = {str(t) for t in require_key(cfg, "unbalanced_pair_targets", str(args.config))}
    base_task = {
        "n_shuffles": int(
            args.n_shuffles
            if args.n_shuffles is not None
            else require_key(cfg, "n_shuffles", str(args.config))
        ),
        "n_parts": int(require_key(cfg, "n_parts", str(args.config))),
        "n_repeats": int(
            args.n_repeats
            if args.n_repeats is not None
            else require_key(cfg, "n_repeats", str(args.config))
        ),
        "n_bootstrap": int(
            args.n_bootstrap
            if args.n_bootstrap is not None
            else require_key(cfg, "n_bootstrap", str(args.config))
        ),
        "ba_n_bootstrap": int(require_key(cfg, "ba_n_bootstrap", str(args.config))),
        "coverage_fraction": float(
            args.coverage_fraction
            if args.coverage_fraction is not None
            else require_key(cfg, "coverage_fraction", str(args.config))
        ),
        "max_dropped_rows": int(require_key(cfg, "max_dropped_rows", str(args.config))),
        "search_variant": "all",
    }
    matrix_paths = sorted(Path(args.matrix_dir).expanduser().resolve().glob("*.npz"))
    if not matrix_paths:
        raise ValueError(f"No .npz matrices found in {args.matrix_dir}.")
    tasks: list[dict[str, Any]] = []
    for idx, npz_path in enumerate(matrix_paths):
        if idx % args.n_shards != args.shard_idx:
            continue
        meta_path = npz_path.with_name(f"{npz_path.stem}_meta.parquet")
        meta = read_table(meta_path, drop_all_empty=False)
        require_columns(meta, ("target",), str(meta_path))
        if int(meta["target"].nunique()) != 1:
            raise ValueError(f"{meta_path}: expected unique 'target'.")
        target_name = str(meta.iloc[0]["target"])
        tasks.append(
            {
                **base_task,
                "npz_path": npz_path,
                "seed": idx,
                "require_balanced_labels": target_name not in unbalanced,
            }
        )
    out_df = pd.DataFrame(
        run_task_batch(tasks, summarize_score_matrix, max_workers=resolve_n_jobs(args.n_jobs))
    )
    out_path = (
        Path(args.output_dir).expanduser().resolve()
        / f"chance_summary_shard_{args.shard_idx}.parquet"
    )
    assert_no_identifiers(out_df.columns, str(out_path))
    return write_table(out_df, out_path)


def _run_figure_inputs(args: argparse.Namespace) -> Path:
    summary_cfg = load_yaml_config(Path(args.config).expanduser().resolve())
    fig_path = Path(args.figure_config).expanduser().resolve()
    fig_cfg = load_yaml_config(fig_path)
    panels = require_key(fig_cfg, "panels", str(fig_path))
    fig_paths = require_key(fig_cfg, "paths", str(fig_path))
    labels = load_yaml_config(
        resolve_report_path(fig_path.parent, require_key(fig_paths, "labels", f"{fig_path}[paths]"))
    )
    cohort_groups = require_key(labels, "cohort_groups", "decoding_labels")

    score_targets: dict[str, str] = {}
    for panel in panels:
        if panel["type"] == "score":
            group_keys = panel.get("group_keys")
            if group_keys is not None:
                target = str(require_key(panel, "target", "score_panel"))
                for gkey in group_keys:
                    score_targets[str(gkey)] = target
            else:
                for row in require_key(panel, "rows", "score_panel"):
                    if "group_key" in row:
                        score_targets[str(row["group_key"])] = str(
                            require_key(row, "target", "score_row")
                        )

    specs: list[dict[str, Any]] = []
    for panel in panels:
        if panel["type"] == "histograms":
            group_keys = panel.get("group_keys")
            if group_keys is not None:
                target = str(require_key(panel, "target", "histograms_panel"))
                for gkey in group_keys:
                    gk = str(gkey)
                    specs.append(
                        {
                            "group_key": gk,
                            "cohort": str(cohort_groups[gk]["cohort"]),
                            "target": target,
                        }
                    )
            else:
                for grp in require_key(panel, "groups", "histograms_panel"):
                    gkey = str(require_key(grp, "group_key", "histogram_group"))
                    tgt = grp.get("target")
                    resolved_tgt = score_targets[gkey] if tgt is None else str(tgt)
                    specs.append({**grp, "target": resolved_tgt})

    agg_json = read_json(Path(args.cohort_aggregates).expanduser().resolve())
    raw_tot = int(agg_json["dataset_totals"]["raw_unique_children"])
    part_df = read_participants(Path(args.participants_tsv).expanduser().resolve())
    ec_set, eo_set = usable_subjects_from_features(args.recording_features)
    analysed_ids, cohort_ids = select_bids_cohort_ids(
        part_df, ec_subjects=ec_set, eo_subjects=eo_set
    )
    return build_decoding_figure_inputs(
        fits_parquet=Path(args.fits_parquet).expanduser().resolve(),
        predictions_parquet=Path(args.predictions_parquet).expanduser().resolve(),
        participants_tsv=Path(args.participants_tsv).expanduser().resolve(),
        classical_config_yaml=Path(args.classical_config).expanduser().resolve(),
        output_dir=Path(args.output_dir).expanduser().resolve(),
        group_specs=specs,
        raw_total=raw_tot,
        analysed_ids=analysed_ids,
        cohort_ids=cohort_ids,
        n_window_features=_count_descriptor_features(args.window_features),
        n_recording_features=_count_descriptor_features(args.recording_features),
        summary_cfg=summary_cfg,
        split_variants_cohorts=list(args.split_variants_cohorts),
    )["chance_summary"]


def _run_null_curves(args: argparse.Namespace) -> Path:
    cfg_path = Path(args.config).expanduser().resolve()
    cfg = load_yaml_config(cfg_path)
    nc_cfg = require_key(cfg, "null_curves", str(cfg_path))
    summary_paths = [Path(p).expanduser().resolve() for p in args.summaries]
    if not summary_paths:
        raise ValueError("Provide at least one summary table path.")
    df = pd.concat(
        [read_table(fp, drop_all_empty=False) for fp in summary_paths], ignore_index=True
    )
    curves = build_null_curves(
        df,
        n_points=int(require_key(nc_cfg, "n_points", f"{cfg_path}[null_curves]")),
        n_shuffles=int(require_key(nc_cfg, "n_shuffles", f"{cfg_path}[null_curves]")),
        seed=int(require_key(nc_cfg, "seed", f"{cfg_path}[null_curves]")),
        grid_min=float(require_key(nc_cfg, "grid_min", f"{cfg_path}[null_curves]")),
        grid_max=float(require_key(nc_cfg, "grid_max", f"{cfg_path}[null_curves]")),
    )
    if not curves:
        raise ValueError("No multiclass targets (n_c2 > 0) found in input summaries.")
    return write_json(Path(args.output).expanduser().resolve(), curves)


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point with ``shard``, ``figure-inputs``, and ``null-curves`` subcommands."""
    parser = argparse.ArgumentParser(
        description="Compute child-level decoding summaries, chance shards, and null curves."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_shard = sub.add_parser("shard", help="Compute chance bands and fair scores for one shard.")
    p_shard.add_argument("--config", type=Path, required=True)
    p_shard.add_argument("--matrix-dir", type=Path, required=True)
    p_shard.add_argument("--output-dir", type=Path, required=True)
    p_shard.add_argument("--shard-idx", type=int, required=True)
    p_shard.add_argument("--n-shards", type=int, required=True)
    p_shard.add_argument("--n-jobs", type=int, required=True)
    p_shard.add_argument("--n-shuffles", type=int, default=None)
    p_shard.add_argument("--n-repeats", type=int, default=None)
    p_shard.add_argument("--n-bootstrap", type=int, default=None)
    p_shard.add_argument("--coverage-fraction", type=float, default=None)
    p_shard.set_defaults(handler=_run_shard)

    p_fig = sub.add_parser("figure-inputs", help="Build derived figure inputs from decoding runs.")
    p_fig.add_argument("--config", type=Path, required=True)
    p_fig.add_argument("--fits-parquet", type=Path, required=True)
    p_fig.add_argument("--predictions-parquet", type=Path, required=True)
    p_fig.add_argument("--participants-tsv", type=Path, required=True)
    p_fig.add_argument("--classical-config", type=Path, required=True)
    p_fig.add_argument("--figure-config", type=Path, required=True)
    p_fig.add_argument("--cohort-aggregates", type=Path, required=True)
    p_fig.add_argument("--window-features", type=Path, required=True)
    p_fig.add_argument("--recording-features", type=Path, required=True)
    p_fig.add_argument("--output-dir", type=Path, required=True)
    p_fig.add_argument("--split-variants-cohorts", nargs="*", default=())
    p_fig.set_defaults(handler=_run_figure_inputs)

    p_null = sub.add_parser("null-curves", help="Build empirical OvR null curves JSON.")
    p_null.add_argument("--config", type=Path, required=True)
    p_null.add_argument("--summaries", nargs="+", type=Path, required=True)
    p_null.add_argument("--output", type=Path, required=True)
    p_null.set_defaults(handler=_run_null_curves)

    args = parser.parse_args(argv)
    return args.handler(args)


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-summary``."""
    main()


if __name__ == "__main__":
    cli()
