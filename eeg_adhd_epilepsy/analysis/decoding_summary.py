"""Child-level decoding summaries, chance bands, and figure inputs."""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from coco_pipe.io import read_json, read_table, save_npz, write_json
from coco_pipe.utils import resolve_n_jobs, run_task_batch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from eeg_adhd_epilepsy.analysis.cohort_summary import (
    _annotate_bids_rest_availability,
    _classify_bids_child_pool,
    select_bids_cohort_ids,
    select_representative_row,
    usable_subjects_from_features,
)
from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL, descriptor_feature_columns
from eeg_adhd_epilepsy.analysis.utils.ensemble import (
    active_proba_columns,
    child_column,
    child_unit_predictions,
    ranked_auc,
)
from eeg_adhd_epilepsy.io.bids import read_participants
from eeg_adhd_epilepsy.metadata.cohort import patient_id_col
from eeg_adhd_epilepsy.metadata.patients import AGE_EXCLUDED_GROUP, AGE_GROUP_LABELS
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = [
    "ANALYSIS_KEY_COLS",
    "BALANCED_ACCURACY_COLS",
    "analysis_key",
    "build_analysis_summaries",
    "build_cohort_counts",
    "build_decoding_figure_inputs",
    "build_histogram_data",
    "build_medication_figure_inputs",
    "build_null_curves",
    "build_schematic_counts",
    "build_score_matrix",
    "chance_band_for_highest_auc",
    "classify_curve_position",
    "classify_guessing_position",
    "drop_incomplete_pairs",
    "eval_log_interp_bounds",
    "guessing_bounds_auc",
    "highest_score_over_analyses",
    "summarize_binary_cutoff_accuracy",
    "summarize_cross_scope_chance",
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
    vals = (str(row[c]) if (c in row and pd.notna(row[c])) else "" for c in ANALYSIS_KEY_COLS)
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


def eval_log_interp_bounds(
    n_arr: np.ndarray,
    grid_n: Sequence[float] | np.ndarray,
    grid_lo: Sequence[float] | np.ndarray,
    grid_hi: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate tabulated chance bounds linearly in ``log(N)``."""
    gn = np.asarray(grid_n, float)
    lx, lg = np.log(np.clip(np.asarray(n_arr, float), gn[0], gn[-1])), np.log(gn)
    return np.interp(lx, lg, np.asarray(grid_lo, float)), np.interp(
        lx, lg, np.asarray(grid_hi, float)
    )


def classify_curve_position(
    n_children: np.ndarray, aucs: np.ndarray, *, curve: Mapping[str, Any] | None = None
) -> np.ndarray:
    """Classify analysis AUCs against analytical or precomputed empirical chance curves."""
    if curve is None:
        return classify_guessing_position(n_children, aucs)
    lo, hi = eval_log_interp_bounds(n_children, curve["grid_n"], curve["grid_lo"], curve["grid_hi"])
    vals = np.asarray(aucs, float)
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
    mc = summaries.loc[summaries["n_c2"].notna() & (summaries["n_c2"] > 0)]
    if mc.empty:
        return {}
    grid_n = np.geomspace(float(grid_min), float(grid_max), int(n_points))
    log_n, curves, n_shuf = np.log(grid_n), {}, int(n_shuffles)
    for target, grp in mc.groupby("target", sort=True):
        denom = grp["n_children"].to_numpy(float)
        ok = denom > 0
        raw = [
            float(np.median(grp.loc[ok, c].to_numpy(float) / denom[ok]))
            for c in ("n_neg", "n_pos", "n_c2")
        ]
        shares = [v / sum(raw) for v in raw]
        n_cls, rng = len(shares), np.random.default_rng(int(seed))
        lo_raw, hi_raw = np.empty(len(grid_n)), np.empty(len(grid_n))
        for idx, n_val in enumerate(grid_n):
            n_tot = int(round(float(n_val)))
            cnts = [max(2, int(round(n_tot * s))) for s in shares[:-1]]
            cnts.append(max(2, n_tot - sum(cnts)))
            n_eff = sum(cnts)
            ranks = [rankdata(col) for col in rng.dirichlet(np.ones(n_cls), size=n_eff).T]
            perm = np.argsort(rng.random((n_shuf, n_eff)), axis=1)
            macro, off = np.zeros(n_shuf), 0
            for ci, nc in enumerate(cnts):
                rsum = ranks[ci][perm[:, off : off + nc]].sum(axis=1)
                macro += (rsum - nc * (nc + 1) * 0.5) / (nc * (n_eff - nc))
                off += nc
            lo_raw[idx], hi_raw[idx] = np.percentile(macro / n_cls, [2.5, 97.5])
        hw = 0.5 * (hi_raw - lo_raw)
        sm = np.exp(np.polyval(np.polyfit(log_n, np.log(hw), deg=2), log_n))
        curves[str(target)] = {
            "kind": "empirical_ovr",
            "shares": shares,
            "n_shuffles": n_shuf,
            "grid_n": grid_n.tolist(),
            "grid_lo": (0.5 - sm).tolist(),
            "grid_hi": (0.5 + sm).tolist(),
            "max_residual": float(np.max(np.abs(sm - hw))),
        }
    return curves


def _anon_key(value: Any) -> int:
    """Deterministic anonymous int64 key (never ``-1``, which marks unpaired entries)."""
    raw = int.from_bytes(
        hashlib.blake2b(str(value).encode("utf-8"), digest_size=8).digest(), "little", signed=True
    )
    return 1 if raw == -1 else raw


def _missing_pair_mask(values: np.ndarray) -> np.ndarray:
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError(f"Expected integer pair keys, got dtype {values.dtype}.")
    return values == -1


def drop_incomplete_pairs(
    scores: xr.DataArray,
    *,
    require_balanced_labels: bool | None = None,
    max_dropped_pairs: int | None = None,
) -> xr.DataArray:
    """Mask incomplete matched pairs per analysis row and drop all-NaN columns.

    Counts incomplete pairs per row (a missing-key single child counts as one incomplete pair),
    checks the max across rows against ``max_dropped_pairs``, and stores it in
    ``attrs["max_incomplete_pairs_per_row"]``.
    """
    y = np.asarray(scores.coords["y"], dtype=int)
    is_3d = scores.ndim == 3
    arr = (
        scores.to_numpy().astype(np.float64, copy=True)
        if is_3d
        else np.atleast_2d(scores.to_numpy().astype(np.float64, copy=True))
    )
    n_rows, n_ch = arr.shape[:2]
    mp_raw = np.asarray(scores.coords[MATCH_PAIR_COL])
    mp_2d = mp_raw if mp_raw.ndim == 2 else np.broadcast_to(mp_raw, (n_rows, n_ch))
    is_multiclass = is_3d or not np.all(np.isin(y, [0, 1]))
    balanced = (
        (not is_multiclass) if require_balanced_labels is None else bool(require_balanced_labels)
    )
    fin = np.all(np.isfinite(arr), axis=-1) if is_3d else np.isfinite(arr)
    drop_mask = np.zeros((n_rows, n_ch), dtype=bool)
    buckets: dict[tuple[bytes, bytes], list[int]] = {}
    for r in range(n_rows):
        buckets.setdefault((fin[r].tobytes(), mp_2d[r].tobytes()), []).append(r)

    max_row_dropped = 0
    for row_ids in buckets.values():
        r0 = row_ids[0]
        f_cols = np.flatnonzero(fin[r0])
        if len(f_cols) == 0:
            continue
        p_vals, y_vals = mp_2d[r0, f_cols], y[f_cols]
        missing = _missing_pair_mask(p_vals)
        bad_local = missing.copy()
        n_bad = int(missing.sum())
        groups: dict[Any, list[int]] = {}
        for li in np.flatnonzero(~missing):
            groups.setdefault(p_vals[li], []).append(int(li))
        for members in groups.values():
            ys = y_vals[members]
            ok_g = bool(np.all(ys >= 0)) and (
                (int(np.sum(ys == 1)) > 0 and int(np.sum(ys == 1)) == int(np.sum(ys == 0)))
                if balanced
                else (len(members) >= 2 and len(members) % 2 == 0)
            )
            if not ok_g:
                bad_local[members] = True
                n_bad += 1
        max_row_dropped = max(max_row_dropped, n_bad)
        if np.any(bad_local):
            drop_mask[np.ix_(row_ids, f_cols[bad_local])] = True

    if max_dropped_pairs is not None and max_row_dropped > int(max_dropped_pairs):
        raise ValueError(
            f"Max incomplete pairs in one analysis row is {max_row_dropped} "
            f"(max {max_dropped_pairs})."
        )
    if np.any(drop_mask):
        arr = np.where(drop_mask[..., None] if is_3d else drop_mask, np.nan, arr)
    fin_post = np.all(np.isfinite(arr), axis=-1) if is_3d else np.isfinite(arr)
    keep_col = np.any(fin_post, axis=0)
    out = scores.copy(data=arr[0] if scores.ndim == 1 else arr).isel(child=keep_col)
    out.attrs["max_incomplete_pairs_per_row"] = max_row_dropped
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
    m = (
        (summary_df["cohort"] == cohort)
        & (summary_df["target"] == target)
        & (summary_df["matched"].astype(bool) == bool(matched))
        & (summary_df["scope"] == scope)
        & (summary_df["kind"] == kind)
    )
    sub = summary_df.loc[m]
    kept = sub.loc[sub["n_children"] >= coverage_fraction * float(sub["n_children"].max())]
    n_dropped_rows = int(kept["child_auc"].isna().sum())
    if n_dropped_rows > max_dropped_rows:
        raise ValueError(
            f"Dropped {n_dropped_rows} analysis row(s) with NaN child_auc (max {max_dropped_rows})."
        )
    kept = kept.dropna(subset=["child_auc"])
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


def _chance_stats(hi: float, null_hi: np.ndarray) -> tuple[float, float, bool]:
    if len(null_hi) == 0:
        return float("nan"), float("nan"), False
    p95 = float(np.percentile(null_hi, 95, method="higher"))
    return p95, float((int(np.sum(null_hi >= hi)) + 1) / (len(null_hi) + 1)), bool(hi > p95)


def _best_row_summary(
    data: xr.DataArray, best: pd.Series, b_i: int, *, matched: bool, ba_n_bootstrap: int, seed: int
) -> dict[str, Any]:
    b_row = data.to_numpy()[b_i]
    fin = np.isfinite(b_row) if b_row.ndim == 1 else np.all(np.isfinite(b_row), axis=-1)
    y_all = np.asarray(data.coords["y"], int)
    y_best = y_all[fin]
    if data.ndim == 3:
        cc = [int(np.sum(y_best == c)) for c in range(int(data.sizes["class"]))]
        n_pos, n_neg, cnt_lbl = cc[1], cc[0], "/".join(map(str, cc))
        cutoff = dict.fromkeys(BALANCED_ACCURACY_COLS, float("nan"))
    else:
        n_pos, n_neg = int(np.sum(y_best == 1)), int(np.sum(y_best == 0))
        cnt_lbl = f"{n_pos}/{n_neg}"
        mp = np.asarray(data.coords[MATCH_PAIR_COL]) if matched else None
        groups = (mp[b_i] if mp.ndim == 2 else mp) if mp is not None else None
        cutoff = summarize_binary_cutoff_accuracy(
            y_all, b_row, groups=groups, n_bootstrap=ba_n_bootstrap, seed=seed
        )
    row = dict(variant=str(best["variant"]), n_children_best=len(y_best), n_pos_best=n_pos)
    return (
        row
        | dict(n_neg_best=n_neg, counts_label=cnt_lbl, best_analysis=analysis_key(best))
        | cutoff
    )


def _synchronized_null_max(
    datasets: Sequence[xr.DataArray], *, matched: bool, n_shuffles: int, seed: int
) -> np.ndarray:
    """Per-shuffle max AUC across score matrices with exact row-level label synchronization."""
    if n_shuffles <= 0:
        return np.array([], dtype=np.float64)
    rng = np.random.default_rng(seed)

    if matched:
        union_p: set[str] = set()
        prepared: list[
            tuple[np.ndarray, np.ndarray, list[tuple[list[int], np.ndarray, list[str]]]]
        ] = []
        for data in datasets:
            arr = data.to_numpy()
            y = np.asarray(data.coords["y"], dtype=np.int8)
            n_rows, n_ch = arr.shape[:2]
            mp_raw = np.asarray(data.coords[MATCH_PAIR_COL])
            mp_2d = mp_raw if mp_raw.ndim == 2 else np.broadcast_to(mp_raw, (n_rows, n_ch))
            fin = np.all(np.isfinite(arr), axis=-1) if arr.ndim == 3 else np.isfinite(arr)
            buckets: dict[tuple[bytes, bytes], list[int]] = {}
            for r in range(n_rows):
                buckets.setdefault((fin[r].tobytes(), mp_2d[r].tobytes()), []).append(r)
            b_list = []
            for row_ids in buckets.values():
                r0 = row_ids[0]
                f_cols = np.flatnonzero(fin[r0])
                if len(f_cols) < 2 or len(np.unique(y[f_cols])) < 2:
                    continue
                p_keys = [str(v) for v in mp_2d[r0, f_cols]]
                union_p.update(p_keys)
                b_list.append((row_ids, f_cols, p_keys))
            prepared.append((arr, y, b_list))
        key_i = {k: i for i, k in enumerate(sorted(union_p))}
        flips = rng.integers(0, 2, size=(n_shuffles, len(key_i)), dtype=np.int8)
        scope_nulls = []
        for arr, y, b_list in prepared:
            sc_max = np.full(n_shuffles, -np.inf, dtype=np.float64)
            for row_ids, f_cols, p_keys in b_list:
                y_fin = y[f_cols]
                p_idx = np.array([key_i[k] for k in p_keys], dtype=np.intp)
                by_p: dict[int, list[int]] = {}
                for j, pk in enumerate(p_idx):
                    by_p.setdefault(int(pk), []).append(j)
                sizes = sorted({len(ms) for ms in by_p.values()})
                if sizes != [2]:
                    raise ValueError(
                        f"Matched shuffle requires 2-child pairs; found group sizes {sizes}."
                    )
                partner = np.empty(len(f_cols), dtype=np.intp)
                for a_i, b_i in by_p.values():
                    partner[a_i], partner[b_i] = b_i, a_i
                perms = np.where(flips[:, p_idx], y_fin[partner][None, :], y_fin[None, :])
                sc_max = np.fmax(
                    sc_max, np.nanmax(_matrix_aucs(arr[row_ids][:, f_cols], perms), axis=0)
                )
            scope_nulls.append(sc_max)
        return np.maximum.reduce(scope_nulls)

    union_c: set[str] = set()
    prepared_u = []
    for data in datasets:
        arr = data.to_numpy()
        y = np.asarray(data.coords["y"], dtype=np.int8)
        n_rows, _ = arr.shape[:2]
        cids = [str(v) for v in data.coords["child_id"].values]
        union_c.update(cids)
        fin = np.all(np.isfinite(arr), axis=-1) if arr.ndim == 3 else np.isfinite(arr)
        buckets_u: dict[bytes, list[int]] = {}
        for r in range(n_rows):
            buckets_u.setdefault(fin[r].tobytes(), []).append(r)
        b_list_u = [
            (row_ids, f_cols)
            for row_ids in buckets_u.values()
            for f_cols in (np.flatnonzero(fin[row_ids[0]]),)
            if len(f_cols) >= 2 and len(np.unique(y[f_cols])) >= 2
        ]
        prepared_u.append((arr, y, cids, b_list_u))
    key_i = {k: i for i, k in enumerate(sorted(union_c))}
    u_draws = rng.random((n_shuffles, len(key_i)))
    row_ar = np.arange(n_shuffles)[:, None]
    scope_nulls = []
    for arr, y, cids, b_list_u in prepared_u:
        c_idx_all = np.array([key_i[k] for k in cids], dtype=np.intp)
        sc_max = np.full(n_shuffles, -np.inf, dtype=np.float64)
        for row_ids, f_cols in b_list_u:
            y_fin = y[f_cols]
            ord_k = np.argsort(u_draws[:, c_idx_all[f_cols]], axis=1)
            perms = np.zeros((n_shuffles, len(f_cols)), dtype=np.int8)
            if arr.ndim == 2:
                perms[row_ar, ord_k[:, : int(np.sum(y_fin == 1))]] = 1
            else:
                off = 0
                for cls_v in range(int(arr.shape[2])):
                    cnt = int(np.sum(y_fin == cls_v))
                    if cnt > 0:
                        perms[row_ar, ord_k[:, off : off + cnt]] = cls_v
                        off += cnt
            sc_max = np.fmax(
                sc_max, np.nanmax(_matrix_aucs(arr[row_ids][:, f_cols], perms), axis=0)
            )
        scope_nulls.append(sc_max)
    return np.maximum.reduce(scope_nulls)


def chance_band_for_highest_auc(
    scores: xr.DataArray,
    *,
    matched: bool,
    n_shuffles: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Highest observed AUC, 95th-percentile chance ceiling, and permutation p-value."""
    y = np.asarray(scores.coords["y"], dtype=np.int8)
    obs = _matrix_aucs(scores.to_numpy(), y)
    best_i = int(np.nanargmax(obs))
    hi = float(obs[best_i])
    null_hi = _synchronized_null_max(
        [scores], matched=bool(matched), n_shuffles=n_shuffles, seed=seed
    )
    p95, p_val, above = _chance_stats(hi, null_hi)
    return {
        "highest_auc": hi,
        "best_index": best_i,
        "chance_p95": p95,
        "p_value": p_val,
        "above_chance": above,
        "null_highest": null_hi,
    }


def summarize_histogram_group(
    labels: np.ndarray, scores: np.ndarray, *, non_adhd_quantile: float = 0.80
) -> dict[str, float | int]:
    """Per-child histogram AUC, non-ADHD quantile threshold, and ADHD flag share."""
    y, sc = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    ok = np.isfinite(sc) & np.isin(y, [0, 1])
    s_neg, s_pos = sc[ok & (y == 0)], sc[ok & (y == 1)]
    thr = float(np.quantile(s_neg, non_adhd_quantile, method="higher"))
    return {
        "n_adhd": int(len(s_pos)),
        "n_non_adhd": int(len(s_neg)),
        "auc": float(roc_auc_score(y[ok], sc[ok])),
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
    y_a, s_a = np.asarray(y, int), np.asarray(scores, float)
    ok = np.isfinite(s_a) & np.isin(y_a, [0, 1])
    y_ok, s_ok = y_a[ok], s_a[ok]
    pred = (s_ok >= threshold).astype(int)
    pos_m, neg_m = y_ok == 1, y_ok == 0
    sens = 100.0 * int(np.sum(pred[pos_m] == 1)) / int(np.sum(pos_m))
    spec = 100.0 * int(np.sum(pred[neg_m] == 0)) / int(np.sum(neg_m))
    lo = hi = float("nan")
    if n_bootstrap > 0:
        uids = np.asarray(groups)[ok] if groups is not None else np.arange(len(y_ok))
        _, inv = np.unique(uids, return_inverse=True)
        nu, pos, neg = (
            int(inv.max()) + 1,
            (y_ok == 1).astype(np.int64),
            (y_ok == 0).astype(np.int64),
        )
        u_p, u_n = np.bincount(inv, pos, nu), np.bincount(inv, neg, nu)
        u_tp = np.bincount(inv, pos * (pred == 1), nu)
        u_tn = np.bincount(inv, neg * (pred == 0), nu)
        rng = np.random.default_rng(seed)
        m = np.array(
            [np.bincount(rng.integers(0, nu, size=nu), minlength=nu) for _ in range(n_bootstrap)]
        )
        pt, nt = m @ u_p, m @ u_n
        v = (pt > 0) & (nt > 0)
        boot = 50.0 * ((m[v] @ u_tp) / pt[v] + (m[v] @ u_tn) / nt[v])
        lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    return dict(zip(BALANCED_ACCURACY_COLS, (0.5 * (sens + spec), lo, hi, sens, spec), strict=True))


def _load_score_matrix(npz_path: Path) -> xr.DataArray:
    with np.load(npz_path) as loaded:
        coords: dict[str, Any] = {
            "y": ("child", np.asarray(loaded["y"], dtype=np.int8)),
            "child_id": ("child", np.asarray(loaded["child_id"])),
        }
        if MATCH_PAIR_COL in loaded:
            mp = np.asarray(loaded[MATCH_PAIR_COL])
            coords[MATCH_PAIR_COL] = (("analysis", "child") if mp.ndim == 2 else "child", mp)
        s_raw = np.asarray(loaded["S"], dtype=np.float64)
        dims = ("analysis", "child", "class") if s_raw.ndim == 3 else ("analysis", "child")
        return xr.DataArray(s_raw, dims=dims, coords=coords)


def _prepare_score_matrix(
    scores: xr.DataArray,
    meta: pd.DataFrame,
    *,
    coverage_fraction: float,
    max_dropped_rows: int,
    max_dropped_pairs: int | None,
    require_balanced_labels: bool,
    label: str = "score matrix",
) -> tuple[xr.DataArray, pd.DataFrame, bool, bool, int, int]:
    """Filter by coverage, guard non-finite rows, and mask incomplete pairs once."""
    kept = meta["coverage_frac"].to_numpy(float) >= float(coverage_fraction)
    meta_k, scores_k = meta.loc[kept].reset_index(drop=True), scores.isel(analysis=kept)
    for kcol in ("cohort", "target", "scope", "kind", "matched"):
        if int(meta_k[kcol].nunique()) != 1:
            raise ValueError(f"Expected unique {kcol!r} in {label}.")
    vals_arr = scores_k.to_numpy()
    has_fin = np.any(np.isfinite(vals_arr), axis=tuple(range(1, vals_arr.ndim)))
    n_drop, max_drop = int((~has_fin).sum()), int(max_dropped_rows)
    if n_drop > max_drop:
        raise ValueError(f"{label}: {n_drop} non-finite analysis row(s) (max {max_drop}).")
    if n_drop:
        meta_k = meta_k.loc[has_fin].reset_index(drop=True)
        scores_k = scores_k.isel(analysis=has_fin)
    has_pair = MATCH_PAIR_COL in scores_k.coords
    is_matched = bool(meta_k["matched"].iloc[0])
    if has_pair:
        data = drop_incomplete_pairs(
            scores_k,
            require_balanced_labels=require_balanced_labels,
            max_dropped_pairs=None if max_dropped_pairs is None else int(max_dropped_pairs),
        )
        max_incomplete = int(data.attrs["max_incomplete_pairs_per_row"])
    else:
        data, max_incomplete = scores_k, 0
    return data, meta_k, is_matched, has_pair, n_drop, max_incomplete


def summarize_score_matrix(task: Mapping[str, Any]) -> dict[str, Any]:
    """Highest AUC, chance band, best-row counts, and cutoff balanced accuracy."""
    npz_path = Path(task["npz_path"])
    scores = _load_score_matrix(npz_path)
    meta = read_table(npz_path.with_name(f"{npz_path.stem}_meta.parquet"), drop_all_empty=False)
    require_balanced = bool(task["require_balanced_labels"])
    data, meta_k, is_matched, has_pair, n_drop, max_incomplete_pairs = _prepare_score_matrix(
        scores,
        meta,
        coverage_fraction=float(task["coverage_fraction"]),
        max_dropped_rows=int(task["max_dropped_rows"]),
        max_dropped_pairs=task["max_dropped_pairs"],
        require_balanced_labels=require_balanced,
        label=str(npz_path),
    )

    seed = int(task["seed"])
    chance = chance_band_for_highest_auc(
        data,
        n_shuffles=int(task["n_shuffles"]),
        seed=seed,
        matched=has_pair and require_balanced,
    )
    b_i = chance["best_index"]
    best = meta_k.iloc[b_i]
    out = {k: str(best[k]) for k in ("cohort", "target", "scope", "kind")}
    out |= {"matched": is_matched, "search_variant": str(task["search_variant"])}
    out |= {"n_analyses_total": len(meta), "n_analyses_kept": len(meta_k)}
    out |= {"n_dropped_rows": n_drop, "max_incomplete_pairs_per_row": max_incomplete_pairs}
    out |= {"highest_auc": chance["highest_auc"], "chance_p95": chance["chance_p95"]}
    out |= {"p_highest": chance["p_value"], "above_chance": chance["above_chance"]}
    return out | _best_row_summary(
        data, best, b_i, matched=has_pair, ba_n_bootstrap=int(task["ba_n_bootstrap"]), seed=seed
    )


def summarize_cross_scope_chance(
    matrices_by_scope: Mapping[str, tuple[xr.DataArray, pd.DataFrame]],
    *,
    required_scopes: Sequence[str],
    coverage_fraction: float,
    n_shuffles: int,
    ba_n_bootstrap: int,
    seed: int,
    max_dropped_rows: int,
    max_dropped_pairs: int | None,
    require_balanced_labels: bool,
) -> dict[str, Any]:
    """Cross-eye-state max AUC, synchronized permutation chance ceiling, and winning cutoff BA."""
    per_scope: dict[str, tuple[xr.DataArray, pd.DataFrame, int, float]] = {}
    ids_seen: set[tuple[str, str, str, bool, bool]] = set()
    for sc in required_scopes:
        scores, meta = matrices_by_scope[sc]
        data, meta_k, is_mat, has_pair, _, _ = _prepare_score_matrix(
            scores,
            meta,
            coverage_fraction=coverage_fraction,
            max_dropped_rows=max_dropped_rows,
            max_dropped_pairs=max_dropped_pairs,
            require_balanced_labels=require_balanced_labels,
            label=f"scope {sc!r}",
        )
        ids_seen.add(
            (*(str(meta_k[c].iloc[0]) for c in ("cohort", "target", "kind")), is_mat, has_pair)
        )
        obs = _matrix_aucs(data.to_numpy(), np.asarray(data.coords["y"], dtype=np.int8))
        best_i = int(np.nanargmax(obs))
        per_scope[sc] = (data, meta_k, best_i, float(obs[best_i]))
    if len(ids_seen) != 1:
        raise ValueError(f"Cross-scope matrices disagree on identity: {ids_seen}.")
    cohort, target, kind, matched, has_pair = next(iter(ids_seen))
    best_scope = max(required_scopes, key=lambda sc: per_scope[sc][3])
    b_data, b_meta, b_idx, hi = per_scope[best_scope]

    null_hi = (
        _synchronized_null_max(
            [per_scope[sc][0] for sc in required_scopes],
            matched=has_pair and require_balanced_labels,
            n_shuffles=n_shuffles,
            seed=seed,
        )
        if kind == "descriptors"
        else np.array([], np.float64)
    )
    p95, p_val, above = _chance_stats(hi, null_hi)

    out = dict(cohort=cohort, target=target, scope="best", best_scope=best_scope, kind=kind)
    out |= dict(matched=matched, search_variant="all", highest_auc=hi, chance_p95=p95)
    out |= dict(p_highest=p_val, above_chance=above)
    return out | _best_row_summary(
        b_data,
        b_meta.iloc[b_idx],
        b_idx,
        matched=has_pair,
        ba_n_bootstrap=ba_n_bootstrap,
        seed=seed,
    )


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


def build_score_matrix(
    fits_df: pd.DataFrame,
    preds_by_key: Mapping[tuple[str, str], pd.DataFrame],
    *,
    matched: bool,
    within_child_targets: Collection[str],
) -> tuple[xr.DataArray, pd.DataFrame]:
    """Aggregate fit predictions into an anonymous score matrix (2D binary or 3D multiclass)."""
    targets = {str(t) for t in fits_df["target"].unique()}
    if len(targets) != 1:
        raise ValueError(f"Expected unique 'target' in fits_df, got {sorted(targets)}.")
    target = next(iter(targets))
    within_child = target in {str(t) for t in within_child_targets}
    fit_rows, per_fit, row_groups_list, y_map, n_cls = [], [], [], {}, 2
    for _, row in fits_df.iterrows():
        sub = preds_by_key[(str(row["fit"]), str(row["model"]))]
        pcols = active_proba_columns(sub)
        is_mc = len(pcols) > 2
        units = child_unit_predictions(sub)
        if not within_child and bool(units["child"].duplicated().any()):
            raise ValueError(f"Duplicated child IDs in fit {row['fit']!r} for target {target!r}.")
        n_cls = max(n_cls, len(pcols)) if is_mc else n_cls
        per_fit.append((units, pcols if is_mc else None))
        fit_rows.append(dict(row))
        for ukey, y_val in zip(units["unit_key"], units["y"].astype(int), strict=True):
            if ukey in y_map and y_map[ukey] != y_val:
                raise ValueError("Conflicting target labels for an inference unit across fits.")
            y_map[ukey] = y_val
        if matched and not within_child:
            raw_keys = (
                sub["inference_unit"].astype(str)
                if "inference_unit" in sub.columns
                else sub[child_column(sub)].astype(str)
            )
            row_groups_list.append(dict(zip(raw_keys, sub["Group"].astype(str), strict=True)))

    use_pairs = matched or within_child
    unit_keys = sorted(y_map)
    col_idx = {ukey: idx for idx, ukey in enumerate(unit_keys)}
    shape = (len(per_fit), len(unit_keys), n_cls) if n_cls > 2 else (len(per_fit), len(unit_keys))
    mat = np.full(shape, np.nan, dtype=np.float64)
    pair_mat = np.full((len(per_fit), len(unit_keys)), -1, dtype=np.int64) if use_pairs else None
    for row_idx, (units, pcols) in enumerate(per_fit):
        c_idx = [col_idx[ukey] for ukey in units["unit_key"]]
        mat[row_idx, c_idx] = (
            units[pcols].to_numpy(float) if pcols is not None else units["score"].to_numpy(float)
        )
        if pair_mat is not None:
            r_grp = (
                dict(zip(units["unit_key"], units["child"].astype(str), strict=True))
                if within_child
                else row_groups_list[row_idx]
            )
            by_grp: dict[str, list[Any]] = {}
            for ukey in units["unit_key"]:
                by_grp.setdefault(r_grp[ukey], []).append(ukey)
            for members in by_grp.values():
                pos_m = [uk for uk in members if y_map[uk] == 1]
                neg_m = [uk for uk in members if y_map[uk] == 0]
                if len(pos_m) == 1 and len(neg_m) == 1:
                    pkey = _anon_key(pos_m[0])
                elif len(members) >= 2:
                    pkey = _anon_key(min(members, key=str))
                else:
                    continue
                for uk in members:
                    pair_mat[row_idx, col_idx[uk]] = pkey
    dims: tuple[str, ...] = ("analysis", "child", "class") if n_cls > 2 else ("analysis", "child")
    n_fin = np.sum(np.all(np.isfinite(mat), axis=-1) if n_cls > 2 else np.isfinite(mat), axis=1)
    inv_max = 1.0 / int(n_fin.max())
    coords: dict[str, Any] = {
        "y": ("child", np.array([y_map[uk] for uk in unit_keys], np.int8)),
        "child_id": ("child", np.array([_anon_key(uk) for uk in unit_keys], np.int64)),
    }
    if pair_mat is not None:
        coords[MATCH_PAIR_COL] = (("analysis", "child"), pair_mat)
    meta = pd.DataFrame(fit_rows)
    meta["coverage_frac"] = n_fin * inv_max
    return xr.DataArray(mat, dims=dims, coords=coords), meta


def build_analysis_summaries(
    fits_df: pd.DataFrame,
    preds_by_key: Mapping[tuple[str, str], pd.DataFrame],
    *,
    null_curve_cfg: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute per-analysis child AUCs, counts, and guessing-curve positions."""
    rows: list[dict[str, Any]] = []
    for _, row in fits_df.iterrows():
        sub = preds_by_key[(str(row["fit"]), str(row["model"]))]
        pcols, units = active_proba_columns(sub), child_unit_predictions(sub)
        base = {k: v for k, v in row.items() if k != "fit"}
        y = units["y"].to_numpy(int)
        if len(pcols) > 2:
            p_mat = units[pcols].to_numpy(float)
            ok = np.all(np.isfinite(p_mat), axis=1) & (y >= 0)
            y_ok, p_ok = y[ok], p_mat[ok]
            auc = float(
                roc_auc_score(
                    y_ok, p_ok / p_ok.sum(axis=1, keepdims=True), multi_class="ovr", average="macro"
                )
            )
            extra = {"n_children": len(y_ok), "n_c2": int(np.sum(y_ok == 2))}
        else:
            sc = units["score"].to_numpy(float)
            ok = np.isfinite(sc) & np.isin(y, [0, 1])
            y_ok = y[ok]
            auc = float(roc_auc_score(y_ok, sc[ok]))
            extra = {
                "n_children": int(units.loc[ok, "child"].nunique()),
                "n_obs": len(y_ok),
                "n_c2": float("nan"),
            }
        rows.append(
            {
                **base,
                **extra,
                "n_pos": int(np.sum(y_ok == 1)),
                "n_neg": int(np.sum(y_ok == 0)),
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
        for target, curve in build_null_curves(frame.loc[is_mc], **null_curve_cfg).items():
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
    ec_subjects: Sequence[str] | set[str] | None = None,
    eo_subjects: Sequence[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Build anonymous cohort exclusion counts, covariates, and UpSet overlap counts."""
    id_col = patient_id_col(participants_df)
    frame = (
        _annotate_bids_rest_availability(participants_df, ec_subjects or (), eo_subjects or ())
        if (ec_subjects is not None or eo_subjects is not None)
        else participants_df
    )
    ids_s = frame[id_col].astype(str)
    coh_set, ana_set = set(map(str, cohort_ids)), set(map(str, analysed_ids))
    reps = []
    for _, rows in frame.loc[ids_s.isin(coh_set)].groupby(
        ids_s.loc[ids_s.isin(coh_set)], sort=True
    ):
        if "has_rest" in rows.columns:
            _, pool, _, _ = _classify_bids_child_pool(rows)
        else:
            age_ok = rows["age_group"].astype(str).str.strip() != AGE_EXCLUDED_GROUP
            elig = rows.loc[age_ok] if age_ok.any() else rows
            is_stim = pd.to_numeric(elig["adhd"]).astype(int).eq(1) & pd.to_numeric(
                elig["psychostimulant"]
            ).astype(int).eq(1)
            pool = elig.loc[is_stim] if is_stim.any() else elig
        reps.append(select_representative_row(pool))
    sub = pd.DataFrame(reps).reset_index(drop=True)
    for col in ("adhd", "epilepsy", "autism", "asm_resistant"):
        sub[col] = pd.to_numeric(sub[col]).astype(int)
    if "adhd_med" in sub.columns:
        raw_med = sub["adhd_med"]
        med_s = raw_med.astype(str).str.strip().str.lower()
        if raw_med.isna().any() or med_s.eq("").any():
            raise ValueError("Missing or empty adhd_med values in participants table.")
        sub["adhd_med"] = med_s
    else:
        cat_raw = sub["psychostimulant_category"]
        med = cat_raw.astype(str).str.strip().str.lower()
        on_s = pd.to_numeric(sub["psychostimulant"]).astype(int)
        bad = (on_s == 1) & (cat_raw.isna() | med.isin({"", "no psychostimulant"}))
        if bad.any():
            raise ValueError(
                f"{int(bad.sum())} stimulant-medicated child(ren) have missing or "
                "'no psychostimulant' category."
            )
        sub["adhd_med"] = np.where(on_s == 1, med, "none")

    grp_cols = ["adhd", "epilepsy", "autism", "adhd_med"]
    upset = (
        sub.groupby(grp_cols, as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .query("count > 0")
        .sort_values(by=["count", *grp_cols], ascending=[False, False, True, True, True])
        .reset_index(drop=True)
    )
    analysed = int(ids_s.drop_duplicates().isin(ana_set).sum())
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
    desc = chance_df.loc[chance_df["kind"] == "descriptors"]
    out: dict[str, dict[str, Any]] = {}
    for spec in group_specs:
        gkey, cohort, target = str(spec["group_key"]), str(spec["cohort"]), str(spec["target"])
        grp = desc.loc[(desc["cohort"] == cohort) & (desc["target"] == target)]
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
    succ = fits_df.loc[fits_df["status"] == "success"]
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
    ec_subjects: Sequence[str] | set[str] | None = None,
    eo_subjects: Sequence[str] | set[str] | None = None,
) -> dict[str, Path]:
    """Build all derived figure inputs directly from repo decoding outputs and write them."""
    mat_dir = output_dir / "matrices"
    mat_dir.mkdir(parents=True, exist_ok=True)
    fits_df = read_table(fits_parquet, drop_all_empty=False)
    preds = read_table(predictions_parquet, drop_all_empty=False)
    p_keys = [preds["fit"].astype(str), preds["Model"].astype(str)]
    preds_by_key = {(str(f), str(m)): part for (f, m), part in preds.groupby(p_keys, sort=False)}
    succ = fits_df.loc[fits_df["status"] == "success"]
    null_curve_cfg = summary_cfg["null_curves"]
    summaries = build_analysis_summaries(succ, preds_by_key, null_curve_cfg=null_curve_cfg)

    n_shuf = int(summary_cfg["n_shuffles"])
    cov = float(summary_cfg["coverage_fraction"])
    unbal = {str(t) for t in summary_cfg["unbalanced_pair_targets"]}
    within_child = {str(t) for t in summary_cfg["within_child_targets"]}
    base_task = {
        **{k: int(summary_cfg[k]) for k in ("ba_n_bootstrap", "max_dropped_rows")},
        "max_dropped_pairs": summary_cfg["max_dropped_pairs"],
        "coverage_fraction": cov,
    }

    matrices, chance_rows = {}, []
    split_set, idx = set(split_variants_cohorts), 0
    for (coh, tgt, mat, sc, kind), grp in succ.groupby(
        ["cohort", "target", "matched", "scope", "kind"], sort=True
    ):
        is_mat = bool(mat)
        sub_runs = [(grp, "all")]
        if str(coh) in split_set and str(kind) == "descriptors":
            sub_runs.extend((vg, str(vn)) for vn, vg in grp.groupby("variant", sort=True))
        for sub, sv in sub_runs:
            scores, meta = build_score_matrix(
                sub, preds_by_key, matched=is_mat, within_child_targets=within_child
            )
            sfx = "" if sv == "all" else f"__{sv}"
            stem = f"{coh}__{tgt}__{'m' if is_mat else 'u'}__{sc}__{kind}{sfx}"
            npz_p = mat_dir / f"{stem}.npz"
            write_table(meta, mat_dir / f"{stem}_meta.parquet")
            extra = (
                {MATCH_PAIR_COL: np.asarray(scores.coords[MATCH_PAIR_COL])}
                if MATCH_PAIR_COL in scores.coords
                else {}
            )
            save_npz(
                npz_p,
                S=scores.to_numpy().astype(float),
                y=np.asarray(scores.coords["y"], np.int8),
                child_id=np.asarray(scores.coords["child_id"]),
                **extra,
            )
            if sv == "all" and str(kind) == "descriptors":
                matrices[(str(coh), str(tgt), is_mat, str(sc))] = (scores, meta)
            task = {
                **base_task,
                "npz_path": npz_p,
                "n_shuffles": n_shuf if str(kind) == "descriptors" else 0,
                "require_balanced_labels": str(tgt) not in unbal,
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
        ec_subjects=ec_subjects,
        eo_subjects=eo_subjects,
    )
    schematic = build_schematic_counts(
        fits_df,
        classical_config_yaml,
        n_target_analyses=n_tgt,
        n_window_features=n_window_features,
        n_recording_features=n_recording_features,
        window_seconds=int(summary_cfg["window_seconds"]),
        coverage_fraction=cov,
        n_shuffles=n_shuf,
    )
    hists = build_histogram_data(matrices, chance_df, group_specs)
    null_curves = build_null_curves(summaries, **null_curve_cfg)
    out: dict[str, Path] = {
        "analysis_summaries": write_table(summaries, output_dir / "analysis_summaries.parquet"),
        "chance_summary": write_table(chance_df, output_dir / "chance_summary.parquet"),
        "cohort_counts": write_json(output_dir / "cohort_counts.json", cohort),
        "histogram_data": write_json(output_dir / "histogram_data.json", hists),
        "schematic_counts": write_json(output_dir / "schematic_counts.json", schematic),
    }
    if null_curves:
        out["null_curves"] = write_json(output_dir / "null_curves.json", null_curves)
    return out


def build_medication_figure_inputs(
    *,
    fits_parquet: Path,
    predictions_parquet: Path,
    output_dir: Path,
    summary_cfg: Mapping[str, Any],
    required_scopes: Sequence[str],
    cross_scope_cohorts: Sequence[str] | None = None,
    cohort_prefixes: Sequence[str] = (),
    targets: Sequence[str] = (),
) -> dict[str, Path]:
    """Build medication analysis summaries, per-scope chance, and cross-scope chance parquets."""
    mat_dir = output_dir / "matrices"
    mat_dir.mkdir(parents=True, exist_ok=True)
    fits_df = read_table(fits_parquet, drop_all_empty=False)
    preds = read_table(predictions_parquet, drop_all_empty=False)
    p_keys = [preds["fit"].astype(str), preds["Model"].astype(str)]
    preds_by_key = {(str(f), str(m)): part for (f, m), part in preds.groupby(p_keys, sort=False)}
    succ = fits_df.loc[fits_df["status"] == "success"]
    if cohort_prefixes:
        succ = succ.loc[succ["cohort"].astype(str).str.startswith(tuple(map(str, cohort_prefixes)))]
    if targets:
        succ = succ.loc[succ["target"].astype(str).isin({str(t) for t in targets})]
    req_scopes = [str(s) for s in required_scopes]
    succ = succ.loc[succ["scope"].astype(str).isin(req_scopes)]
    summaries = build_analysis_summaries(
        succ, preds_by_key, null_curve_cfg=summary_cfg["null_curves"]
    )

    n_shuf = int(summary_cfg["n_shuffles"])
    cov = float(summary_cfg["coverage_fraction"])
    ba_boot = int(summary_cfg["ba_n_bootstrap"])
    max_drop_rows = int(summary_cfg["max_dropped_rows"])
    max_drop_pairs = summary_cfg["max_dropped_pairs"]
    unbal = {str(t) for t in summary_cfg["unbalanced_pair_targets"]}
    within_child = {str(t) for t in summary_cfg["within_child_targets"]}
    base_task = {
        "ba_n_bootstrap": ba_boot,
        "max_dropped_rows": max_drop_rows,
        "max_dropped_pairs": max_drop_pairs,
        "coverage_fraction": cov,
        "search_variant": "all",
    }

    chance_src = (
        succ.loc[succ["cohort"].astype(str).isin({str(c) for c in cross_scope_cohorts})]
        if cross_scope_cohorts is not None
        else succ
    )
    by_cell: dict[tuple[str, str, bool, str], dict[str, tuple[xr.DataArray, pd.DataFrame]]] = {}
    chance_rows: list[dict[str, Any]] = []
    for idx, ((coh, tgt, mat, sc, kind), grp) in enumerate(
        chance_src.groupby(["cohort", "target", "matched", "scope", "kind"], sort=True)
    ):
        is_mat = bool(mat)
        scores, meta = build_score_matrix(
            grp, preds_by_key, matched=is_mat, within_child_targets=within_child
        )
        stem = f"{coh}__{tgt}__{'m' if is_mat else 'u'}__{sc}__{kind}"
        npz_p = mat_dir / f"{stem}.npz"
        write_table(meta, mat_dir / f"{stem}_meta.parquet")
        extra = (
            {MATCH_PAIR_COL: np.asarray(scores.coords[MATCH_PAIR_COL])}
            if MATCH_PAIR_COL in scores.coords
            else {}
        )
        save_npz(
            npz_p,
            S=scores.to_numpy().astype(float),
            y=np.asarray(scores.coords["y"], np.int8),
            child_id=np.asarray(scores.coords["child_id"]),
            **extra,
        )
        task = {
            **base_task,
            "npz_path": npz_p,
            "n_shuffles": n_shuf if str(kind) == "descriptors" else 0,
            "require_balanced_labels": str(tgt) not in unbal,
            "seed": idx,
        }
        chance_rows.append(summarize_score_matrix(task))
        by_cell.setdefault((str(coh), str(tgt), is_mat, str(kind)), {})[str(sc)] = (scores, meta)

    cross_rows = [
        summarize_cross_scope_chance(
            by_cell[key],
            required_scopes=req_scopes,
            coverage_fraction=cov,
            n_shuffles=n_shuf if key[3] == "descriptors" else 0,
            ba_n_bootstrap=ba_boot,
            seed=c_idx,
            max_dropped_rows=max_drop_rows,
            max_dropped_pairs=max_drop_pairs,
            require_balanced_labels=key[1] not in unbal,
        )
        for c_idx, key in enumerate(sorted(by_cell))
    ]
    return {
        "medication_analysis_summaries": write_table(
            summaries, output_dir / "medication_analysis_summaries.parquet"
        ),
        "medication_chance_summary": write_table(
            pd.DataFrame(chance_rows), output_dir / "medication_chance_summary.parquet"
        ),
        "medication_cross_scope_chance": write_table(
            pd.DataFrame(cross_rows), output_dir / "medication_cross_scope_chance.parquet"
        ),
    }


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point with ``shard``, ``figure-inputs``, and ``medication-inputs``."""
    p = argparse.ArgumentParser(description="Compute decoding summaries and cluster shards.")
    sub = p.add_subparsers(dest="command", required=True)
    ps = sub.add_parser("shard")
    for f in ("--config", "--matrix-dir", "--output-dir"):
        ps.add_argument(f, type=Path, required=True)
    for f in ("--shard-idx", "--n-shards", "--n-jobs"):
        ps.add_argument(f, type=int, required=True)
    ps.add_argument("--n-shuffles", type=int, default=None)
    ps.add_argument("--coverage-fraction", type=float, default=None)

    pf = sub.add_parser("figure-inputs")
    fig_flags = (
        "config fits-parquet predictions-parquet participants-tsv classical-config "
        "figure-config cohort-aggregates recording-features output-dir"
    )
    for f in fig_flags.split():
        pf.add_argument(f"--{f}", type=Path, required=True)
    for f in ("--window-features", "--cohort-config"):
        pf.add_argument(f, type=Path, action="extend", nargs="+", required=True)
    pf.add_argument("--split-variants-cohorts", nargs="*", default=())

    pm = sub.add_parser("medication-inputs")
    for f in (
        "config",
        "fits-parquet",
        "predictions-parquet",
        "winners-config",
        "checks-config",
        "output-dir",
    ):
        pm.add_argument(f"--{f}", type=Path, required=True)

    a = p.parse_args(argv)
    cfg = load_yaml_config(Path(a.config).expanduser().resolve())
    if a.command == "shard":
        unbal = {str(t) for t in cfg["unbalanced_pair_targets"]}
        base = {
            **{k: int(cfg[k]) for k in ("ba_n_bootstrap", "max_dropped_rows")},
            "max_dropped_pairs": cfg["max_dropped_pairs"],
            "n_shuffles": int(cfg["n_shuffles"] if a.n_shuffles is None else a.n_shuffles),
            "coverage_fraction": float(
                cfg["coverage_fraction"] if a.coverage_fraction is None else a.coverage_fraction
            ),
            "search_variant": "all",
        }
        mat_paths = sorted(Path(a.matrix_dir).expanduser().resolve().glob("*.npz"))
        tasks = [
            {
                **base,
                "npz_path": mp,
                "seed": i,
                "require_balanced_labels": str(
                    read_table(mp.with_name(f"{mp.stem}_meta.parquet")).iloc[0]["target"]
                )
                not in unbal,
            }
            for i, mp in enumerate(mat_paths)
            if i % a.n_shards == a.shard_idx
        ]
        df = pd.DataFrame(
            run_task_batch(tasks, summarize_score_matrix, max_workers=resolve_n_jobs(a.n_jobs))
        )
        out_p = Path(a.output_dir).expanduser().resolve()
        return write_table(df, out_p / f"chance_summary_shard_{a.shard_idx}.parquet")

    if a.command == "medication-inputs":
        w_cfg = load_yaml_config(Path(a.winners_config).expanduser().resolve())
        c_cfg = load_yaml_config(Path(a.checks_config).expanduser().resolve())
        cohorts = [str(g["cohort"]) for sec in w_cfg["sections"] for g in sec["groups"]]
        cloud = next(pnl for pnl in c_cfg["panels"] if pnl["type"] == "cloud")
        return build_medication_figure_inputs(
            fits_parquet=Path(a.fits_parquet).expanduser().resolve(),
            predictions_parquet=Path(a.predictions_parquet).expanduser().resolve(),
            output_dir=Path(a.output_dir).expanduser().resolve(),
            summary_cfg=cfg,
            required_scopes=cloud["scopes"],
            cross_scope_cohorts=cohorts,
            cohort_prefixes=cloud["cohort_prefixes"],
            targets=cloud["targets"],
        )["medication_cross_scope_chance"]

    f_cfg = load_yaml_config(Path(a.figure_config).expanduser().resolve())
    specs = [
        dict(g) for pnl in f_cfg["panels"] if pnl["type"] == "histograms" for g in pnl["groups"]
    ]
    raw_tot = int(
        read_json(Path(a.cohort_aggregates).expanduser())["dataset_totals"]["raw_unique_children"]
    )
    p_tsv = Path(a.participants_tsv).expanduser()
    cls_cfg = load_yaml_config(Path(a.classical_config).expanduser().resolve())
    coh_cfgs = [load_yaml_config(Path(cp).expanduser().resolve()) for cp in a.cohort_config]
    ec_s, eo_s = usable_subjects_from_features(
        a.window_features,
        participants_tsv=p_tsv,
        classical_config=cls_cfg,
        cohort_configs=coh_cfgs,
    )
    ana_ids, coh_ids = select_bids_cohort_ids(
        read_participants(p_tsv), ec_subjects=ec_s, eo_subjects=eo_s
    )
    w_n, r_n = (
        len(descriptor_feature_columns(read_table(fp, drop_all_empty=False).columns))
        for fp in (a.window_features[0], a.recording_features)
    )
    p_kw = {
        k: Path(getattr(a, k)).expanduser().resolve()
        for k in ("fits_parquet", "predictions_parquet", "participants_tsv", "output_dir")
    }
    return build_decoding_figure_inputs(
        **p_kw,
        classical_config_yaml=Path(a.classical_config).expanduser().resolve(),
        group_specs=specs,
        raw_total=raw_tot,
        analysed_ids=ana_ids,
        cohort_ids=coh_ids,
        n_window_features=w_n,
        n_recording_features=r_n,
        summary_cfg=cfg,
        split_variants_cohorts=list(a.split_variants_cohorts),
        ec_subjects=ec_s,
        eo_subjects=eo_s,
    )["chance_summary"]


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-summary``."""
    main()


if __name__ == "__main__":
    cli()
