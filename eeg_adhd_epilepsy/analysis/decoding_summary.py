"""Child-level decoding summaries, chance bands, and figure inputs."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from coco_pipe.decoding import proba_columns
from coco_pipe.io import read_json, read_table, save_npz, write_json
from coco_pipe.utils import permute_labels_within_strata, resolve_n_jobs, run_task_batch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from eeg_adhd_epilepsy.analysis.cohort_summary import (
    select_bids_cohort_ids,
    usable_subjects_from_features,
)
from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL, descriptor_feature_columns
from eeg_adhd_epilepsy.analysis.utils.ensemble import (
    child_column,
    child_unit_predictions,
    ranked_auc,
)
from eeg_adhd_epilepsy.io.bids import read_participants
from eeg_adhd_epilepsy.metadata.cohort import patient_id_col
from eeg_adhd_epilepsy.metadata.patients import AGE_GROUP_LABELS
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
    valid = (
        stats.index[stats["ok"] & (stats["pos"] > 0) & (stats["pos"] == stats["neg"])]
        if balanced
        else stats.index[stats["ok"] & (stats["cnt"] >= 2) & (stats["cnt"] % 2 == 0)]
    )
    n_dropped_pairs = int(len(stats) - len(valid))
    if max_dropped_pairs is not None and n_dropped_pairs > int(max_dropped_pairs):
        raise ValueError(
            f"Dropped {n_dropped_pairs} incomplete/unbalanced pair(s) (max {max_dropped_pairs})."
        )
    kept = scores.isel(child=frame["pair"].isin(valid).to_numpy())
    _, inv = np.unique(np.asarray(kept.coords[MATCH_PAIR_COL]), return_inverse=True)
    arr = np.atleast_2d(kept.to_numpy().astype(np.float64, copy=False))
    nonfin = ~np.isfinite(arr) if arr.ndim == 2 else ~np.all(np.isfinite(arr), axis=-1)
    bad = np.zeros((int(inv.max()) + 1, arr.shape[0]), dtype=np.int32)
    np.add.at(bad, inv, nonfin.T)
    mask = bad[inv].T > 0
    masked = np.where(mask[..., None] if arr.ndim == 3 else mask, np.nan, arr)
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


def summarize_score_matrix(task: Mapping[str, Any]) -> dict[str, Any]:
    """Highest AUC, chance band, best-row counts, and cutoff balanced accuracy."""
    npz_path = Path(task["npz_path"])
    with np.load(npz_path) as loaded:
        coords: dict[str, Any] = {"y": ("child", np.asarray(loaded["y"], dtype=np.int8))}
        if MATCH_PAIR_COL in loaded:
            coords[MATCH_PAIR_COL] = ("child", np.asarray(loaded[MATCH_PAIR_COL]))
        s_raw = np.asarray(loaded["S"], dtype=np.float64)
        dims = ("analysis", "child", "class") if s_raw.ndim == 3 else ("analysis", "child")
        scores = xr.DataArray(s_raw, dims=dims, coords=coords)

    meta = read_table(npz_path.with_name(f"{npz_path.stem}_meta.parquet"), drop_all_empty=False)
    kept = meta["coverage_frac"].to_numpy(float) >= float(task["coverage_fraction"])
    meta_k, scores_k = meta.loc[kept].reset_index(drop=True), scores.isel(analysis=kept)
    for kcol in ("cohort", "target", "scope", "kind"):
        if int(meta_k[kcol].nunique()) != 1:
            raise ValueError(f"Expected unique {kcol!r} in {npz_path}.")

    vals_arr = scores_k.to_numpy()
    has_fin = np.any(np.isfinite(vals_arr), axis=tuple(range(1, vals_arr.ndim)))
    n_drop, max_drop = int((~has_fin).sum()), int(task["max_dropped_rows"])
    if n_drop > max_drop:
        raise ValueError(f"{npz_path}: {n_drop} non-finite analysis row(s) (max {max_drop}).")
    if n_drop:
        meta_k = meta_k.loc[has_fin].reset_index(drop=True)
        scores_k = scores_k.isel(analysis=has_fin)

    matched = MATCH_PAIR_COL in scores_k.coords
    if matched:
        max_dp = task.get("max_dropped_pairs")
        data = drop_incomplete_pairs(
            scores_k,
            require_balanced_labels=bool(task["require_balanced_labels"]),
            max_dropped_pairs=None if max_dp is None else int(max_dp),
        )
        n_dropped_pairs = int(data.attrs["n_dropped_pairs"])
    else:
        data, n_dropped_pairs = scores_k, 0

    seed = int(task["seed"])
    chance = chance_band_for_highest_auc(data, n_shuffles=int(task["n_shuffles"]), seed=seed)
    b_i = chance["best_index"]
    best, b_row = meta_k.iloc[b_i], data.to_numpy()[b_i]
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
        groups = np.asarray(data.coords[MATCH_PAIR_COL]) if matched else None
        cutoff = summarize_binary_cutoff_accuracy(
            y_all, b_row, groups=groups, n_bootstrap=int(task["ba_n_bootstrap"]), seed=seed
        )
    out = {k: str(best[k]) for k in ("cohort", "target", "scope", "kind", "variant")}
    out |= {"matched": matched, "search_variant": str(task["search_variant"])}
    out |= {"n_analyses_total": len(meta), "n_analyses_kept": len(meta_k)}
    out |= {"n_dropped_rows": n_drop, "n_dropped_pairs": n_dropped_pairs}
    out |= {"n_children_best": len(y_best), "n_pos_best": n_pos, "n_neg_best": n_neg}
    out |= {"counts_label": cnt_lbl, "highest_auc": chance["highest_auc"]}
    out |= {"chance_p95": chance["chance_p95"], "p_highest": chance["p_value"]}
    out |= {"above_chance": chance["above_chance"], "best_analysis": analysis_key(best)}
    return out | cutoff


def summarize_cross_scope_chance(
    matrices_by_scope: Mapping[str, tuple[xr.DataArray, pd.DataFrame]],
    *,
    required_scopes: Sequence[str] = ("EC_baseline", "EO_baseline", "pooled"),
    coverage_fraction: float = 0.80,
    n_shuffles: int = 1000,
    ba_n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Cross-eye-state max AUC, synchronized permutation chance ceiling, and winning cutoff BA."""
    missing = [sc for sc in required_scopes if sc not in matrices_by_scope]
    if missing:
        raise ValueError(f"Missing required scope(s) for cross-scope summary: {missing}.")

    per_scope: dict[str, tuple[xr.DataArray, pd.DataFrame, np.ndarray, int, float]] = {}
    ids_seen: set[tuple[str, str, str, bool]] = set()
    for sc in required_scopes:
        scores, meta = matrices_by_scope[sc]
        kept = meta["coverage_frac"].to_numpy(float) >= float(coverage_fraction)
        meta_k, scores_k = meta.loc[kept].reset_index(drop=True), scores.isel(analysis=kept)
        if meta_k.empty:
            raise ValueError(f"No analyses passed coverage_fraction={coverage_fraction} in {sc!r}.")
        for kcol in ("cohort", "target", "kind"):
            if int(meta_k[kcol].nunique()) != 1:
                raise ValueError(f"Expected unique {kcol!r} in cross-scope matrix {sc!r}.")
        is_mat = MATCH_PAIR_COL in scores_k.coords
        ids_seen.add(
            (
                str(meta_k["cohort"].iloc[0]),
                str(meta_k["target"].iloc[0]),
                str(meta_k["kind"].iloc[0]),
                is_mat,
            )
        )
        data = drop_incomplete_pairs(scores_k) if is_mat else scores_k
        y_sc = np.asarray(data.coords["y"], dtype=np.int8)
        obs = _matrix_aucs(data.to_numpy(), y_sc)
        best_i = int(np.nanargmax(obs))
        per_scope[sc] = (data, meta_k, y_sc, best_i, float(obs[best_i]))

    if len(ids_seen) != 1:
        raise ValueError(
            f"Cross-scope matrices disagree on (cohort, target, kind, matched): {ids_seen}."
        )
    cohort, target, kind, matched = next(iter(ids_seen))
    best_scope = max(required_scopes, key=lambda sc: per_scope[sc][4])
    b_data, b_meta, b_y, b_idx, hi = per_scope[best_scope]
    b_row = b_data.to_numpy()[b_idx]
    fin = np.isfinite(b_row) if b_row.ndim == 1 else np.all(np.isfinite(b_row), axis=-1)
    y_best = b_y[fin]
    n_pos, n_neg = int(np.sum(y_best == 1)), int(np.sum(y_best == 0))
    if matched and n_pos != n_neg:
        raise ValueError(
            f"Unbalanced matched counts ({n_pos} != {n_neg}) in {cohort}/{best_scope}."
        )

    p95 = p_val = float("nan")
    above = False
    if kind == "descriptors" and n_shuffles > 0:
        rng = np.random.default_rng(seed)
        if matched:
            union_keys = sorted(
                {
                    str(v)
                    for sc in required_scopes
                    for v in per_scope[sc][0].coords[MATCH_PAIR_COL].values
                }
            )
            key_i = {k: i for i, k in enumerate(union_keys)}
            flips = rng.integers(0, 2, size=(n_shuffles, len(union_keys)), dtype=np.int8)
            scope_nulls = []
            for sc in required_scopes:
                d_sc, _, y_sc, _, _ = per_scope[sc]
                idx = np.array([key_i[str(v)] for v in d_sc.coords[MATCH_PAIR_COL].values], int)
                perms = y_sc[None, :] ^ flips[:, idx]
                scope_nulls.append(np.nanmax(_matrix_aucs(d_sc.to_numpy(), perms), axis=0))
        else:
            has_cid = all("child_id" in per_scope[sc][0].coords for sc in required_scopes)
            union_ids = (
                sorted(
                    {
                        str(v)
                        for sc in required_scopes
                        for v in per_scope[sc][0].coords["child_id"].values
                    }
                )
                if has_cid
                else list(map(str, range(max(len(per_scope[sc][2]) for sc in required_scopes))))
            )
            id_i = {k: i for i, k in enumerate(union_ids)}
            keys = rng.random((n_shuffles, len(union_ids)))
            scope_nulls = []
            for sc in required_scopes:
                d_sc, _, y_sc, _, _ = per_scope[sc]
                idx = (
                    np.array([id_i[str(v)] for v in d_sc.coords["child_id"].values], int)
                    if has_cid
                    else np.arange(len(y_sc))
                )
                ord_k = np.argsort(keys[:, idx], axis=1)
                perms = np.zeros((n_shuffles, len(y_sc)), dtype=np.int8)
                perms[np.arange(n_shuffles)[:, None], ord_k[:, : int(np.sum(y_sc == 1))]] = 1
                scope_nulls.append(np.nanmax(_matrix_aucs(d_sc.to_numpy(), perms), axis=0))
        lhi_cross = np.maximum.reduce(scope_nulls)
        p95 = float(np.percentile(lhi_cross, 95, method="higher"))
        p_val = float((int(np.sum(lhi_cross >= hi)) + 1) / (n_shuffles + 1))
        above = bool(hi > p95)
        if (hi > p95 + 1e-12 and not (p_val <= 0.05 and above)) or (
            hi < p95 - 1e-12 and not (p_val > 0.05 and not above)
        ):
            raise ValueError(
                f"Cross-scope chance invariant failed: auc={hi}, p95={p95}, p={p_val}."
            )

    groups = np.asarray(b_data.coords[MATCH_PAIR_COL]) if matched else None
    cutoff = summarize_binary_cutoff_accuracy(
        b_y, b_row, groups=groups, n_bootstrap=ba_n_bootstrap, seed=seed
    )
    best_row = b_meta.iloc[b_idx]
    out = {
        "cohort": cohort,
        "target": target,
        "scope": "best",
        "best_scope": best_scope,
        "kind": kind,
        "variant": str(best_row["variant"]),
        "matched": matched,
        "search_variant": "all",
        "n_children_best": len(y_best),
        "n_pos_best": n_pos,
        "n_neg_best": n_neg,
        "counts_label": f"{n_pos}/{n_neg}",
        "highest_auc": hi,
        "chance_p95": p95,
        "p_highest": p_val,
        "above_chance": above,
        "best_analysis": analysis_key(best_row),
    }
    return out | cutoff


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
    fits_df: pd.DataFrame, preds_by_key: Mapping[tuple[str, str], pd.DataFrame], *, matched: bool
) -> tuple[xr.DataArray, pd.DataFrame]:
    """Aggregate fit predictions into an anonymous score matrix (2D binary or 3D multiclass)."""
    fit_rows, per_fit, y_map, pair_map, n_cls = [], [], {}, {}, 2
    for _, row in fits_df.iterrows():
        sub = preds_by_key[(str(row["fit"]), str(row["model"]))]
        pcols = proba_columns(sub.columns)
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
            if "inference_unit" in sub.columns:
                raw_keys: Any = sub["inference_unit"].astype(str)
            else:
                ch_s = sub[child_column(sub)].astype(str)
                raw_keys = (
                    zip(ch_s, sub["y_true"].astype(int), strict=True)
                    if any(isinstance(uk, tuple) for uk in units["unit_key"])
                    else ch_s
                )
            pair_map.update(zip(raw_keys, sub["Group"], strict=True))

    unit_keys = sorted(y_map)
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
    inv_max = 1.0 / int(n_fin.max())
    coords: dict[str, Any] = {"y": ("child", np.array([y_map[uk] for uk in unit_keys], np.int8))}
    if matched:
        coords[MATCH_PAIR_COL] = ("child", np.array([pair_map[uk] for uk in unit_keys]))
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
        pcols, units = proba_columns(sub.columns), child_unit_predictions(sub)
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
) -> dict[str, Any]:
    """Build anonymous cohort exclusion counts, covariates, and UpSet overlap counts."""
    id_col = patient_id_col(participants_df)
    dedup = participants_df.drop_duplicates(subset=[id_col]).copy()
    dedup[id_col] = dedup[id_col].astype(str)
    sub = dedup.loc[dedup[id_col].isin(set(map(str, cohort_ids)))].copy()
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
    base_task = {
        **{k: int(summary_cfg[k]) for k in ("ba_n_bootstrap", "max_dropped_rows")},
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
            scores, meta = build_score_matrix(sub, preds_by_key, matched=is_mat)
            sfx = "" if sv == "all" else f"__{sv}"
            stem = f"{coh}__{tgt}__{'m' if is_mat else 'u'}__{sc}__{kind}{sfx}"
            npz_p = mat_dir / f"{stem}.npz"
            write_table(meta, mat_dir / f"{stem}_meta.parquet")
            extra = {MATCH_PAIR_COL: np.asarray(scores.coords[MATCH_PAIR_COL])} if is_mat else {}
            save_npz(
                npz_p,
                S=scores.to_numpy().astype(float),
                y=np.asarray(scores.coords["y"], np.int8),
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


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point with ``shard`` and ``figure-inputs`` subcommands."""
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
        "figure-config cohort-aggregates window-features recording-features output-dir"
    )
    for f in fig_flags.split():
        pf.add_argument(f"--{f}", type=Path, required=True)
    pf.add_argument("--split-variants-cohorts", nargs="*", default=())

    a = p.parse_args(argv)
    cfg = load_yaml_config(Path(a.config).expanduser().resolve())
    if a.command == "shard":
        unbal = {str(t) for t in cfg["unbalanced_pair_targets"]}
        base = {
            **{k: int(cfg[k]) for k in ("ba_n_bootstrap", "max_dropped_rows")},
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

    f_cfg = load_yaml_config(Path(a.figure_config).expanduser().resolve())
    specs = [
        dict(g) for pnl in f_cfg["panels"] if pnl["type"] == "histograms" for g in pnl["groups"]
    ]
    raw_tot = int(
        read_json(Path(a.cohort_aggregates).expanduser())["dataset_totals"]["raw_unique_children"]
    )
    p_tsv = Path(a.participants_tsv).expanduser()
    cls_cfg = load_yaml_config(Path(a.classical_config).expanduser().resolve())
    ec_s, eo_s = usable_subjects_from_features(
        a.recording_features, participants_tsv=p_tsv, classical_config=cls_cfg
    )
    ana_ids, coh_ids = select_bids_cohort_ids(
        read_participants(p_tsv), ec_subjects=ec_s, eo_subjects=eo_s
    )
    w_n, r_n = (
        len(descriptor_feature_columns(read_table(fp, drop_all_empty=False).columns))
        for fp in (a.window_features, a.recording_features)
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
    )["chance_summary"]


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-summary``."""
    main()


if __name__ == "__main__":
    cli()
