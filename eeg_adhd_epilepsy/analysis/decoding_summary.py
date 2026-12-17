"""Child-level decoding summaries, chance bands, five-part fair scores, and figure inputs."""

from __future__ import annotations

import argparse
import glob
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

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL
from eeg_adhd_epilepsy.analysis.utils.ensemble import (
    child_column,
    child_multiclass_scores,
    child_scores,
    multiclass_ovr_auc,
    proba_columns,
    ranked_auc,
)
from eeg_adhd_epilepsy.io import write_table
from eeg_adhd_epilepsy.io.bids import read_participants
from eeg_adhd_epilepsy.metadata.cohort import patient_id_col
from eeg_adhd_epilepsy.reports._common import load_decoding_labels
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = [
    "ANALYSIS_KEY_COLS",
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
_ID_COLS = frozenset(
    {
        "participant_id",
        "subject_id",
        "patient_id",
        "patient_group_id",
        "child_id",
        "pid",
        "pid_hash",
        "subject",
        "study_id",
    }
)


def assert_no_identifiers(keys: Sequence[str], context: str) -> None:
    """Raise ``ValueError`` if ``keys`` contains any child or patient identifier column."""
    if found := sorted({str(k).lower() for k in keys} & _ID_COLS):
        raise ValueError(f"Identifier columns {found} are not permitted in {context}.")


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


def compute_multiclass_ovr_null_curve(
    n_grid: np.ndarray,
    *,
    shares: tuple[float, ...] = (0.144, 0.362, 0.494),
    n_shuffles: int = 4000,
    seed: int = 20261215,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Empirical 2.5th/97.5th percentiles of macro OvR AUC smoothed on the log-log scale."""
    grid, sh = np.asarray(n_grid, float), np.asarray(shares, float)
    sh = sh / sh.sum()
    n_cls, rng = len(sh), np.random.default_rng(seed)
    lo_raw, hi_raw = np.empty(len(grid)), np.empty(len(grid))
    for idx, n_val in enumerate(grid):
        n_tot = int(round(float(n_val)))
        counts = [max(2, int(round(n_tot * float(s)))) for s in sh[:-1]]
        counts.append(max(2, n_tot - sum(counts)))
        n_eff = sum(counts)
        ranks = [rankdata(col) for col in rng.dirichlet(np.ones(n_cls), size=n_eff).T]
        perm = np.argsort(rng.random((n_shuffles, n_eff)), axis=1)
        macro, off = np.zeros(n_shuffles), 0
        for c_i, n_c in enumerate(counts):
            s_r = ranks[c_i][perm[:, off : off + n_c]].sum(axis=1)
            macro += (s_r - n_c * (n_c + 1) * 0.5) / (n_c * (n_eff - n_c))
            off += n_c
        lo_raw[idx], hi_raw[idx] = np.percentile(macro / float(n_cls), [2.5, 97.5])
    hw_raw, log_n = 0.5 * (hi_raw - lo_raw), np.log(grid)
    hw_s = np.exp(np.polyval(np.polyfit(log_n, np.log(hw_raw), deg=2), log_n))
    return 0.5 - hw_s, 0.5 + hw_s, float(np.max(np.abs(hw_s - hw_raw)))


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
    summaries: pd.DataFrame, *, n_points: int = 22, n_shuffles: int = 4000, seed: int = 20261215
) -> dict[str, dict[str, Any]]:
    """Precompute empirical macro OvR chance curves for any multiclass targets in *summaries*."""
    if summaries.empty or "n_c2" not in summaries.columns:
        return {}
    curves, grid_n = {}, np.geomspace(12.0, 1000.0, n_points)
    for target, grp in summaries.loc[summaries["n_c2"].notna()].groupby("target", sort=True):
        denom = grp["n_children"].to_numpy(float)
        ok = denom > 0
        raw = [
            float(np.median(grp.loc[ok, c].to_numpy(float) / denom[ok]))
            for c in ("n_neg", "n_pos", "n_c2")
        ]
        if not np.any(ok) or sum(raw) <= 0:
            continue
        shares = tuple(v / sum(raw) for v in raw)
        lo, hi, resid = compute_multiclass_ovr_null_curve(
            grid_n, shares=shares, n_shuffles=n_shuffles, seed=seed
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
    scores: xr.DataArray, *, require_balanced_labels: bool | None = None
) -> xr.DataArray:
    """Drop incomplete matched pairs and mask partially missing pairs to NaN per analysis."""
    y = np.asarray(scores.coords["y"], dtype=int)
    pairs = np.asarray(scores.coords[MATCH_PAIR_COL])
    is_multiclass = scores.ndim == 3 or not np.all(np.isin(y, [0, 1]))
    balanced = (not is_multiclass) if require_balanced_labels is None else require_balanced_labels
    df = pd.DataFrame({"pair": pairs, "pos": y == 1, "neg": y == 0, "ok": y >= 0, "cnt": 1})
    st = df.groupby("pair", sort=False).agg(
        ok=("ok", "all"), pos=("pos", "sum"), neg=("neg", "sum"), cnt=("cnt", "sum")
    )
    if balanced:
        valid = st.index[st["ok"] & (st["pos"] > 0) & (st["pos"] == st["neg"])]
    else:
        valid = st.index[st["ok"] & (st["cnt"] >= 2) & (st["cnt"] % 2 == 0)]
    kept = scores.isel(child=df["pair"].isin(valid).to_numpy())
    if kept.sizes["child"] == 0:
        return kept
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
    return kept.copy(data=masked[0] if kept.ndim == 1 else masked)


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
) -> dict[str, Any] | None:
    """Highest per-child AUC over analyses covering at least ``coverage_fraction``."""
    if summary_df.empty:
        return None
    m = (
        (summary_df["cohort"] == cohort)
        & (summary_df["target"] == target)
        & (summary_df["matched"].astype(bool) == bool(matched))
        & (summary_df["scope"] == scope)
        & (summary_df["kind"] == kind)
    )
    sub = summary_df.loc[m]
    if sub.empty:
        return None
    kept = sub.loc[sub["n_children"] >= coverage_fraction * float(sub["n_children"].max())]
    kept = kept.dropna(subset=["child_auc"])
    if kept.empty:
        return None
    best = kept.loc[kept["child_auc"].idxmax()]
    return {
        "cohort": cohort,
        "target": target,
        "matched": bool(matched),
        "scope": scope,
        "kind": kind,
        "n_total": int(len(sub)),
        "n_kept": int(len(kept)),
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
    thr = float(np.quantile(s_neg, non_adhd_quantile, method="higher"))
    return {
        "n_adhd": int(len(s_pos)),
        "n_non_adhd": int(len(s_neg)),
        "auc": float(ranked_auc(sc[ok], y[ok])),
        "threshold_at_80_non_adhd": thr,
        "actual_non_adhd_cleared_pct": 100.0 * float(np.mean(s_neg <= thr)),
        "pct_adhd_flagged": 100.0 * float(np.mean(s_pos > thr)),
    }


_BA_COLS = ("bal_acc_pct", "bal_acc_ci95_lo", "bal_acc_ci95_hi", "sens_pct", "spec_pct")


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
    nan = float("nan")
    y_arr, s_arr = np.asarray(y, int), np.asarray(scores, float)
    ok = np.isfinite(s_arr) & np.isin(y_arr, [0, 1])
    y_ok, s_ok = y_arr[ok], s_arr[ok]
    if not (np.any(y_ok == 1) and np.any(y_ok == 0)):
        return dict.fromkeys(_BA_COLS, nan)
    pred = (s_ok >= threshold).astype(int)
    sens, spec = (
        100.0 * float(np.mean(pred[y_ok == 1] == 1)),
        100.0 * float(np.mean(pred[y_ok == 0] == 0)),
    )
    lo = hi = nan
    if n_bootstrap > 0:
        uids = np.asarray(groups)[ok] if groups is not None else np.arange(len(y_ok))
        _, inv = np.unique(uids, return_inverse=True)
        n_u = int(inv.max()) + 1
        pos, neg = (y_ok == 1).astype(np.int64), (y_ok == 0).astype(np.int64)
        u_p, u_n = np.bincount(inv, pos, n_u), np.bincount(inv, neg, n_u)
        u_tp, u_tn = (
            np.bincount(inv, pos * (pred == 1), n_u),
            np.bincount(inv, neg * (pred == 0), n_u),
        )
        rng, boot = np.random.default_rng(seed), []
        for _ in range(n_bootstrap):
            m = np.bincount(rng.integers(0, n_u, size=n_u), minlength=n_u)
            pt, nt = float(m @ u_p), float(m @ u_n)
            if pt > 0 and nt > 0:
                boot.append(50.0 * (float(m @ u_tp) / pt + float(m @ u_tn) / nt))
        if boot:
            lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    return dict(zip(_BA_COLS, (0.5 * (sens + spec), lo, hi, sens, spec), strict=True))


def summarize_score_matrix(task: Mapping[str, Any]) -> dict[str, Any]:
    """Highest AUC, chance band, best-row counts, cutoff balanced accuracy, and fair score."""
    npz_path = Path(task["npz_path"])
    with np.load(npz_path) as z:
        coords: dict[str, Any] = {"y": ("child", np.asarray(z["y"], dtype=np.int8))}
        if MATCH_PAIR_COL in z:
            coords[MATCH_PAIR_COL] = ("child", np.asarray(z[MATCH_PAIR_COL]))
        s_raw = np.asarray(z["S"], dtype=np.float64)
        dims = ("analysis", "child", "class") if s_raw.ndim == 3 else ("analysis", "child")
        scores = xr.DataArray(s_raw, dims=dims, coords=coords)
    meta = read_table(npz_path.with_name(f"{npz_path.stem}_meta.parquet"), drop_all_empty=False)
    cov = float(task.get("coverage_fraction", 0.80))
    kept = meta["coverage_frac"].to_numpy(dtype=float) >= cov
    meta_k, scores_k = meta.loc[kept].reset_index(drop=True), scores.isel(analysis=kept)
    if meta_k.empty:
        raise ValueError(f"No analyses meet coverage >= {cov} in {npz_path}.")
    matched = MATCH_PAIR_COL in scores_k.coords
    target_name = str(meta_k.iloc[0]["target"])
    req_bal = matched and (target_name not in {"sex_separation", "age_separation"})
    data = drop_incomplete_pairs(scores_k, require_balanced_labels=req_bal) if matched else scores_k
    seed = int(task.get("seed", 0))
    chance = chance_band_for_highest_auc(
        data, n_shuffles=int(task.get("n_shuffles", 1000)), seed=seed
    )
    fair = five_part_fair_score(
        data,
        n_parts=int(task.get("n_parts", 5)),
        n_repeats=int(task.get("n_repeats", 200)),
        n_bootstrap=int(task.get("n_bootstrap", 200)),
        seed=seed,
    )
    b_i = chance["best_index"]
    best = meta_k.iloc[b_i]
    best_row = data.to_numpy()[b_i]
    fin = np.isfinite(best_row) if best_row.ndim == 1 else np.all(np.isfinite(best_row), axis=-1)
    y_all = np.asarray(data.coords["y"], dtype=int)
    y_b = y_all[fin]
    if data.ndim == 3:
        cls_c = [int(np.sum(y_b == c)) for c in range(int(data.sizes["class"]))]
        n_pos, n_neg, counts_label = cls_c[1], cls_c[0], "/".join(map(str, cls_c))
        cutoff = dict.fromkeys(_BA_COLS, float("nan"))
    else:
        n_pos, n_neg = int(np.sum(y_b == 1)), int(np.sum(y_b == 0))
        counts_label = f"{n_pos}/{n_neg}"
        pair_arr = np.asarray(data.coords[MATCH_PAIR_COL]) if matched else None
        cutoff = summarize_binary_cutoff_accuracy(
            y_all,
            best_row,
            groups=pair_arr,
            n_bootstrap=int(task.get("ba_n_bootstrap", 1000)),
            seed=seed,
        )
    is_single_v = (
        str(best["kind"]) == "descriptors"
        and "variant" in meta_k
        and meta_k["variant"].nunique() == 1
    )
    return {
        "cohort": str(best["cohort"]),
        "target": target_name,
        "matched": matched,
        "scope": str(best["scope"]),
        "kind": str(best["kind"]),
        "variant": str(best.get("variant", "")),
        "search_variant": str(
            task.get("search_variant", str(best["variant"]) if is_single_v else "all")
        ),
        "n_analyses_total": int(len(meta)),
        "n_analyses_kept": int(len(meta_k)),
        "n_children_best": len(y_b),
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
    epi = pd.to_numeric(frame["epilepsy"], errors="coerce").fillna(0).astype(int)
    res = pd.to_numeric(frame["asm_resistant"], errors="coerce").fillna(0).astype(int)
    aut = pd.to_numeric(frame["autism"], errors="coerce").fillna(0).astype(int)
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
        "n_age_5_8": int((age == "5-8").sum()),
        "n_age_9_12": int((age == "9-12").sum()),
        "n_age_13_18": int((age == "13-18").sum()),
    }


def build_score_matrix(
    fits_df: pd.DataFrame, preds_by_key: Mapping[tuple[str, str], pd.DataFrame], *, matched: bool
) -> tuple[xr.DataArray, pd.DataFrame]:
    """Aggregate fit predictions into an anonymous score matrix (2D binary or 3D multiclass)."""
    fit_rows, per_fit, y_map, pair_map, n_cls = [], [], {}, {}, 2
    for _, row in fits_df.iterrows():
        sub = preds_by_key.get((str(row["fit"]), str(row["model"])))
        if sub is None or sub.empty:
            continue
        pcols = proba_columns(sub)
        is_mc = len(pcols) > 2
        cs = child_multiclass_scores(sub) if is_mc else child_scores(sub)
        n_cls = max(n_cls, len(pcols)) if is_mc else n_cls
        per_fit.append((cs, pcols if is_mc else None))
        fit_rows.append(dict(row))
        y_map.update(zip(cs["child"].astype(str), cs["y"].astype(int), strict=True))
        if matched:
            if "inference_unit" in sub.columns:
                c_keys = sub["inference_unit"].astype(str)
            elif cs["child"].astype(str).str.contains("__", regex=False).any():
                c_keys = (
                    sub[child_column(sub)].astype(str)
                    + "__"
                    + sub["y_true"].astype(int).astype(str)
                )
            else:
                c_keys = sub[child_column(sub)].astype(str)
            pair_map.update(zip(c_keys, sub["Group"], strict=True))
    children = sorted(y_map)
    col_idx = {cid: i for i, cid in enumerate(children)}
    shape = (len(per_fit), len(children), n_cls) if n_cls > 2 else (len(per_fit), len(children))
    mat = np.full(shape, np.nan, dtype=np.float64)
    for r_i, (cs, pcols) in enumerate(per_fit):
        c_idx = [col_idx[c] for c in cs["child"].astype(str)]
        mat[r_i, c_idx] = (
            cs[pcols].to_numpy(float) if pcols is not None else cs["score"].to_numpy(float)
        )
    dims: tuple[str, ...] = ("analysis", "child", "class") if n_cls > 2 else ("analysis", "child")
    n_fin = np.sum(np.all(np.isfinite(mat), axis=-1) if n_cls > 2 else np.isfinite(mat), axis=1)
    coords: dict[str, Any] = {"y": ("child", np.array([y_map[c] for c in children], np.int8))}
    if matched:
        coords[MATCH_PAIR_COL] = ("child", np.array([pair_map[c] for c in children]))
    meta = pd.DataFrame(fit_rows)
    meta["coverage_frac"] = n_fin / float(max(1, int(n_fin.max())) if len(n_fin) else 1)
    return xr.DataArray(mat, dims=dims, coords=coords), meta


def build_analysis_summaries(
    fits_df: pd.DataFrame, preds_by_key: Mapping[tuple[str, str], pd.DataFrame]
) -> pd.DataFrame:
    """Compute per-analysis child AUCs, counts, and precomputed guessing-curve positions."""
    rows: list[dict[str, Any]] = []
    for _, row in fits_df.iterrows():
        sub = preds_by_key.get((str(row["fit"]), str(row["model"])))
        if sub is None or sub.empty:
            continue
        pcols = proba_columns(sub)
        base = {k: v for k, v in row.items() if k != "fit"}
        if len(pcols) > 2:
            mc = child_multiclass_scores(sub)
            y_mc, p_mat = mc["y"].to_numpy(int), mc[pcols].to_numpy(float)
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
        cs = child_scores(sub)
        y, sc = cs["y"].to_numpy(int), cs["score"].to_numpy(float)
        ok = np.isfinite(sc) & np.isin(y, [0, 1])
        n_pos, n_neg = int(np.sum(y[ok] == 1)), int(np.sum(y[ok] == 0))
        auc = float(ranked_auc(sc[ok], y[ok])) if (n_pos and n_neg) else float("nan")
        cc = cs["child"].astype(str)
        n_obs = n_pos + n_neg
        n_ch = (
            int(cc.loc[ok].str.split("__").str[0].nunique())
            if not cc.empty and cc.str.contains("__", regex=False).any()
            else n_obs
        )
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
    if not frame.empty:
        frame["guessing_position"] = classify_guessing_position(
            frame["n_children"].to_numpy(float), frame["child_auc"].to_numpy(float)
        )
        for tgt, curve in build_null_curves(frame).items():
            m = frame["target"].astype(str) == tgt
            frame.loc[m, "guessing_position"] = classify_curve_position(
                frame.loc[m, "n_children"].to_numpy(float),
                frame.loc[m, "child_auc"].to_numpy(float),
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
    id_col = (
        patient_id_col(participants_df)
        if "patient_group_id" in participants_df
        else "participant_id"
    )
    dedup = participants_df.drop_duplicates(subset=[id_col]).copy()
    dedup[id_col] = dedup[id_col].astype(str)
    sub = dedup.loc[dedup[id_col].isin(set(map(str, cohort_ids)))].copy()
    for col in ("adhd", "epilepsy", "autism"):
        sub[col] = pd.to_numeric(sub[col], errors="raise").astype(int)
    if "adhd_med" in sub.columns:
        sub["adhd_med"] = sub["adhd_med"].fillna("none").astype(str).str.strip().str.lower()
    else:
        med = (
            sub.get("psychostimulant_category", pd.Series("", index=sub.index))
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
        )
        on_s = pd.to_numeric(sub.get("psychostimulant", 0), errors="coerce").fillna(0).astype(int)
        sub["adhd_med"] = np.where(on_s == 1, np.where(med == "", "other", med), "none")
    grp = ["adhd", "epilepsy", "autism", "adhd_med"]
    upset = (
        sub.groupby(grp, as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .query("count > 0")
        .sort_values(by=["count", *grp], ascending=[False, False, True, True, True])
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
    """Select each group's best cell and precompute anonymous histogram scores and stats."""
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
        s_lbl = load_decoding_labels()["scopes"].get(scope, scope)
        out[gkey] = {
            "group_key": gkey,
            "cohort": cohort,
            "scope": scope,
            "scope_label": s_lbl,
            "cell_label": f"{s_lbl}, {'matched' if matched else 'not matched'}",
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
    window_seconds: int = 10,
    coverage_fraction: float = 0.80,
    n_shuffles: int = 1000,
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
    window_seconds: int = 10,
    split_variants_cohorts: Sequence[str] = (),
    **summary_kwargs: Any,
) -> dict[str, Path]:
    """Build all derived figure inputs directly from repo decoding outputs and write them."""
    mat_dir = output_dir / "matrices"
    mat_dir.mkdir(parents=True, exist_ok=True)
    fits_df = read_table(fits_parquet, drop_all_empty=False)
    preds = read_table(predictions_parquet, drop_all_empty=False)
    p_keys = [preds["fit"].astype(str), preds["Model"].astype(str)]
    preds_by_key = {(str(f), str(m)): part for (f, m), part in preds.groupby(p_keys, sort=False)}
    succ = fits_df.loc[fits_df["status"] == "success"]
    summaries = build_analysis_summaries(succ, preds_by_key)
    matrices, chance_rows, n_shuf = {}, [], int(summary_kwargs.get("n_shuffles", 1000))
    cols = ["cohort", "target", "matched", "scope", "kind"]
    split_set, idx = set(split_variants_cohorts), 0
    for (coh, tgt, mat, sc, kind), grp in succ.groupby(cols, sort=True):
        is_mat = bool(mat)
        sub_runs = [(grp, "all")]
        if str(coh) in split_set and str(kind) == "descriptors" and "variant" in grp:
            sub_runs.extend((vg, str(vn)) for vn, vg in grp.groupby("variant", sort=True))
        for sub, sv in sub_runs:
            scores, meta = build_score_matrix(sub, preds_by_key, matched=is_mat)
            assert_no_identifiers(meta.columns, "score_matrix_meta")
            sfx = "" if sv == "all" else f"__{sv}"
            stem = f"{coh}__{tgt}__{'m' if is_mat else 'u'}__{sc}__{kind}{sfx}"
            npz_p = mat_dir / f"{stem}.npz"
            write_table(meta, mat_dir / f"{stem}_meta.parquet")
            extra = {MATCH_PAIR_COL: np.asarray(scores.coords[MATCH_PAIR_COL])} if is_mat else {}
            s_arr, y_arr = scores.to_numpy().astype(float), np.asarray(scores.coords["y"], np.int8)
            save_npz(npz_p, S=s_arr, y=y_arr, **extra)
            if sv == "all" and str(kind) == "descriptors":
                matrices[(str(coh), str(tgt), is_mat, str(sc))] = (scores, meta)
            n_s = n_shuf if str(kind) == "descriptors" else 0
            task = {
                **summary_kwargs,
                "npz_path": npz_p,
                "n_shuffles": n_s,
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
        coverage_fraction=float(summary_kwargs.get("coverage_fraction", 0.80)),
        n_shuffles=n_shuf,
    )
    hists, null_curves = (
        build_histogram_data(matrices, chance_df, group_specs),
        build_null_curves(summaries),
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


def _n_desc(val: int | None, path: Path) -> int:
    if val is not None:
        return int(val)
    cols = read_table(path, drop_all_empty=False).columns
    return sum(str(c).startswith(("band_", "param_", "complexity_")) for c in cols)


def _run_build_figure_inputs(args: argparse.Namespace) -> Path:
    from eeg_adhd_epilepsy.analysis.cohort_summary import usable_subjects_from_features

    panels = load_yaml_config(Path(args.figure_config).expanduser().resolve()).get("panels", ())
    s_tgt = {
        str(r["group_key"]): str(r["target"])
        for p in panels
        if p.get("type") == "score"
        for r in p.get("rows", ())
        if "group_key" in r and "target" in r
    }
    specs = [
        {**g, "target": str(g.get("target") or s_tgt[str(g["group_key"])])}
        for p in panels
        if p.get("type") == "histograms"
        for g in p.get("groups", ())
    ]
    raw_tot = (
        int(args.raw_total)
        if args.raw_total is not None
        else int(read_json(args.cohort_aggregates)["dataset_totals"]["raw_unique_children"])
    )
    part_df = read_participants(args.participants_tsv)
    id_col = patient_id_col(part_df) if "patient_group_id" in part_df else "participant_id"
    elig = part_df.loc[part_df["age_group"].astype(str).str.strip() != "0-4"]
    if args.recording_features is not None:
        ec_s, eo_s = usable_subjects_from_features(args.recording_features)
        elig = elig.loc[elig["subject"].isin(ec_s | eo_s)]
    is_a = pd.to_numeric(elig["adhd"], errors="coerce").fillna(-1).astype(int)
    is_s = pd.to_numeric(elig["psychostimulant"], errors="coerce").fillna(-1).astype(int)
    coh_m = ((is_a == 1) & (is_s == 1)) | ((is_a == 0) & (is_s == 0))
    ks = (
        "fits_parquet predictions_parquet participants_tsv "
        "n_shuffles n_repeats n_bootstrap coverage_fraction"
    )
    kw = {k: getattr(args, k) for k in ks.split()}
    return build_decoding_figure_inputs(
        **kw,
        classical_config_yaml=args.classical_config,
        output_dir=Path(args.output_dir).expanduser().resolve(),
        group_specs=specs,
        raw_total=raw_tot,
        analysed_ids=elig[id_col].dropna().astype(str).unique().tolist(),
        cohort_ids=elig.loc[coh_m, id_col].dropna().astype(str).unique().tolist(),
        n_window_features=_n_desc(args.n_window_features, args.window_features),
        n_recording_features=_n_desc(args.n_recording_features, args.recording_features),
        split_variants_cohorts=list(args.split_variants_cohorts or ()),
    )["chance_summary"]


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point for cluster sharded chance-band and fair-score computation."""
    p = argparse.ArgumentParser(
        description="Compute chance bands and fair scores on score matrices."
    )
    p.add_argument("--matrix-dir", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--n-shuffles", type=int, default=1000)
    p.add_argument("--n-repeats", type=int, default=200)
    p.add_argument("--n-bootstrap", type=int, default=200)
    p.add_argument("--coverage-fraction", type=float, default=0.80)
    p_flags = (
        "--output --fits-parquet --predictions-parquet --participants-tsv --classical-config "
        "--figure-config --cohort-aggregates --window-features --recording-features"
    )
    for f in p_flags.split():
        p.add_argument(f, type=Path, default=None)
    for f, d in (
        ("--null-n-points", 22),
        ("--null-n-shuffles", 4000),
        ("--seed", 20261215),
        ("--raw-total", None),
        ("--n-window-features", None),
        ("--n-recording-features", None),
    ):
        p.add_argument(f, type=int, default=d)
    p.add_argument("--null-curves-from", nargs="+", default=None)
    p.add_argument("--build-figure-inputs", action="store_true")
    p.add_argument("--split-variants-cohorts", nargs="*", default=("pooled_01_all_subjects_total",))
    args = p.parse_args(argv)
    if args.null_curves_from:
        paths = [
            Path(m)
            for r in args.null_curves_from
            for m in (sorted(glob.glob(str(r))) if any(c in str(r) for c in "*?[") else [str(r)])
        ]
        df_nc = pd.concat([read_table(fp, drop_all_empty=False) for fp in paths], ignore_index=True)
        curves = build_null_curves(
            df_nc, n_points=args.null_n_points, n_shuffles=args.null_n_shuffles, seed=args.seed
        )
        return write_json(Path(args.output).expanduser().resolve(), curves)
    if args.build_figure_inputs:
        return _run_build_figure_inputs(args)
    base = {
        "n_shuffles": args.n_shuffles,
        "n_repeats": args.n_repeats,
        "n_bootstrap": args.n_bootstrap,
        "coverage_fraction": args.coverage_fraction,
    }
    tasks = [
        {**base, "npz_path": path, "seed": idx}
        for idx, path in enumerate(sorted(args.matrix_dir.glob("*.npz")))
        if idx % args.n_shards == args.shard_idx
    ]
    out_df = pd.DataFrame(
        run_task_batch(tasks, summarize_score_matrix, max_workers=resolve_n_jobs(args.n_jobs))
    )
    out_p = args.output_dir / f"chance_summary_shard_{args.shard_idx}.parquet"
    assert_no_identifiers(out_df.columns, str(out_p))
    return write_table(out_df, out_p)


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-summary``."""
    main()


if __name__ == "__main__":
    cli()
