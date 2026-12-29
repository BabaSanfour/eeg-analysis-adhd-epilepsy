"""Statistical helpers for decoding AUCs, chance ceilings, and cutoff accuracy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from coco_pipe.decoding import ranked_auc

from eeg_adhd_epilepsy.analysis.descriptor_catalog import analysis_key
from eeg_adhd_epilepsy.utils.constants import MATCH_PAIR_COL

__all__ = [
    "BALANCED_ACCURACY_COLS",
    "chance_bounds_auc",
    "classify_chance_position",
    "draw_matched_flips",
    "eval_log_interp_bounds",
    "summarize_binary_cutoff_accuracy",
    "summarize_chance",
]


def chance_bounds_auc(
    n_pos: np.ndarray | float, n_neg: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """95% analytical chance bounds for binary AUC at class sizes ``n_pos`` and ``n_neg``."""
    np_, nn = np.asarray(n_pos, dtype=float), np.asarray(n_neg, dtype=float)
    half = 1.96 * np.sqrt((np_ + nn + 1.0) / (12.0 * np_ * nn))
    return 0.5 - half, 0.5 + half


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


def classify_chance_position(aucs: Any, lo: Any, hi: Any) -> np.ndarray:
    """Classify analysis AUCs as ``'above'``, ``'below'``, or ``'inside'`` ``[lo, hi]``."""
    vals = np.asarray(aucs, dtype=float)
    return np.where(vals > hi, "above", np.where(vals < lo, "below", "inside"))


def _row_buckets(arr: np.ndarray, pair_keys: np.ndarray) -> list[tuple[list[int], np.ndarray]]:
    """Group analysis rows sharing the exact finite-child mask and row keys."""
    fin = np.all(np.isfinite(arr), axis=-1) if arr.ndim == 3 else np.isfinite(arr)
    buckets: dict[Any, list[int]] = {}
    for r in range(arr.shape[0]):
        buckets.setdefault((fin[r].tobytes(), pair_keys[r].tobytes()), []).append(r)
    return [(row_ids, np.flatnonzero(fin[row_ids[0]])) for row_ids in buckets.values()]


def _matrix_aucs(arr: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute ROC-AUC (or macro OvR AUC when ``arr`` is 3D) over 1D or 2D labels."""
    if arr.ndim == 2:
        return ranked_auc(arr, labels)
    lab = np.atleast_2d(labels)
    out = sum(
        ranked_auc(arr[:, :, c], (lab == c).astype(np.float64)) for c in range(arr.shape[2])
    ) / float(arr.shape[2])
    return out[:, 0] if np.asarray(labels).ndim == 1 else out


def draw_matched_flips(
    datasets: Sequence[xr.DataArray], *, n_shuffles: int, seed: int = 0
) -> tuple[dict[str, int], np.ndarray]:
    """Draw synchronized within-pair flips once across the union of pair keys."""
    union_p: set[str] = set()
    for data in datasets:
        arr = data.to_numpy()
        fin = np.all(np.isfinite(arr), axis=-1) if arr.ndim == 3 else np.isfinite(arr)
        pair_raw = np.asarray(data.coords[MATCH_PAIR_COL])
        vals = pair_raw[fin] if pair_raw.ndim == 2 else pair_raw[np.any(fin, axis=0)]
        union_p.update(str(v) for v in np.unique(vals))
    keys = sorted(union_p)
    flips = np.random.default_rng(seed).integers(0, 2, size=(n_shuffles, len(keys)), dtype=np.int8)
    return {key: idx for idx, key in enumerate(keys)}, flips


def _synchronized_null_max(
    datasets: Sequence[xr.DataArray],
    *,
    n_shuffles: int,
    seed: int,
    matched_flips: tuple[Mapping[str, int], np.ndarray] | None = None,
) -> np.ndarray:
    """Per-shuffle max AUC across score matrices with exact row-level label synchronization."""
    if n_shuffles <= 0:
        return np.array([], dtype=np.float64)
    if matched_flips is not None:
        key_i, flips = matched_flips
    else:
        keys = sorted({str(v) for d in datasets for v in d.coords["child_id"].values})
        key_i = {k: i for i, k in enumerate(keys)}
        u_draws = np.random.default_rng(seed).random((n_shuffles, len(key_i)))
        row_ar = np.arange(n_shuffles)[:, None]

    scope_nulls = []
    coord = MATCH_PAIR_COL if matched_flips is not None else "child_id"
    for data in datasets:
        arr = data.to_numpy()
        y = np.asarray(data.coords["y"], dtype=np.int8)
        names = np.broadcast_to(np.asarray(data.coords[coord]), arr.shape[:2])
        sc_max = np.full(n_shuffles, -np.inf, dtype=np.float64)
        for row_ids, f_cols in _row_buckets(arr, names):
            y_fin = y[f_cols]
            if len(f_cols) < 2 or len(np.unique(y_fin)) < 2:
                continue
            idx = np.fromiter(
                (key_i[str(v)] for v in names[row_ids[0], f_cols]), np.intp, len(f_cols)
            )
            if matched_flips is not None:
                pairs = np.argsort(idx).reshape(-1, 2)
                partner = np.empty(len(f_cols), dtype=np.intp)
                partner[pairs[:, 0]], partner[pairs[:, 1]] = pairs[:, 1], pairs[:, 0]
                perms = np.where(flips[:, idx], y_fin[partner], y_fin)
            else:
                ord_k = np.argsort(u_draws[:, idx], axis=1)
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


BALANCED_ACCURACY_COLS = (
    "bal_acc_pct",
    "bal_acc_ci95_lo",
    "bal_acc_ci95_hi",
    "sens_pct",
    "spec_pct",
)


def summarize_binary_cutoff_accuracy(
    y: np.ndarray,
    scores: np.ndarray,
    *,
    groups: np.ndarray | None,
    n_bootstrap: int,
    seed: int = 0,
) -> dict[str, float]:
    """Fixed-0.5-cutoff sensitivity, specificity, balanced accuracy, and bootstrap 95% CI."""
    y_a, s_a = np.asarray(y, int), np.asarray(scores, float)
    ok = np.isfinite(s_a) & np.isin(y_a, [0, 1])
    y_ok, pred = y_a[ok], s_a[ok] >= 0.5
    pos, neg = y_ok == 1, y_ok == 0
    sens = 100.0 * int(np.sum(pred[pos])) / int(np.sum(pos))
    spec = 100.0 * int(np.sum(~pred[neg])) / int(np.sum(neg))
    lo = hi = float("nan")
    if n_bootstrap > 0:
        uids = np.arange(len(y_ok)) if groups is None else np.asarray(groups)[ok]
        _, inv = np.unique(uids, return_inverse=True)
        nu = int(inv.max()) + 1
        u = np.column_stack(
            [np.bincount(inv, w.astype(np.int64), nu) for w in (pos, neg, pos & pred, neg & ~pred)]
        ).astype(np.int64)
        rng = np.random.default_rng(seed)
        m = np.array(
            [np.bincount(rng.integers(0, nu, size=nu), minlength=nu) for _ in range(n_bootstrap)]
        )
        cnt = m @ u
        v = (cnt[:, 0] > 0) & (cnt[:, 1] > 0)
        boot = 50.0 * (cnt[v, 2] / cnt[v, 0] + cnt[v, 3] / cnt[v, 1])
        lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    return dict(zip(BALANCED_ACCURACY_COLS, (0.5 * (sens + spec), lo, hi, sens, spec), strict=True))


def summarize_chance(
    matrices_by_scope: Mapping[str, tuple[xr.DataArray, pd.DataFrame]],
    *,
    coverage_fraction: float,
    n_shuffles: int,
    ba_n_bootstrap: int,
    require_balanced_labels: bool,
    seed: int = 0,
    matched_flips: tuple[Mapping[str, int], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Highest AUC, synchronized chance ceiling, best-row counts, and cutoff BA over 1+ scopes."""
    datasets: list[xr.DataArray] = []
    n_kept_total = 0
    best_scope, hi = "", -np.inf
    for sc, (scores, meta) in matrices_by_scope.items():
        kept = meta["coverage_frac"].to_numpy(float) >= float(coverage_fraction)
        meta_k, data = meta.loc[kept].reset_index(drop=True), scores.isel(analysis=kept)
        if MATCH_PAIR_COL in data.coords:
            data = data.where(data.coords[MATCH_PAIR_COL] != -1)
            fin = np.isfinite(data.to_numpy())
            data = data.isel(child=np.any(fin.all(-1) if fin.ndim == 3 else fin, axis=0))
        obs = _matrix_aucs(data.to_numpy(), np.asarray(data.coords["y"], dtype=np.int8))
        idx = int(np.nanargmax(obs))
        sc_hi = float(obs[idx])
        datasets.append(data)
        n_kept_total += len(meta_k)
        if sc_hi > hi:
            best_scope, b_data, b_meta, b_idx, hi = sc, data, meta_k, idx, sc_hi

    has_pair = MATCH_PAIR_COL in b_data.coords
    if matched_flips is None and has_pair and require_balanced_labels and n_shuffles > 0:
        matched_flips = draw_matched_flips(datasets, n_shuffles=n_shuffles, seed=seed)
    null_hi = _synchronized_null_max(
        datasets, n_shuffles=n_shuffles, seed=seed, matched_flips=matched_flips
    )
    if len(null_hi) == 0:
        p95, p_val, above = float("nan"), float("nan"), False
    else:
        p95 = float(np.percentile(null_hi, 95, method="higher"))
        p_val = float((int(np.sum(null_hi >= hi)) + 1) / (len(null_hi) + 1))
        above = bool(hi > p95)

    best = b_meta.iloc[b_idx]
    b_row = b_data.to_numpy()[b_idx]
    fin = np.isfinite(b_row) if b_row.ndim == 1 else np.all(np.isfinite(b_row), axis=-1)
    y_all = np.asarray(b_data.coords["y"], int)
    y_best = y_all[fin]
    if b_data.ndim == 3:
        cc = [int(np.sum(y_best == c)) for c in range(int(b_data.sizes["class"]))]
        n_pos, n_neg, cnt_lbl = cc[1], cc[0], "/".join(map(str, cc))
        cutoff = dict.fromkeys(BALANCED_ACCURACY_COLS, float("nan"))
    else:
        n_pos, n_neg = int(np.sum(y_best == 1)), int(np.sum(y_best == 0))
        cnt_lbl = f"{n_pos}/{n_neg}"
        mp = np.asarray(b_data.coords[MATCH_PAIR_COL]) if has_pair else None
        groups = (mp[b_idx] if mp.ndim == 2 else mp) if mp is not None else None
        cutoff = summarize_binary_cutoff_accuracy(
            y_all, b_row, groups=groups, n_bootstrap=ba_n_bootstrap, seed=seed
        )

    out: dict[str, Any] = {
        "cohort": str(best["cohort"]),
        "target": str(best["target"]),
        "scope": str(best["scope"]) if len(matrices_by_scope) == 1 else "best",
        "kind": str(best["kind"]),
        "matched": bool(best["matched"]),
    }
    if len(matrices_by_scope) == 1:
        out["n_analyses_kept"] = len(b_meta)
    else:
        out |= {
            "best_scope": best_scope,
            "n_analyses_best_scope": len(b_meta),
            "n_analyses_kept_total": n_kept_total,
        }
    return (
        out
        | {
            "highest_auc": hi,
            "chance_p95": p95,
            "p_highest": p_val,
            "above_chance": above,
            "n_children_best": len(y_best),
            "n_pos_best": n_pos,
            "n_neg_best": n_neg,
            "counts_label": cnt_lbl,
            "best_analysis": analysis_key(best),
        }
        | cutoff
    )
