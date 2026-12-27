"""Statistical helpers for decoding AUCs, chance ceilings, and cutoff accuracy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import rankdata

__all__ = [
    "ANALYSIS_KEY_COLS",
    "BALANCED_ACCURACY_COLS",
    "DEFAULT_SHUFFLE_SEED",
    "MATCH_PAIR_COL",
    "analysis_key",
    "chance_bounds_auc",
    "classify_chance_position",
    "draw_matched_flips",
    "drop_incomplete_pairs",
    "eval_log_interp_bounds",
    "ranked_auc",
    "summarize_binary_cutoff_accuracy",
    "summarize_chance",
]

DEFAULT_SHUFFLE_SEED = 0
MATCH_PAIR_COL = "match_pair"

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


def ranked_auc(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Tie-averaged Mann-Whitney ROC-AUC for 1D/2D score rows and 1D/2D binary label vectors."""
    arr, lab = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    ranks = rankdata(np.atleast_2d(arr), axis=-1, nan_policy="omit")
    y_t = np.atleast_2d(lab).T
    finite = np.isfinite(ranks)
    n1, n0 = finite @ y_t, finite @ (1.0 - y_t)
    denom = n1 * n0
    out = np.where(
        denom > 0,
        (np.where(finite, ranks, 0.0) @ y_t - n1 * (n1 + 1.0) / 2.0) / np.maximum(denom, 1.0),
        np.nan,
    )
    if arr.ndim == 1:
        out = out[0]
    return out[..., 0] if lab.ndim == 1 else out


def _row_buckets(
    arr: np.ndarray, pair_keys: np.ndarray | None = None
) -> list[tuple[list[int], np.ndarray]]:
    """Group analysis rows sharing the exact finite-child mask (and pair keys when given)."""
    fin = np.all(np.isfinite(arr), axis=-1) if arr.ndim == 3 else np.isfinite(arr)
    buckets: dict[Any, list[int]] = {}
    for r in range(arr.shape[0]):
        key = (
            (fin[r].tobytes(), pair_keys[r].tobytes())
            if pair_keys is not None
            else fin[r].tobytes()
        )
        buckets.setdefault(key, []).append(r)
    return [(row_ids, np.flatnonzero(fin[row_ids[0]])) for row_ids in buckets.values()]


def drop_incomplete_pairs(
    scores: xr.DataArray,
    *,
    require_balanced_labels: bool,
    max_dropped_pairs: int | None = None,
) -> xr.DataArray:
    """Mask incomplete matched pairs per analysis row and drop all-NaN columns.

    Counts incomplete pairs per row (a missing-key single child counts as one incomplete pair),
    checks the max across rows against ``max_dropped_pairs``, and stores it in
    ``attrs["max_incomplete_pairs_per_row"]``.
    """
    y = np.asarray(scores.coords["y"], dtype=int)
    is_3d = scores.ndim == 3
    arr = scores.to_numpy().astype(np.float64, copy=True)
    n_rows, n_ch = arr.shape[:2]
    mp_raw = np.asarray(scores.coords[MATCH_PAIR_COL])
    mp_2d = mp_raw if mp_raw.ndim == 2 else np.broadcast_to(mp_raw, (n_rows, n_ch))
    balanced = bool(require_balanced_labels)
    drop_mask = np.zeros((n_rows, n_ch), dtype=bool)

    max_row_dropped = 0
    for row_ids, f_cols in _row_buckets(arr, mp_2d):
        if len(f_cols) == 0:
            continue
        p_vals, y_vals = mp_2d[row_ids[0], f_cols], y[f_cols]
        missing = p_vals == -1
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
    out = scores.copy(data=arr).isel(child=keep_col)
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


def draw_matched_flips(
    datasets: Sequence[xr.DataArray], *, n_shuffles: int, seed: int = DEFAULT_SHUFFLE_SEED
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
    matched: bool,
    n_shuffles: int,
    seed: int,
    matched_flips: tuple[Mapping[str, int], np.ndarray] | None = None,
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
            b_list = []
            for row_ids, f_cols in _row_buckets(arr, mp_2d):
                if len(f_cols) < 2 or len(np.unique(y[f_cols])) < 2:
                    continue
                p_keys = [str(v) for v in mp_2d[row_ids[0], f_cols]]
                union_p.update(p_keys)
                b_list.append((row_ids, f_cols, p_keys))
            prepared.append((arr, y, b_list))
        if matched_flips is None:
            key_i = {k: i for i, k in enumerate(sorted(union_p))}
            flips = rng.integers(0, 2, size=(n_shuffles, len(key_i)), dtype=np.int8)
        else:
            key_i, flips = matched_flips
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
        cids = [str(v) for v in data.coords["child_id"].values]
        union_c.update(cids)
        b_list_u = [
            (row_ids, f_cols)
            for row_ids, f_cols in _row_buckets(arr)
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


def summarize_binary_cutoff_accuracy(
    y: np.ndarray,
    scores: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    seed: int = DEFAULT_SHUFFLE_SEED,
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


def summarize_chance(
    matrices_by_scope: Mapping[str, tuple[xr.DataArray, pd.DataFrame]],
    *,
    required_scopes: Sequence[str],
    coverage_fraction: float,
    n_shuffles: int,
    ba_n_bootstrap: int,
    seed: int = DEFAULT_SHUFFLE_SEED,
    max_dropped_rows: int,
    max_dropped_pairs: int | None,
    require_balanced_labels: bool,
    search_variant: str = "all",
    matched_flips: tuple[Mapping[str, int], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Highest AUC, synchronized chance ceiling, best-row counts, and cutoff BA over 1+ scopes."""
    per_scope: dict[str, tuple[xr.DataArray, pd.DataFrame, int, float, int, int, int]] = {}
    ids_seen: set[tuple[str, str, str, bool, bool]] = set()
    for sc in required_scopes:
        scores, meta = matrices_by_scope[sc]
        kept = meta["coverage_frac"].to_numpy(float) >= float(coverage_fraction)
        meta_k, scores_k = meta.loc[kept].reset_index(drop=True), scores.isel(analysis=kept)
        for kcol in ("cohort", "target", "scope", "kind", "matched"):
            if int(meta_k[kcol].nunique()) != 1:
                raise ValueError(f"Expected unique {kcol!r} in scope {sc!r}.")
        vals_arr = scores_k.to_numpy()
        has_fin = np.any(np.isfinite(vals_arr), axis=tuple(range(1, vals_arr.ndim)))
        n_drop, max_drop = int((~has_fin).sum()), int(max_dropped_rows)
        if n_drop > max_drop:
            raise ValueError(f"scope {sc!r}: {n_drop} non-finite analysis row(s) (max {max_drop}).")
        if n_drop:
            meta_k = meta_k.loc[has_fin].reset_index(drop=True)
            scores_k = scores_k.isel(analysis=has_fin)
        has_pair = MATCH_PAIR_COL in scores_k.coords
        is_mat = bool(meta_k["matched"].iloc[0])
        if has_pair:
            data = drop_incomplete_pairs(
                scores_k,
                require_balanced_labels=require_balanced_labels,
                max_dropped_pairs=None if max_dropped_pairs is None else int(max_dropped_pairs),
            )
            max_incomplete = int(data.attrs["max_incomplete_pairs_per_row"])
        else:
            data, max_incomplete = scores_k, 0
        ids_seen.add(
            (*(str(meta_k[c].iloc[0]) for c in ("cohort", "target", "kind")), is_mat, has_pair)
        )
        obs = _matrix_aucs(data.to_numpy(), np.asarray(data.coords["y"], dtype=np.int8))
        best_i = int(np.nanargmax(obs))
        per_scope[sc] = (
            data,
            meta_k,
            best_i,
            float(obs[best_i]),
            len(meta),
            n_drop,
            max_incomplete,
        )

    if len(ids_seen) != 1:
        raise ValueError(f"Cross-scope matrices disagree on identity: {ids_seen}.")
    cohort, target, kind, matched, has_pair = next(iter(ids_seen))
    best_scope = max(required_scopes, key=lambda sc: per_scope[sc][3])
    b_data, b_meta, b_idx, hi, n_total, n_drop, max_inc = per_scope[best_scope]

    null_hi = _synchronized_null_max(
        [per_scope[sc][0] for sc in required_scopes],
        matched=has_pair and require_balanced_labels,
        n_shuffles=n_shuffles,
        seed=seed,
        matched_flips=matched_flips,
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

    scopes_str = ",".join(str(s) for s in required_scopes)
    if len(required_scopes) == 1:
        out: dict[str, Any] = {
            "cohort": cohort,
            "target": target,
            "scope": str(best["scope"]),
            "scopes_searched": scopes_str,
            "kind": kind,
            "matched": matched,
            "search_variant": str(search_variant),
            "n_analyses_total": n_total,
            "n_analyses_kept": len(b_meta),
            "n_dropped_rows": n_drop,
            "max_incomplete_pairs_per_row": max_inc,
        }
    else:
        out = {
            "cohort": cohort,
            "target": target,
            "scope": "best",
            "best_scope": best_scope,
            "scopes_searched": scopes_str,
            "kind": kind,
            "matched": matched,
            "search_variant": str(search_variant),
            "n_analyses_best_scope": len(b_meta),
            "n_analyses_kept_total": sum(len(per_scope[sc][1]) for sc in required_scopes),
        }
    out |= {"highest_auc": hi, "chance_p95": p95, "p_highest": p_val, "above_chance": above}
    out |= {
        "variant": str(best["variant"]),
        "n_children_best": len(y_best),
        "n_pos_best": n_pos,
        "n_neg_best": n_neg,
        "counts_label": cnt_lbl,
        "best_analysis": analysis_key(best),
    }
    return out | cutoff
