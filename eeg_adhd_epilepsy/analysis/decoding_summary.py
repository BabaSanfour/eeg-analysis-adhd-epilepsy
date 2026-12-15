"""Child-level decoding summaries, chance bands, and five-part out-of-fold scores."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from coco_pipe.decoding import safe_group_n_splits
from coco_pipe.utils import permute_labels_within_strata, resolve_n_jobs, run_task_batch
from sklearn.model_selection import StratifiedGroupKFold

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL
from eeg_adhd_epilepsy.analysis.utils.ensemble import ranked_auc
from eeg_adhd_epilepsy.io.decoding_tables import read_table, write_table

__all__ = [
    "ANALYSIS_KEY_COLS",
    "DEFAULT_COVERAGE_FRACTION",
    "DEFAULT_N_BOOTSTRAP",
    "DEFAULT_N_PARTS",
    "DEFAULT_N_REPEATS",
    "DEFAULT_N_SHUFFLES",
    "analysis_key",
    "chance_band_for_highest_auc",
    "classify_guessing_position",
    "drop_incomplete_pairs",
    "five_part_fair_score",
    "guessing_bounds_auc",
    "highest_score_over_analyses",
    "summarize_histogram_group",
    "summarize_score_matrix",
]

DEFAULT_COVERAGE_FRACTION = 0.80
DEFAULT_N_SHUFFLES = 1000
DEFAULT_N_PARTS = 5
DEFAULT_N_REPEATS = 200
DEFAULT_N_BOOTSTRAP = 200
ANALYSIS_KEY_COLS = (
    "variant",
    "representation",
    "analysis_mode",
    "unit_name",
    "selection_mode",
    "reduction_mode",
    "model",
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


def drop_incomplete_pairs(scores: xr.DataArray) -> xr.DataArray:
    """Drop unbalanced matched pairs and mask half-missing pairs to NaN per analysis row."""
    y = np.asarray(scores.coords["y"], dtype=int)
    pairs = np.asarray(scores.coords[MATCH_PAIR_COL])
    df = pd.DataFrame({"pair": pairs, "pos": y == 1, "neg": y == 0, "ok": np.isin(y, [0, 1])})
    st = df.groupby("pair", sort=False).agg(
        ok=("ok", "all"), pos=("pos", "sum"), neg=("neg", "sum")
    )
    valid = st.index[st["ok"] & (st["pos"] > 0) & (st["pos"] == st["neg"])]
    kept = scores.isel(child=df["pair"].isin(valid).to_numpy())
    if kept.sizes["child"] == 0:
        return kept
    _, inv = np.unique(np.asarray(kept.coords[MATCH_PAIR_COL]), return_inverse=True)
    arr = np.atleast_2d(kept.to_numpy().astype(np.float64, copy=False))
    bad = np.zeros((int(inv.max()) + 1, arr.shape[0]), dtype=np.int32)
    np.add.at(bad, inv, (~np.isfinite(arr)).T)
    masked = np.where(bad[inv].T > 0, np.nan, arr)
    return kept.copy(data=masked[0] if kept.ndim == 1 else masked)


def highest_score_over_analyses(
    summary_df: pd.DataFrame,
    *,
    cohort: str,
    target: str,
    matched: bool,
    scope: str,
    kind: str,
    coverage_fraction: float = DEFAULT_COVERAGE_FRACTION,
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
    thr = coverage_fraction * float(sub["n_children"].max())
    kept = sub.loc[sub["n_children"] >= thr].dropna(subset=["child_auc"])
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
    scores: xr.DataArray, *, n_shuffles: int = DEFAULT_N_SHUFFLES, seed: int = 0
) -> dict[str, Any]:
    """Highest observed AUC, 95th-percentile chance ceiling, and permutation p-value."""
    has_pair = MATCH_PAIR_COL in scores.coords
    data = drop_incomplete_pairs(scores) if has_pair else scores
    y = np.asarray(data.coords["y"], dtype=np.int8)
    strata = np.asarray(data.coords[MATCH_PAIR_COL]) if has_pair else np.zeros(len(y), np.int8)
    rng = np.random.default_rng(seed)
    perms = [permute_labels_within_strata(y, strata, random_state=rng) for _ in range(n_shuffles)]
    aucs = ranked_auc(data.to_numpy(), np.vstack([y, *perms]))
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
    oof = np.full(len(y), np.nan, dtype=np.float64)
    for tr, te in cv.split(np.zeros(len(y)), y, groups):
        oof[te] = arr[int(np.nanargmax(ranked_auc(arr[:, tr], y[tr]))), te]
    return float(ranked_auc(oof, y))


def five_part_fair_score(
    scores: xr.DataArray,
    *,
    n_parts: int = DEFAULT_N_PARTS,
    n_repeats: int = DEFAULT_N_REPEATS,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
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
        draw = rng.integers(0, len(g_idx), size=len(g_idx))
        idx = np.concatenate([g_idx[p] for p in draw])
        if len(np.unique(y[idx])) >= 2 and len(np.unique(groups[idx])) >= 2:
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


def summarize_score_matrix(task: Mapping[str, Any]) -> dict[str, Any]:
    """Highest AUC, chance band, best-row finite counts, and five-part fair score."""
    scores, meta = read_table("score_matrix", Path(task["npz_path"]))
    cov = float(task.get("coverage_fraction", DEFAULT_COVERAGE_FRACTION))
    kept = meta["coverage_frac"].to_numpy(dtype=float) >= cov
    meta_k, scores_k = meta.loc[kept].reset_index(drop=True), scores.isel(analysis=kept)
    if meta_k.empty:
        raise ValueError(f"No analyses meet coverage >= {cov} in {task['npz_path']}.")
    matched = MATCH_PAIR_COL in scores_k.coords
    data = drop_incomplete_pairs(scores_k) if matched else scores_k
    seed = int(task.get("seed", 0))
    n_shuf = int(task.get("n_shuffles", DEFAULT_N_SHUFFLES))
    chance = chance_band_for_highest_auc(data, n_shuffles=n_shuf, seed=seed)
    fair = five_part_fair_score(
        data,
        n_parts=int(task.get("n_parts", DEFAULT_N_PARTS)),
        n_repeats=int(task.get("n_repeats", DEFAULT_N_REPEATS)),
        n_bootstrap=int(task.get("n_bootstrap", DEFAULT_N_BOOTSTRAP)),
        seed=seed,
    )
    b_i = chance["best_index"]
    best = meta_k.iloc[b_i]
    y_b = np.asarray(data.coords["y"], dtype=int)[np.isfinite(data.to_numpy()[b_i])]
    n_pos, n_neg = int(np.sum(y_b == 1)), int(np.sum(y_b == 0))
    return {
        "cohort": str(best["cohort"]),
        "target": str(best["target"]),
        "matched": matched,
        "scope": str(best["scope"]),
        "kind": str(best["kind"]),
        "n_analyses_total": int(len(meta)),
        "n_analyses_kept": int(len(meta_k)),
        "n_children_best": n_pos + n_neg,
        "n_pos_best": n_pos,
        "n_neg_best": n_neg,
        "highest_auc": chance["highest_auc"],
        "chance_p95": chance["chance_p95"],
        "p_highest": chance["p_value"],
        "above_chance": chance["above_chance"],
        "best_analysis": analysis_key(best),
        **fair,
    }


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point for cluster sharded chance-band and fair-score computation."""
    p = argparse.ArgumentParser(
        description="Compute chance bands and fair scores on score matrices."
    )
    p.add_argument("--matrix-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--n-shuffles", type=int, default=DEFAULT_N_SHUFFLES)
    p.add_argument("--n-repeats", type=int, default=DEFAULT_N_REPEATS)
    p.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    p.add_argument("--coverage-fraction", type=float, default=DEFAULT_COVERAGE_FRACTION)
    args = p.parse_args(argv)
    base = {
        "n_shuffles": args.n_shuffles,
        "n_repeats": args.n_repeats,
        "n_bootstrap": args.n_bootstrap,
        "coverage_fraction": args.coverage_fraction,
    }
    paths = sorted(args.matrix_dir.glob("*.npz"))
    tasks = [
        {**base, "npz_path": path, "seed": idx}
        for idx, path in enumerate(paths)
        if idx % args.n_shards == args.shard_idx
    ]
    rows = run_task_batch(tasks, summarize_score_matrix, max_workers=resolve_n_jobs(args.n_jobs))
    out = args.output_dir / f"chance_summary_shard_{args.shard_idx}.parquet"
    return write_table("chance_summary", pd.DataFrame(rows), out)


if __name__ == "__main__":
    main()
