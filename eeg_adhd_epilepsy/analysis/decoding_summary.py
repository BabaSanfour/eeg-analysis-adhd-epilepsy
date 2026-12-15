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
from eeg_adhd_epilepsy.io.decoding_tables import read_score_matrix, write_chance_summary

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

DEFAULT_COVERAGE_FRACTION: float = 0.80
DEFAULT_N_SHUFFLES: int = 1000
DEFAULT_N_PARTS: int = 5
DEFAULT_N_REPEATS: int = 200
DEFAULT_N_BOOTSTRAP: int = 200

ANALYSIS_KEY_COLS: tuple[str, ...] = (
    "variant",
    "representation",
    "analysis_mode",
    "unit_name",
    "selection_mode",
    "reduction_mode",
    "model",
)


def analysis_key(row: Mapping[str, Any] | pd.Series) -> str:
    """Build the canonical pipe-delimited analysis identifier for a summary row."""
    return "|".join(
        str(row[col]) if (col in row and pd.notna(row[col])) else "" for col in ANALYSIS_KEY_COLS
    )


def guessing_bounds_auc(n_children: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Return 95% analytical guessing bounds for equal-group AUC at total size ``n_children``."""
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
    frame = pd.DataFrame({"pair": pairs, "pos": y == 1, "neg": y == 0, "ok": np.isin(y, [0, 1])})
    stats = frame.groupby("pair", sort=False).agg(
        ok=("ok", "all"), pos=("pos", "sum"), neg=("neg", "sum")
    )
    valid = stats.index[stats["ok"] & (stats["pos"] > 0) & (stats["pos"] == stats["neg"])]
    kept = scores.isel(child=frame["pair"].isin(valid).to_numpy())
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
    """Return highest per-child AUC over analyses covering at least ``coverage_fraction``."""
    if summary_df.empty:
        return None
    sub = summary_df.loc[
        (summary_df["cohort"] == cohort)
        & (summary_df["target"] == target)
        & (summary_df["matched"].astype(bool) == bool(matched))
        & (summary_df["scope"] == scope)
        & (summary_df["kind"] == kind)
    ]
    if sub.empty:
        return None
    obs_col = "n_obs" if "n_obs" in sub.columns else "n_children"
    kept = sub.loc[sub[obs_col] >= coverage_fraction * float(sub[obs_col].max())].dropna(
        subset=["child_auc"]
    )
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
    scores: xr.DataArray,
    *,
    n_shuffles: int = DEFAULT_N_SHUFFLES,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute highest observed AUC, 95th-percentile chance ceiling, and permutation p-value."""
    data = drop_incomplete_pairs(scores) if MATCH_PAIR_COL in scores.coords else scores
    y = np.asarray(data.coords["y"], dtype=np.int8)
    strata = (
        np.asarray(data.coords[MATCH_PAIR_COL])
        if MATCH_PAIR_COL in data.coords
        else np.zeros(len(y), dtype=np.int8)
    )
    rng = np.random.default_rng(seed)
    labels_all = np.vstack(
        [y] + [permute_labels_within_strata(y, strata, random_state=rng) for _ in range(n_shuffles)]
    )
    aucs = ranked_auc(data.to_numpy(), labels_all)
    obs_aucs = aucs[:, 0]
    best_index = int(np.nanargmax(obs_aucs))
    highest_auc = float(obs_aucs[best_index])
    if n_shuffles <= 0:
        return {
            "highest_auc": highest_auc,
            "best_index": best_index,
            "chance_p95": float("nan"),
            "p_value": float("nan"),
            "above_chance": False,
            "null_highest": np.array([], dtype=np.float64),
        }
    null_highest = np.nanmax(aucs[:, 1:], axis=0)
    chance_p95 = float(np.percentile(null_highest, 95, method="higher"))
    p_value = float((int(np.sum(null_highest >= highest_auc)) + 1) / (n_shuffles + 1))
    return {
        "highest_auc": highest_auc,
        "best_index": best_index,
        "chance_p95": chance_p95,
        "p_value": p_value,
        "above_chance": bool(highest_auc > chance_p95),
        "null_highest": null_highest,
    }


def _oof_selection_auc(
    arr: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_parts: int,
    seed: int,
) -> float:
    n_splits = safe_group_n_splits(y, groups, requested=n_parts, stratified=True)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan, dtype=np.float64)
    for train_idx, test_idx in splitter.split(np.zeros(len(y)), y, groups):
        best_row = int(np.nanargmax(ranked_auc(arr[:, train_idx], y[train_idx])))
        oof[test_idx] = arr[best_row, test_idx]
    return float(ranked_auc(oof, y))


def five_part_fair_score(
    scores: xr.DataArray,
    *,
    n_parts: int = DEFAULT_N_PARTS,
    n_repeats: int = DEFAULT_N_REPEATS,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 0,
) -> dict[str, float]:
    """Compute k-part out-of-fold selection AUC and unit-level bootstrap 95% CI."""
    data = drop_incomplete_pairs(scores) if MATCH_PAIR_COL in scores.coords else scores
    arr = data.to_numpy()
    y = np.asarray(data.coords["y"], dtype=np.int8)
    groups = (
        np.asarray(data.coords[MATCH_PAIR_COL])
        if MATCH_PAIR_COL in data.coords
        else np.arange(len(y))
    )
    rng = np.random.default_rng(seed)

    repeat_aucs = np.array(
        [
            _oof_selection_auc(arr, y, groups, n_parts, int(rng.integers(0, 2**31)))
            for _ in range(n_repeats)
        ],
        dtype=np.float64,
    )
    group_indices = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    boot_aucs = np.full(n_bootstrap, np.nan, dtype=np.float64)
    for b in range(n_bootstrap):
        picks = rng.integers(0, len(group_indices), size=len(group_indices))
        idx = np.concatenate([group_indices[p] for p in picks])
        if len(np.unique(y[idx])) < 2 or len(np.unique(groups[idx])) < 2:
            continue
        boot_aucs[b] = _oof_selection_auc(
            arr[:, idx], y[idx], groups[idx], n_parts, int(rng.integers(0, 2**31))
        )

    valid_boot = boot_aucs[np.isfinite(boot_aucs)]
    return {
        "fair_auc": float(np.nanmean(repeat_aucs)),
        "fair_ci95_low": float(np.percentile(valid_boot, 2.5)) if len(valid_boot) else float("nan"),
        "fair_ci95_high": (
            float(np.percentile(valid_boot, 97.5)) if len(valid_boot) else float("nan")
        ),
    }


def summarize_histogram_group(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    non_adhd_quantile: float = 0.80,
) -> dict[str, float | int]:
    """Compute per-child histogram AUC, non-ADHD quantile threshold, and ADHD flag share."""
    y = np.asarray(labels, dtype=int)
    sc = np.asarray(scores, dtype=float)
    ok = np.isfinite(sc) & np.isin(y, [0, 1])
    s_neg, s_pos = sc[ok & (y == 0)], sc[ok & (y == 1)]
    threshold = float(np.quantile(s_neg, non_adhd_quantile, method="higher"))
    return {
        "n_adhd": int(len(s_pos)),
        "n_non_adhd": int(len(s_neg)),
        "auc": float(ranked_auc(sc[ok], y[ok])),
        "threshold_at_80_non_adhd": threshold,
        "actual_non_adhd_cleared_pct": 100.0 * float(np.mean(s_neg <= threshold)),
        "pct_adhd_flagged": 100.0 * float(np.mean(s_pos > threshold)),
    }


def summarize_score_matrix(task: Mapping[str, Any]) -> dict[str, Any]:
    """Compute highest AUC, chance band, best-row finite counts, and five-part fair score."""
    scores, meta = read_score_matrix(Path(task["npz_path"]), Path(task["meta_path"]))
    cov = float(task.get("coverage_fraction", DEFAULT_COVERAGE_FRACTION))
    kept_mask = meta["coverage_frac"].to_numpy(dtype=float) >= cov
    meta_kept = meta.loc[kept_mask].reset_index(drop=True)
    scores_kept = scores.isel(analysis=kept_mask)
    if meta_kept.empty:
        raise ValueError(f"No analyses meet coverage >= {cov} in {task['npz_path']}.")

    matched = MATCH_PAIR_COL in scores_kept.coords
    data = drop_incomplete_pairs(scores_kept) if matched else scores_kept
    seed = int(task.get("seed", 0))
    chance = chance_band_for_highest_auc(
        data, n_shuffles=int(task.get("n_shuffles", DEFAULT_N_SHUFFLES)), seed=seed
    )
    fair = five_part_fair_score(
        data,
        n_parts=int(task.get("n_parts", DEFAULT_N_PARTS)),
        n_repeats=int(task.get("n_repeats", DEFAULT_N_REPEATS)),
        n_bootstrap=int(task.get("n_bootstrap", DEFAULT_N_BOOTSTRAP)),
        seed=seed,
    )
    best_idx = chance["best_index"]
    best = meta_kept.iloc[best_idx]
    best_finite = np.isfinite(data.to_numpy()[best_idx])
    y_best = np.asarray(data.coords["y"], dtype=int)[best_finite]
    n_pos, n_neg = int(np.sum(y_best == 1)), int(np.sum(y_best == 0))
    return {
        "cohort": str(best["cohort"]),
        "target": str(best["target"]),
        "matched": matched,
        "scope": str(best["scope"]),
        "kind": str(best["kind"]),
        "n_analyses_total": int(len(meta)),
        "n_analyses_kept": int(len(meta_kept)),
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
    parser = argparse.ArgumentParser(
        description="Compute chance bands and five-part fair scores on saved child-score matrices."
    )
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--n-shuffles", type=int, default=DEFAULT_N_SHUFFLES)
    parser.add_argument("--n-repeats", type=int, default=DEFAULT_N_REPEATS)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    parser.add_argument("--coverage-fraction", type=float, default=DEFAULT_COVERAGE_FRACTION)
    args = parser.parse_args(argv)

    tasks = [
        {
            "npz_path": path,
            "meta_path": path.with_name(f"{path.stem}_meta.parquet"),
            "n_shuffles": args.n_shuffles,
            "n_repeats": args.n_repeats,
            "n_bootstrap": args.n_bootstrap,
            "coverage_fraction": args.coverage_fraction,
            "seed": idx,
        }
        for idx, path in enumerate(sorted(args.matrix_dir.glob("*.npz")))
        if idx % args.n_shards == args.shard_idx
    ]
    rows = run_task_batch(tasks, summarize_score_matrix, max_workers=resolve_n_jobs(args.n_jobs))
    return write_chance_summary(
        pd.DataFrame(rows), args.output_dir / f"chance_summary_shard_{args.shard_idx}.parquet"
    )


if __name__ == "__main__":
    main()
