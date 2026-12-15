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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL
from eeg_adhd_epilepsy.analysis.utils.ensemble import ranked_auc

__all__ = [
    "DEFAULT_COVERAGE_FRACTION",
    "DEFAULT_N_PARTS",
    "DEFAULT_N_SHUFFLES",
    "chance_band_for_highest_auc",
    "drop_incomplete_pairs",
    "five_part_fair_score",
    "guessing_bounds_auc",
    "highest_score_over_analyses",
    "summarize_score_matrix",
]

DEFAULT_COVERAGE_FRACTION: float = 0.80
DEFAULT_N_SHUFFLES: int = 1000
DEFAULT_N_PARTS: int = 5

_ANALYSIS_KEY_COLS: tuple[str, ...] = (
    "variant",
    "representation",
    "analysis_mode",
    "unit_name",
    "selection_mode",
    "reduction_mode",
    "model",
)


def guessing_bounds_auc(n_children: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Return 95% analytical guessing bounds for equal-group AUC at total size ``n_children``."""
    n = np.asarray(n_children, dtype=float)
    half = 1.96 * np.sqrt((n + 1.0) / (3.0 * n * n))
    return 0.5 - half, 0.5 + half


def drop_incomplete_pairs(
    scores: xr.DataArray,
    *,
    require_finite: bool = False,
) -> xr.DataArray:
    """Drop whole matched pairs with unequal class counts (or non-finite scores if requested)."""
    y = np.asarray(scores.coords["y"], dtype=int)
    pairs = np.asarray(scores.coords[MATCH_PAIR_COL])
    ok = np.isin(y, [0, 1])
    if require_finite:
        arr = scores.to_numpy()
        ok = ok & (np.all(np.isfinite(arr), axis=0) if scores.ndim == 2 else np.isfinite(arr))
    frame = pd.DataFrame({"pair": pairs, "pos": y == 1, "neg": y == 0, "ok": ok})
    stats = frame.groupby("pair", sort=False).agg(
        ok=("ok", "all"), pos=("pos", "sum"), neg=("neg", "sum")
    )
    valid = stats.index[stats["ok"] & (stats["pos"] > 0) & (stats["pos"] == stats["neg"])]
    return scores.isel(child=frame["pair"].isin(valid).to_numpy())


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
    parts = [
        str(best[col]) if (col in best.index and pd.notna(best[col])) else ""
        for col in _ANALYSIS_KEY_COLS
    ]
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
        "highest_analysis": "|".join(parts),
    }


def chance_band_for_highest_auc(
    scores: xr.DataArray,
    *,
    n_shuffles: int = DEFAULT_N_SHUFFLES,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute highest observed AUC, 95th-percentile chance ceiling, and permutation p-value.

    Permutes diagnoses within matched pairs when ``match_pair`` is present on ``scores``
    (or across all children otherwise) via ``coco_pipe.utils.permute_labels_within_strata``,
    and evaluates all shuffles at once with ``ensemble.ranked_auc``.
    """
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
    null_highest = np.nanmax(aucs[:, 1:], axis=0)
    chance_p95 = float(np.percentile(null_highest, 95, method="higher"))
    p_value = float((int(np.sum(null_highest >= highest_auc)) + 1) / (n_shuffles + 1))
    return {
        "highest_auc": highest_auc,
        "best_index": best_index,
        "chance_median": float(np.median(null_highest)),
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
    valid = np.isfinite(oof)
    if len(np.unique(y[valid])) < 2:
        return float("nan")
    return float(roc_auc_score(y[valid], oof[valid]))


def five_part_fair_score(
    scores: xr.DataArray,
    *,
    n_parts: int = DEFAULT_N_PARTS,
    n_repeats: int = 200,
    n_bootstrap: int = 200,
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
    uniq_groups = np.unique(groups)
    group_indices = [np.flatnonzero(groups == g) for g in uniq_groups]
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
        "fair_ci95_high": float(np.percentile(valid_boot, 97.5))
        if len(valid_boot)
        else float("nan"),
        "fair_split_sd": float(np.nanstd(repeat_aucs)),
    }


def summarize_score_matrix(task: Mapping[str, Any]) -> dict[str, Any]:
    """Compute highest AUC, chance band, and five-part fair score for one saved score matrix."""
    from eeg_adhd_epilepsy.io.decoding_tables import read_score_matrix

    scores, meta = read_score_matrix(Path(task["npz_path"]), Path(task["meta_path"]))
    cov = float(task.get("coverage_fraction", DEFAULT_COVERAGE_FRACTION))
    kept_mask = meta["coverage_frac"].to_numpy(dtype=float) >= cov
    meta_kept = meta.loc[kept_mask].reset_index(drop=True)
    scores_kept = scores.isel(analysis=kept_mask)
    if meta_kept.empty:
        raise ValueError(f"No analyses meet coverage >= {cov} in {task['npz_path']}.")

    seed = int(task.get("seed", 0))
    chance = chance_band_for_highest_auc(
        scores_kept, n_shuffles=int(task.get("n_shuffles", DEFAULT_N_SHUFFLES)), seed=seed
    )
    fair = five_part_fair_score(
        scores_kept,
        n_parts=int(task.get("n_parts", DEFAULT_N_PARTS)),
        n_repeats=int(task.get("n_repeats", 200)),
        n_bootstrap=int(task.get("n_bootstrap", 200)),
        seed=seed,
    )
    best = meta_kept.iloc[chance["best_index"]]
    matched = MATCH_PAIR_COL in scores_kept.coords
    y_kept = np.asarray(
        (drop_incomplete_pairs(scores_kept) if matched else scores_kept).coords["y"], dtype=int
    )
    n_pos, n_neg = int(np.sum(y_kept == 1)), int(np.sum(y_kept == 0))
    best_key = "|".join(
        str(best[c]) if (c in best.index and pd.notna(best[c])) else "" for c in _ANALYSIS_KEY_COLS
    )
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
        "chance_median": chance["chance_median"],
        "chance_p95": chance["chance_p95"],
        "p_highest": chance["p_value"],
        "above_chance": chance["above_chance"],
        "best_analysis": best_key,
        **fair,
    }


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point for cluster sharded chance-band and fair-score computation."""
    from eeg_adhd_epilepsy.io.decoding_tables import write_chance_summary

    parser = argparse.ArgumentParser(
        description="Compute chance bands and five-part fair scores on saved child-score matrices."
    )
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--n-shuffles", type=int, default=DEFAULT_N_SHUFFLES)
    parser.add_argument("--n-repeats", type=int, default=200)
    parser.add_argument("--n-bootstrap", type=int, default=200)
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
