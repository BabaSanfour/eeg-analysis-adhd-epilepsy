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
from coco_pipe.io import read_table, write_json
from coco_pipe.utils import permute_labels_within_strata, resolve_n_jobs, run_task_batch
from sklearn.model_selection import StratifiedGroupKFold

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL
from eeg_adhd_epilepsy.analysis.utils.ensemble import child_column, child_scores, ranked_auc
from eeg_adhd_epilepsy.io.bids import read_participants
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = [
    "ANALYSIS_KEY_COLS",
    "analysis_key",
    "assert_no_identifiers",
    "build_analysis_summaries",
    "build_cohort_counts",
    "build_decoding_figure_inputs",
    "build_histogram_data",
    "build_schematic_counts",
    "build_score_matrix",
    "chance_band_for_highest_auc",
    "classify_guessing_position",
    "drop_incomplete_pairs",
    "five_part_fair_score",
    "guessing_bounds_auc",
    "highest_score_over_analyses",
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
_SCOPE_LABELS = {
    "EC_baseline": "Eyes closed",
    "EO_baseline": "Eyes open",
    "pooled": "Both eye states",
}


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
    npz_path = Path(task["npz_path"])
    with np.load(npz_path) as z:
        coords: dict[str, Any] = {"y": ("child", np.asarray(z["y"], dtype=np.int8))}
        if MATCH_PAIR_COL in z:
            coords[MATCH_PAIR_COL] = ("child", np.asarray(z[MATCH_PAIR_COL]))
        scores = xr.DataArray(
            np.asarray(z["S"], dtype=np.float64), dims=("analysis", "child"), coords=coords
        )
    meta = read_table(npz_path.with_name(f"{npz_path.stem}_meta.parquet"), drop_all_empty=False)
    cov = float(task.get("coverage_fraction", 0.80))
    kept = meta["coverage_frac"].to_numpy(dtype=float) >= cov
    meta_k, scores_k = meta.loc[kept].reset_index(drop=True), scores.isel(analysis=kept)
    if meta_k.empty:
        raise ValueError(f"No analyses meet coverage >= {cov} in {npz_path}.")
    matched = MATCH_PAIR_COL in scores_k.coords
    data = drop_incomplete_pairs(scores_k) if matched else scores_k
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
    """Aggregate fit predictions into an anonymous ``(analysis, child)`` score matrix."""
    fit_rows, per_fit, y_map, pair_map = [], [], {}, {}
    for _, row in fits_df.iterrows():
        sub = preds_by_key.get((str(row["fit"]), str(row["model"])))
        if sub is None or sub.empty:
            continue
        cs = child_scores(sub)
        per_fit.append(cs)
        fit_rows.append(dict(row))
        y_map.update(zip(cs["child"].astype(str), cs["y"].astype(int), strict=True))
        if matched:
            pair_map.update(zip(sub[child_column(sub)].astype(str), sub["Group"], strict=True))
    children = sorted(y_map)
    col_idx = {cid: i for i, cid in enumerate(children)}
    mat = np.full((len(per_fit), len(children)), np.nan, dtype=np.float64)
    for r_i, cs in enumerate(per_fit):
        mat[r_i, [col_idx[c] for c in cs["child"].astype(str)]] = cs["score"].to_numpy(float)
    coords: dict[str, Any] = {"y": ("child", np.array([y_map[c] for c in children], np.int8))}
    if matched:
        coords[MATCH_PAIR_COL] = ("child", np.array([pair_map[c] for c in children]))
    meta = pd.DataFrame(fit_rows)
    n_fin = np.sum(np.isfinite(mat), axis=1)
    meta["coverage_frac"] = n_fin / float(max(1, int(n_fin.max())) if len(n_fin) else 1)
    return xr.DataArray(mat, dims=("analysis", "child"), coords=coords), meta


def build_analysis_summaries(
    fits_df: pd.DataFrame, preds_by_key: Mapping[tuple[str, str], pd.DataFrame]
) -> pd.DataFrame:
    """Compute per-analysis child AUCs, counts, and precomputed guessing-curve positions."""
    rows: list[dict[str, Any]] = []
    for _, row in fits_df.iterrows():
        sub = preds_by_key.get((str(row["fit"]), str(row["model"])))
        if sub is None or sub.empty:
            continue
        cs = child_scores(sub)
        y, sc = cs["y"].to_numpy(int), cs["score"].to_numpy(float)
        ok = np.isfinite(sc) & np.isin(y, [0, 1])
        n_pos, n_neg = int(np.sum(y[ok] == 1)), int(np.sum(y[ok] == 0))
        auc = float(ranked_auc(sc[ok], y[ok])) if (n_pos and n_neg) else float("nan")
        base = {k: v for k, v in row.items() if k != "fit"}
        rows.append(
            {**base, "n_children": n_pos + n_neg, "n_pos": n_pos, "n_neg": n_neg, "child_auc": auc}
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["guessing_position"] = classify_guessing_position(
            frame["n_children"].to_numpy(float), frame["child_auc"].to_numpy(float)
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
    id_col = "patient_group_id" if "patient_group_id" in participants_df else "participant_id"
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
        s_lbl = _SCOPE_LABELS.get(scope, scope)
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
    for idx, ((coh, tgt, mat, sc, kind), grp) in enumerate(succ.groupby(cols, sort=True)):
        is_mat = bool(mat)
        scores, meta = build_score_matrix(grp, preds_by_key, matched=is_mat)
        assert_no_identifiers(meta.columns, "score_matrix_meta")
        stem = f"{coh}__{tgt}__{'m' if is_mat else 'u'}__{sc}__{kind}"
        npz_p = mat_dir / f"{stem}.npz"
        meta.to_parquet(mat_dir / f"{stem}_meta.parquet", index=False)
        extra = {MATCH_PAIR_COL: np.asarray(scores.coords[MATCH_PAIR_COL])} if is_mat else {}
        s_arr, y_arr = scores.to_numpy().astype(float), np.asarray(scores.coords["y"], np.int8)
        np.savez_compressed(npz_p, S=s_arr, y=y_arr, **extra)
        if str(kind) == "descriptors":
            matrices[(str(coh), str(tgt), is_mat, str(sc))] = (scores, meta)
        n_s = n_shuf if str(kind) == "descriptors" else 0
        task = {**summary_kwargs, "npz_path": npz_p, "n_shuffles": n_s, "seed": idx}
        chance_rows.append(summarize_score_matrix(task))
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
    hists = build_histogram_data(matrices, chance_df, group_specs)
    assert_no_identifiers(list(cohort["upset"][0]) if cohort["upset"] else [], "cohort_counts")
    for info in hists.values():
        assert_no_identifiers(list(info), "histogram_data")
    out: dict[str, Path] = {}
    for name, df in (("analysis_summaries", summaries), ("chance_summary", chance_df)):
        out[name] = output_dir / f"{name}.parquet"
        assert_no_identifiers(df.columns, str(out[name]))
        df.to_parquet(out[name], index=False)
    for name, obj in (
        ("cohort_counts", cohort),
        ("histogram_data", hists),
        ("schematic_counts", schematic),
    ):
        out[name] = write_json(output_dir / f"{name}.json", obj)
    return out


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
    p.add_argument("--n-shuffles", type=int, default=1000)
    p.add_argument("--n-repeats", type=int, default=200)
    p.add_argument("--n-bootstrap", type=int, default=200)
    p.add_argument("--coverage-fraction", type=float, default=0.80)
    args = p.parse_args(argv)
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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_p = args.output_dir / f"chance_summary_shard_{args.shard_idx}.parquet"
    assert_no_identifiers(out_df.columns, str(out_p))
    out_df.to_parquet(out_p, index=False)
    return out_p


if __name__ == "__main__":
    main()
