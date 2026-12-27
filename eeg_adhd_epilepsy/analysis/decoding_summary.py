"""Child-level decoding summaries, chance bands, and figure inputs."""

from __future__ import annotations

import argparse
import hashlib
import math
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from coco_pipe.decoding import unit_predictions
from coco_pipe.io import read_json, read_table, write_json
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
from eeg_adhd_epilepsy.analysis.dataset import build_dataset
from eeg_adhd_epilepsy.analysis.utils.common import apply_unit_qc
from eeg_adhd_epilepsy.analysis.utils.decoding import build_loader_args
from eeg_adhd_epilepsy.analysis.utils.ensemble import (
    active_proba_columns,
    child_column,
    unit_column,
)
from eeg_adhd_epilepsy.analysis.utils.stats import (
    MATCH_PAIR_COL,
    analysis_key,
    chance_bounds_auc,
    classify_chance_position,
    drop_incomplete_pairs,
    eval_log_interp_bounds,
    summarize_chance,
)
from eeg_adhd_epilepsy.io.bids import read_participants
from eeg_adhd_epilepsy.io.decoding import load_cell_predictions
from eeg_adhd_epilepsy.metadata.cohort import patient_id_col
from eeg_adhd_epilepsy.metadata.patients import AGE_GROUP_LABELS
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = [
    "build_analysis_summaries",
    "build_chance_tables",
    "build_cohort_counts",
    "build_decoding_figure_inputs",
    "build_histogram_data",
    "build_null_curves",
    "build_schematic_counts",
    "build_score_matrix",
    "load_cell_score_matrix",
    "merge_chance_shards",
    "prepare_histogram_panels",
    "select_cloud_rows",
    "summarize_histogram_group",
]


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
    fit_rows, per_fit, row_groups_list, y_map, child_map, n_cls = [], [], [], {}, {}, 2
    for _, row in fits_df.iterrows():
        sub = preds_by_key[(str(row["fit"]), str(row["model"]))]
        ccol, ucol = child_column(sub), unit_column(sub)
        pcols = active_proba_columns(sub)
        is_mc = len(pcols) > 2
        units = unit_predictions(sub, unit=ucol, by=(), keep=(ccol,) if ucol != ccol else ())
        if not within_child and bool(units[ccol].duplicated().any()):
            raise ValueError(f"Duplicated child IDs in fit {row['fit']!r} for target {target!r}.")
        ukeys = (
            list(zip(units[ccol].astype(str), units["y_true"].astype(int), strict=True))
            if within_child and "inference_unit" not in sub.columns
            else units[ucol].astype(str).tolist()
        )
        n_cls = max(n_cls, len(pcols)) if is_mc else n_cls
        per_fit.append((units, ukeys, ccol, pcols if is_mc else pcols[-1]))
        fit_rows.append(dict(row))
        for ukey, cid, y_val in zip(
            ukeys, units[ccol].astype(str), units["y_true"].astype(int), strict=True
        ):
            if ukey in y_map and y_map[ukey] != y_val:
                raise ValueError("Conflicting target labels for an inference unit across fits.")
            y_map[ukey] = y_val
            child_map[ukey] = str(ukey) if within_child else cid
        if matched and not within_child:
            raw_keys = sub[ucol].astype(str)
            row_groups_list.append(dict(zip(raw_keys, sub["Group"].astype(str), strict=True)))

    use_pairs = matched or within_child
    unit_keys = sorted(y_map, key=lambda uk: (child_map[uk], str(uk)))
    col_idx = {ukey: idx for idx, ukey in enumerate(unit_keys)}
    shape = (len(per_fit), len(unit_keys), n_cls) if n_cls > 2 else (len(per_fit), len(unit_keys))
    mat = np.full(shape, np.nan, dtype=np.float64)
    pair_mat = np.full((len(per_fit), len(unit_keys)), -1, dtype=np.int64) if use_pairs else None
    for row_idx, (units, ukeys, ccol, score_cols) in enumerate(per_fit):
        c_idx = [col_idx[ukey] for ukey in ukeys]
        mat[row_idx, c_idx] = units[score_cols].to_numpy(float)
        if pair_mat is not None:
            r_grp = (
                dict(zip(ukeys, units[ccol].astype(str), strict=True))
                if within_child
                else row_groups_list[row_idx]
            )
            by_grp: dict[str, list[Any]] = {}
            for ukey in ukeys:
                by_grp.setdefault(r_grp[ukey], []).append(ukey)
            for members in by_grp.values():
                pos_m = [uk for uk in members if y_map[uk] == 1]
                neg_m = [uk for uk in members if y_map[uk] == 0]
                if len(pos_m) == 1 and len(neg_m) == 1:
                    pkey = _anon_key(child_map[pos_m[0]])
                elif len(members) >= 2:
                    pkey = _anon_key(min(child_map[uk] for uk in members))
                else:
                    continue
                for uk in members:
                    pair_mat[row_idx, col_idx[uk]] = pkey
    dims: tuple[str, ...] = ("analysis", "child", "class") if n_cls > 2 else ("analysis", "child")
    n_fin = np.sum(np.all(np.isfinite(mat), axis=-1) if n_cls > 2 else np.isfinite(mat), axis=1)
    inv_max = 1.0 / int(n_fin.max())
    coords: dict[str, Any] = {
        "y": ("child", np.array([y_map[uk] for uk in unit_keys], np.int8)),
        "child_id": ("child", np.array([_anon_key(child_map[uk]) for uk in unit_keys], np.int64)),
    }
    if pair_mat is not None:
        coords[MATCH_PAIR_COL] = (("analysis", "child"), pair_mat)
    meta = pd.DataFrame(fit_rows)
    meta["coverage_frac"] = n_fin * inv_max
    return xr.DataArray(mat, dims=dims, coords=coords), meta


def build_analysis_summaries(
    fits_df: pd.DataFrame,
    preds_by_key: Mapping[tuple[str, str], pd.DataFrame],
) -> pd.DataFrame:
    """Compute per-analysis child AUCs and sample counts."""
    rows: list[dict[str, Any]] = []
    for _, row in fits_df.iterrows():
        sub = preds_by_key[(str(row["fit"]), str(row["model"]))]
        ccol, ucol = child_column(sub), unit_column(sub)
        pcols = active_proba_columns(sub)
        units = unit_predictions(sub, unit=ucol, by=(), keep=(ccol,) if ucol != ccol else ())
        base = {k: v for k, v in row.items() if k != "fit"}
        y = units["y_true"].to_numpy(int)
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
            sc = units[pcols[-1]].to_numpy(float)
            ok = np.isfinite(sc) & np.isin(y, [0, 1])
            y_ok = y[ok]
            auc = float(roc_auc_score(y_ok, sc[ok]))
            extra = {
                "n_children": int(units.loc[ok, ccol].nunique()),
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

    return pd.DataFrame(rows)


def build_cohort_counts(
    participants_df: pd.DataFrame,
    *,
    raw_total: int,
    analysed_ids: Sequence[str],
    cohort_ids: Sequence[str],
    ec_subjects: Sequence[str] | set[str],
    eo_subjects: Sequence[str] | set[str],
) -> dict[str, Any]:
    """Build anonymous cohort exclusion counts, covariates, and UpSet overlap counts."""
    id_col = patient_id_col(participants_df)
    frame = _annotate_bids_rest_availability(participants_df, ec_subjects, eo_subjects)
    ids_s = frame[id_col].astype(str)
    coh_set, ana_set = set(map(str, cohort_ids)), set(map(str, analysed_ids))
    reps = []
    for _, rows in frame.loc[ids_s.isin(coh_set)].groupby(
        ids_s.loc[ids_s.isin(coh_set)], sort=True
    ):
        _, pool, _, _ = _classify_bids_child_pool(rows)
        reps.append(select_representative_row(pool))
    sub = pd.DataFrame(reps).reset_index(drop=True)
    for col in ("adhd", "epilepsy", "autism", "asm_resistant"):
        sub[col] = pd.to_numeric(sub[col]).astype(int)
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
    fits_df: pd.DataFrame,
    predictions_dir: Path,
    chance_df: pd.DataFrame,
    group_specs: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Select each group's best cell and precompute anonymous code-keyed histogram data."""
    desc = chance_df.query("kind == 'descriptors' and search_variant == 'all'")
    out: dict[str, dict[str, Any]] = {}
    for spec in group_specs:
        gkey, coh, tgt = str(spec["group_key"]), str(spec["cohort"]), str(spec["target"])
        grp = desc.loc[(desc["cohort"] == coh) & (desc["target"] == tgt)]
        pool = grp.loc[grp["above_chance"].astype(bool)] if grp["above_chance"].any() else grp
        best = pool.loc[pool["highest_auc"].idxmax()]
        scope, matched = str(best["scope"]), bool(best["matched"])
        cell = dict(cohort=coh, target=tgt, matched=matched, scope=scope)
        scores, meta = load_cell_score_matrix(fits_df, predictions_dir, kind="descriptors", **cell)
        data = drop_incomplete_pairs(scores, require_balanced_labels=True) if matched else scores
        keys = [analysis_key(r) for _, r in meta.iterrows()]
        vec = data.to_numpy()[keys.index(str(best["best_analysis"]))]
        ok = np.isfinite(vec)
        labels, vals = np.asarray(data.coords["y"], dtype=int)[ok], vec[ok]
        out[gkey] = {
            "group_key": gkey,
            "cohort": coh,
            "scope": scope,
            "matched": matched,
            "above_chance": bool(best["above_chance"]),
            "labels": [int(v) for v in labels],
            "scores": [float(v) for v in vals],
            **summarize_histogram_group(labels, vals),
        }
    return out


def select_cloud_rows(
    summaries: pd.DataFrame,
    *,
    query: str,
    max_dropped_rows: int = 0,
    label: str = "cloud",
) -> tuple[pd.DataFrame, int]:
    """Select and validate cloud rows shared by plot rendering and numbers CSV."""
    raw = summaries.query(query, engine="python")[
        ["cohort", "target", "kind", "n_children", "child_auc", "chance_position"]
    ]
    valid = raw[["cohort", "n_children", "child_auc", "chance_position"]].notna().all(axis=1)
    if (n_drop := int((~valid).sum())) > int(max_dropped_rows):
        raise ValueError(f"{label} dropped {n_drop} rows (max {int(max_dropped_rows)}).")
    return raw.loc[valid], n_drop


def prepare_histogram_panels(
    panel_cfg: Mapping[str, Any], histograms: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Compute shared bin edges, axis bounds, and ADHD/non-ADHD histogram percentages."""
    splits = []
    for spec in panel_cfg["groups"]:
        dist = histograms[str(spec["group_key"])]
        y, sc = np.asarray(dist["labels"], int), np.asarray(dist["scores"], float)
        ok = np.isfinite(sc) & np.isin(y, [0, 1])
        splits.append((spec, dist, sc[ok & (y == 1)], sc[ok & (y == 0)]))
    cat = np.concatenate([np.concatenate([sn, sp]) for _, _, sp, sn in splits])
    lo_x = float(np.floor(np.percentile(cat, 0.5) * 20.0) / 20.0)
    hi_x = float(np.ceil(np.percentile(cat, 99.5) * 20.0) / 20.0)
    bins = np.linspace(lo_x, hi_x, int(panel_cfg.get("n_bins", 12)) + 1)
    h_pos = [100.0 * np.histogram(sp, bins=bins)[0] / len(sp) for _, _, sp, _ in splits]
    h_neg = [100.0 * np.histogram(sn, bins=bins)[0] / len(sn) for _, _, _, sn in splits]
    max_p = max(max(float(p.max()), float(n.max())) for p, n in zip(h_pos, h_neg, strict=True))
    y_half = max(12.0, max_p * 1.15)
    step = 10 if y_half <= 28 else (15 if y_half <= 42 else 20)
    top_t = max(step, int(math.floor((max_p * 1.02) / step) * step))
    t_lo, t_hi = round(lo_x + 0.1 * (hi_x - lo_x), 1), round(hi_x - 0.1 * (hi_x - lo_x), 1)
    geom = {
        "lo_x": lo_x,
        "hi_x": hi_x,
        "bw": float(bins[1] - bins[0]),
        "centers": 0.5 * (bins[:-1] + bins[1:]),
        "y_half": y_half,
        "yticks": [-top_t, 0, top_t],
        "xticks": sorted({t_lo, round(0.5 * (t_lo + t_hi), 1), t_hi}),
    }
    items = [
        (spec, dist, pp, pn)
        for (spec, dist, _, _), pp, pn in zip(splits, h_pos, h_neg, strict=True)
    ]
    return {"geom": geom, "items": items}


def build_schematic_counts(
    fits_df: pd.DataFrame,
    *,
    n_cv_folds: int,
    n_target_analyses: int,
    n_window_features: int,
    n_recording_features: int,
    window_seconds: int,
    coverage_fraction: float,
    n_shuffles: int,
) -> dict[str, Any]:
    """Extract workflow schematic counts from ``fits_df`` and preloaded CV fold count."""
    succ = fits_df.loc[fits_df["status"] == "success"]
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
        "n_cv_folds": int(n_cv_folds),
        "coverage_fraction": float(coverage_fraction),
        "n_shuffles": int(n_shuffles),
    }


def load_cell_score_matrix(
    fits_df: pd.DataFrame, predictions_dir: Path, **cell: Any
) -> tuple[xr.DataArray, pd.DataFrame]:
    """Load one cell's successful fits and predictions into an anonymous score matrix."""
    sub = fits_df.loc[fits_df["status"] == "success"]
    for k in ("cohort", "target", "matched", "scope", "kind"):
        sub = sub.loc[sub[k] == cell[k]]
    preds = load_cell_predictions(predictions_dir, **cell)
    return build_score_matrix(sub, preds, matched=bool(cell["matched"]), within_child_targets=())


def _summarize_group(
    task: tuple[Any, ...],
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    """Summarize one ``(cohort, target, matched, kind)`` group across scopes."""
    (coh, tgt, is_mat, kind), grp, preds_dir, cfg = task
    do_chance, split_var = coh in cfg["cross_scope_cohorts"], coh in cfg["split_variants_cohorts"]
    req_scopes, within = tuple(cfg["required_scopes"]), cfg["within_child_targets"]
    ck = "coverage_fraction n_shuffles ba_n_bootstrap max_dropped_rows max_dropped_pairs".split()
    bal = tgt not in cfg["unbalanced_pair_targets"]
    ckw = {k: cfg[k] for k in ck} | {"require_balanced_labels": bal}
    cell = dict(cohort=coh, target=tgt, matched=is_mat, kind=kind)
    parts, chance_rows, cross_rows, sc_map = [], [], [], {}
    for sc, sc_grp in grp.groupby("scope", sort=True):
        preds = load_cell_predictions(preds_dir, scope=sc, **cell)
        parts.append(build_analysis_summaries(sc_grp, preds))
        if not do_chance:
            continue
        runs = [("all", sc_grp)]
        if split_var and kind == "descriptors":
            runs.extend(sc_grp.groupby("variant", sort=True))
        for sv, sub_df in runs:
            pair = build_score_matrix(sub_df, preds, matched=is_mat, within_child_targets=within)
            if sv == "all":
                sc_map[sc] = pair
            row = summarize_chance({sc: pair}, required_scopes=(sc,), search_variant=sv, **ckw)
            chance_rows.append(row)
    if do_chance and tgt not in within and len(req_scopes) >= 2:
        cross_rows.append(summarize_chance(sc_map, required_scopes=req_scopes, **ckw))
    return pd.concat(parts, ignore_index=True), chance_rows, cross_rows


def build_chance_tables(
    *,
    fits_parquet: Path,
    predictions_dir: Path,
    output_dir: Path,
    summary_cfg: Mapping[str, Any],
    shard_idx: int = 0,
    n_shards: int = 1,
    n_jobs: int = 1,
) -> dict[str, Path]:
    """Build one shard of analysis summaries, per-scope chance, and cross-scope chance parquets."""
    sh_i, p_dir = int(shard_idx), Path(predictions_dir)
    base = Path(output_dir).expanduser().resolve()
    succ = read_table(Path(fits_parquet).expanduser(), drop_all_empty=False)
    groups = succ.query(str(summary_cfg["query"]), engine="python").groupby(
        ["cohort", "target", "matched", "kind"], sort=True
    )
    tasks = [(k, g, p_dir, summary_cfg) for i, (k, g) in enumerate(groups) if i % n_shards == sh_i]
    res = run_task_batch(tasks, _summarize_group, max_workers=resolve_n_jobs(int(n_jobs)))
    sums = [s for s, _, _ in res if not s.empty] or [pd.DataFrame()]
    tables = {
        "analysis_summaries": pd.concat(sums, ignore_index=True),
        "chance_summary": pd.DataFrame([r for _, rows, _ in res for r in rows]),
        "cross_scope_chance": pd.DataFrame([r for _, _, rows in res for r in rows]),
    }
    return {k: write_table(df, base / f"{k}_shard_{sh_i}.parquet") for k, df in tables.items()}


def merge_chance_shards(
    *, shards_dir: Path, output_dir: Path, summary_cfg: Mapping[str, Any], n_shards: int
) -> dict[str, Path]:
    """Merge exact shards ``0..n_shards-1`` and finalize chance positions and null curves."""
    s_dir, base, merged = Path(shards_dir).expanduser(), Path(output_dir).expanduser().resolve(), {}
    for stem in ("analysis_summaries", "chance_summary", "cross_scope_chance"):
        fs = [
            read_table(s_dir / f"{stem}_shard_{i}.parquet", drop_all_empty=False)
            for i in range(int(n_shards))
        ]
        merged[stem] = pd.concat([f for f in fs if not f.empty] or fs[:1], ignore_index=True)
    df, curves = merged["analysis_summaries"], {}
    if not df.empty:
        df, is_mc = df.assign(chance_position=""), df["n_c2"].notna() & (df["n_c2"] > 0)
        if (~is_mc).any():
            b = df.loc[~is_mc]
            lo, hi = chance_bounds_auc(b["n_pos"], b["n_neg"])
            df.loc[~is_mc, "chance_position"] = classify_chance_position(b["child_auc"], lo, hi)
        if is_mc.any():
            curves = build_null_curves(df.loc[is_mc], **summary_cfg["null_curves"])
            for t, c in curves.items():
                s = df.loc[m := df["target"].astype(str) == t]
                lo, hi = eval_log_interp_bounds(
                    s["n_children"], c["grid_n"], c["grid_lo"], c["grid_hi"]
                )
                df.loc[m, "chance_position"] = classify_chance_position(s["child_auc"], lo, hi)
        merged["analysis_summaries"] = df
    out = {k: write_table(t, base / f"{k}.parquet") for k, t in merged.items()}
    return out | ({"null_curves": write_json(base / "null_curves.json", curves)} if curves else {})


def build_decoding_figure_inputs(
    *,
    summary_dir: Path,
    fits_parquet: Path,
    predictions_dir: Path,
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
    ec_subjects: Sequence[str] | set[str],
    eo_subjects: Sequence[str] | set[str],
) -> dict[str, Path]:
    """Build decoding figure JSON inputs from chance tables and per-cell predictions."""
    s_dir = Path(summary_dir).expanduser().resolve()
    fits_df = read_table(fits_parquet, drop_all_empty=False)
    summaries = read_table(s_dir / "analysis_summaries.parquet", drop_all_empty=False)
    chance_df = read_table(s_dir / "chance_summary.parquet", drop_all_empty=False)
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
        n_cv_folds=int(load_yaml_config(classical_config_yaml)["cv"]["n_splits"]),
        n_target_analyses=n_tgt,
        n_window_features=n_window_features,
        n_recording_features=n_recording_features,
        window_seconds=int(summary_cfg["window_seconds"]),
        coverage_fraction=float(summary_cfg["coverage_fraction"]),
        n_shuffles=int(summary_cfg["n_shuffles"]),
    )
    hists = build_histogram_data(fits_df, predictions_dir, chance_df, group_specs)
    return {
        "cohort_counts": write_json(output_dir / "cohort_counts.json", cohort),
        "histogram_data": write_json(output_dir / "histogram_data.json", hists),
        "schematic_counts": write_json(output_dir / "schematic_counts.json", schematic),
    }


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point with ``chance-tables``, ``merge``, and ``figure-inputs``."""
    p = argparse.ArgumentParser(description="Compute decoding summaries and cluster shards.")
    sub = p.add_subparsers(dest="command", required=True)
    pc, pm, pf = (
        sub.add_parser("chance-tables"),
        sub.add_parser("merge"),
        sub.add_parser("figure-inputs"),
    )
    for f in ("--config", "--fits-parquet", "--predictions-dir", "--output-dir"):
        pc.add_argument(f, type=Path, required=True)
    for f, d in (("--shard-idx", 0), ("--n-shards", 1), ("--n-jobs", 1)):
        pc.add_argument(f, type=int, default=d)
    for f in ("--config", "--shards-dir", "--output-dir"):
        pm.add_argument(f, type=Path, required=True)
    pm.add_argument("--n-shards", type=int, required=True)
    fig_flags = (
        "config summary-dir fits-parquet predictions-dir participants-tsv classical-config "
        "figure-config cohort-aggregates recording-features output-dir"
    )
    for f in fig_flags.split():
        pf.add_argument(f"--{f}", type=Path, required=True)
    for f in ("--window-features", "--cohort-config"):
        pf.add_argument(f, type=Path, action="extend", nargs="+", required=True)

    a = p.parse_args(argv)
    cfg = load_yaml_config(a.config.expanduser().resolve())
    if a.command == "chance-tables":
        keys = "fits_parquet predictions_dir output_dir shard_idx n_shards n_jobs".split()
        out = build_chance_tables(**{k: getattr(a, k) for k in keys}, summary_cfg=cfg)
        return out["cross_scope_chance"]
    if a.command == "merge":
        out = merge_chance_shards(
            shards_dir=a.shards_dir, output_dir=a.output_dir, summary_cfg=cfg, n_shards=a.n_shards
        )
        return out["cross_scope_chance"]

    f_cfg = load_yaml_config(a.figure_config.expanduser().resolve())
    specs = [dict(g) for x in f_cfg["panels"] if x["type"] == "histograms" for g in x["groups"]]
    raw_tot = int(
        read_json(a.cohort_aggregates.expanduser())["dataset_totals"]["raw_unique_children"]
    )
    p_tsv, cls_p = a.participants_tsv.expanduser(), a.classical_config.expanduser().resolve()
    cls_cfg = load_yaml_config(cls_p)
    coh_cfgs = [load_yaml_config(cp.expanduser().resolve()) for cp in a.cohort_config]
    ec_s, eo_s = usable_subjects_from_features(
        a.window_features, participants_tsv=p_tsv, classical_config=cls_cfg, cohort_configs=coh_cfgs
    )
    ana_ids, coh_ids = select_bids_cohort_ids(
        read_participants(p_tsv), ec_subjects=ec_s, eo_subjects=eo_s
    )
    feat_n = []
    for fp in (a.window_features[0], a.recording_features):
        d_cfg = cls_cfg | {"descriptor_table_path": str(fp)}
        la = build_loader_args(d_cfg, input_mode="descriptors", layout_mode="flat")
        c = build_dataset(la, None, None, target_col=None)
        feat_n.append(int(apply_unit_qc(c, c, cls_cfg)[0].X.shape[1]))
    pkeys = "summary_dir fits_parquet predictions_dir participants_tsv output_dir".split()
    p_kw = {k: getattr(a, k).expanduser().resolve() for k in pkeys}
    return build_decoding_figure_inputs(
        **p_kw,
        classical_config_yaml=cls_p,
        group_specs=specs,
        raw_total=raw_tot,
        analysed_ids=ana_ids,
        cohort_ids=coh_ids,
        n_window_features=feat_n[0],
        n_recording_features=feat_n[1],
        summary_cfg=cfg,
        ec_subjects=ec_s,
        eo_subjects=eo_s,
    )["histogram_data"]


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-summary``."""
    main()


if __name__ == "__main__":
    cli()
