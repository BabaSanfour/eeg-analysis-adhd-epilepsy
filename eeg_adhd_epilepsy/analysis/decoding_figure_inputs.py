"""Build repo-owned decoding figure inputs and unified figure-data tables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL
from eeg_adhd_epilepsy.analysis.decoding_summary import (
    DEFAULT_COVERAGE_FRACTION,
    DEFAULT_N_BOOTSTRAP,
    DEFAULT_N_PARTS,
    DEFAULT_N_REPEATS,
    DEFAULT_N_SHUFFLES,
    analysis_key,
    classify_guessing_position,
    drop_incomplete_pairs,
    summarize_histogram_group,
    summarize_score_matrix,
)
from eeg_adhd_epilepsy.analysis.utils.ensemble import child_column, child_scores, ranked_auc
from eeg_adhd_epilepsy.io.bids import read_participants
from eeg_adhd_epilepsy.io.decoding_tables import (
    read_analysis_summaries,
    read_chance_summary,
    read_cohort_counts,
    read_histogram_data,
    read_schematic_counts,
    write_analysis_summaries,
    write_chance_summary,
    write_cohort_counts,
    write_histogram_data,
    write_schematic_counts,
    write_score_matrix,
)

__all__ = [
    "build_analysis_summaries",
    "build_cohort_counts",
    "build_decoding_figure_inputs",
    "build_histogram_data",
    "build_schematic_counts",
    "build_score_matrix",
    "prepare_figure_data",
]

_SERIES_DEFS: tuple[tuple[float, bool, str, str], ...] = (
    (+0.24, True, "descriptors", "matched_eeg"),
    (0.00, False, "descriptors", "unmatched_eeg"),
    (-0.24, False, "metadata", "covariates_only"),
)
_PRIMARY_MEDS: frozenset[str] = frozenset({"none", "methylphenidate", "lisdexamfetamine"})
_SCOPE_LABELS: dict[str, str] = {
    "EC_baseline": "Eyes closed",
    "EO_baseline": "Eyes open",
    "pooled": "Both eye states",
}
_SCORE_COLS: tuple[str, ...] = (
    "highest_auc",
    "chance_p95",
    "p_highest",
    "above_chance",
    "n_pos_best",
    "n_neg_best",
    "n_children_best",
    "n_analyses_total",
    "n_analyses_kept",
    "fair_auc",
    "fair_ci95_low",
    "fair_ci95_high",
)
_HIST_COLS: tuple[str, ...] = (
    "group_key",
    "cohort",
    "scope",
    "matched",
    "above_chance",
    "n_adhd",
    "n_non_adhd",
    "auc",
    "threshold_at_80_non_adhd",
    "actual_non_adhd_cleared_pct",
    "pct_adhd_flagged",
    "source_file",
)


def _normalize_medication(df: pd.DataFrame) -> pd.Series:
    if "adhd_med" in df.columns:
        return df["adhd_med"].fillna("none").astype(str).str.strip().str.lower()
    raw = df.get("psychostimulant_category", pd.Series("", index=df.index))
    med = raw.fillna("").astype(str).str.strip().str.lower()
    on_stim = pd.to_numeric(df.get("psychostimulant", 0), errors="coerce").fillna(0).astype(int)
    return pd.Series(np.where(on_stim == 1, np.where(med == "", "other", med), "none"), df.index)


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


def _group_predictions(preds: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    keys = [preds["fit"].astype(str), preds["Model"].astype(str)]
    return {(str(f), str(m)): part for (f, m), part in preds.groupby(keys, sort=False)}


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
    for r_idx, cs in enumerate(per_fit):
        mat[r_idx, [col_idx[c] for c in cs["child"].astype(str)]] = cs["score"].to_numpy(float)

    coords: dict[str, Any] = {"y": ("child", np.array([y_map[c] for c in children], dtype=np.int8))}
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
            {
                **base,
                "n_children": n_pos + n_neg,
                "n_obs": n_pos + n_neg,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "child_auc": auc,
            }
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
    sub["adhd_med"] = _normalize_medication(sub)
    upset = (
        sub.groupby(["adhd", "epilepsy", "autism", "adhd_med"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .query("count > 0")
        .sort_values(
            by=["count", "adhd", "epilepsy", "autism", "adhd_med"],
            ascending=[False, False, True, True, True],
        )
        .reset_index(drop=True)
    )
    analysed_total = int(dedup[id_col].isin(set(map(str, analysed_ids))).sum())
    return {
        "raw_total": int(raw_total),
        "analysed_total": analysed_total,
        "excluded_total": int(raw_total) - analysed_total,
        "cohort_total": int(len(sub)),
        "adhd": _covariate_block(sub.loc[sub["adhd"] == 1]),
        "non_adhd": _covariate_block(sub.loc[sub["adhd"] == 0]),
        "all": _covariate_block(sub),
        "upset": upset,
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
        row_idx = [analysis_key(r) for _, r in meta.iterrows()].index(str(best["best_analysis"]))
        vec = data.to_numpy()[row_idx]
        ok = np.isfinite(vec)
        labels, vals = np.asarray(data.coords["y"], dtype=int)[ok], vec[ok]
        scope_lbl = _SCOPE_LABELS.get(scope, scope)
        out[gkey] = {
            "group_key": gkey,
            "cohort": cohort,
            "scope": scope,
            "scope_label": scope_lbl,
            "cell_label": f"{scope_lbl}, {'matched' if matched else 'not matched'}",
            "matched": matched,
            "above_chance": bool(best["above_chance"]),
            "labels": labels,
            "scores": vals,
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
    coverage_fraction: float = DEFAULT_COVERAGE_FRACTION,
    n_shuffles: int = DEFAULT_N_SHUFFLES,
) -> dict[str, Any]:
    """Extract workflow schematic counts from ``fits.parquet`` and ``classical.yaml``."""
    succ = fits_df.loc[fits_df["status"] == "success"]
    cfg = yaml.safe_load(classical_config_path.read_text(encoding="utf-8"))
    scopes = [s for s in succ["scope"].dropna().unique() if str(s) != "pooled"]
    mode_col = succ["analysis_mode"]
    return {
        "n_eye_states": len(scopes),
        "n_electrodes": int(succ.loc[mode_col == "sensor", "unit_name"].nunique()),
        "window_seconds": int(window_seconds),
        "n_feature_types": int(succ.loc[mode_col == "descriptor", "unit_name"].nunique()),
        "n_subfamilies": int(succ.loc[mode_col == "subfamily", "subfamily"].nunique()),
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


def _build_matrices_and_chance(
    succ: pd.DataFrame,
    preds_by_key: Mapping[tuple[str, str], pd.DataFrame],
    output_dir: Path,
    params: Mapping[str, Any],
) -> tuple[dict[tuple[str, str, bool, str], tuple[xr.DataArray, pd.DataFrame]], pd.DataFrame]:
    matrices_dir = output_dir / "matrices"
    matrices: dict[tuple[str, str, bool, str], tuple[xr.DataArray, pd.DataFrame]] = {}
    rows: list[dict[str, Any]] = []
    for idx, ((coh, tgt, mat, scope, kind), grp) in enumerate(
        succ.groupby(["cohort", "target", "matched", "scope", "kind"], sort=True)
    ):
        is_mat = bool(mat)
        scores, meta = build_score_matrix(grp, preds_by_key, matched=is_mat)
        stem = f"{coh}__{tgt}__{'m' if is_mat else 'u'}__{scope}__{kind}"
        npz_p, meta_p = write_score_matrix(
            scores, meta, matrices_dir / f"{stem}.npz", matrices_dir / f"{stem}_meta.parquet"
        )
        if str(kind) == "descriptors":
            matrices[(str(coh), str(tgt), is_mat, str(scope))] = (scores, meta)
        task = {
            **params,
            "npz_path": npz_p,
            "meta_path": meta_p,
            "n_shuffles": params["n_shuffles"] if str(kind) == "descriptors" else 0,
            "seed": idx,
        }
        rows.append(summarize_score_matrix(task))
    return matrices, pd.DataFrame(rows)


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
    n_shuffles: int = DEFAULT_N_SHUFFLES,
    n_repeats: int = DEFAULT_N_REPEATS,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    n_parts: int = DEFAULT_N_PARTS,
    coverage_fraction: float = DEFAULT_COVERAGE_FRACTION,
    window_seconds: int = 10,
) -> dict[str, Path]:
    """Build all derived figure inputs directly from repo decoding outputs and write them."""
    fits_df = pd.read_parquet(fits_parquet)
    preds_by_key = _group_predictions(pd.read_parquet(predictions_parquet))
    succ = fits_df.loc[fits_df["status"] == "success"].copy()
    summaries = build_analysis_summaries(succ, preds_by_key)
    params = {
        "coverage_fraction": coverage_fraction,
        "n_shuffles": n_shuffles,
        "n_parts": n_parts,
        "n_repeats": n_repeats,
        "n_bootstrap": n_bootstrap,
    }
    matrices, chance_df = _build_matrices_and_chance(succ, preds_by_key, output_dir, params)
    targets = {str(g["target"]) for g in group_specs}
    n_target = int(
        ((summaries["target"].isin(targets)) & (summaries["kind"] == "descriptors")).sum()
    )
    cohort_data = build_cohort_counts(
        read_participants(participants_tsv),
        raw_total=raw_total,
        analysed_ids=analysed_ids,
        cohort_ids=cohort_ids,
    )
    schematic = build_schematic_counts(
        fits_df,
        classical_config_yaml,
        n_target_analyses=n_target,
        n_window_features=n_window_features,
        n_recording_features=n_recording_features,
        window_seconds=window_seconds,
        coverage_fraction=coverage_fraction,
        n_shuffles=n_shuffles,
    )
    return {
        "analysis_summaries": write_analysis_summaries(
            summaries, output_dir / "analysis_summaries.parquet"
        ),
        "chance_summary": write_chance_summary(chance_df, output_dir / "chance_summary.parquet"),
        "cohort_counts": write_cohort_counts(cohort_data, output_dir / "cohort_counts.json"),
        "histogram_data": write_histogram_data(
            build_histogram_data(matrices, chance_df, group_specs),
            output_dir / "histogram_data.json",
        ),
        "schematic_counts": write_schematic_counts(schematic, output_dir / "schematic_counts.json"),
    }


def _set_mask(df: pd.DataFrame, key: str) -> pd.Series:
    if key in ("adhd", "non_adhd"):
        return df["adhd"] == (1 if key == "adhd" else 0)
    if key in ("epilepsy", "autism"):
        return df[key] == 1
    return df["adhd_med"] == key if key in _PRIMARY_MEDS else ~df["adhd_med"].isin(_PRIMARY_MEDS)


def _prepare_cohort_panel(
    panel_cfg: Mapping[str, Any], cohort: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pid, src, df = str(panel_cfg["id"]), str(cohort["source_file"]), cohort["upset"]
    min_bar = int(panel_cfg.get("min_bar_count", 10))
    has_other = bool(((~df["adhd_med"].isin(_PRIMARY_MEDS)) & (df["count"] > 0)).any())
    set_defs = [s for s in panel_cfg["sets"] if s["key"] != "other_stimulant" or has_other]
    set_totals = [int(df.loc[_set_mask(df, s["key"]), "count"].sum()) for s in set_defs]
    bars = [
        {
            "kind": "individual",
            "is_adhd": int(r["adhd"]) == 1,
            "count": int(r["count"]),
            "active_rows": [
                i
                for i, s in enumerate(set_defs)
                if bool(_set_mask(pd.DataFrame([r]), s["key"]).iloc[0])
            ],
        }
        for _, r in df.loc[df["count"] >= min_bar].iterrows()
    ]
    other_cnt = int(df.loc[df["count"] < min_bar, "count"].sum())
    if other_cnt > 0:
        bars.append({"kind": "other", "is_adhd": False, "count": other_cnt, "active_rows": []})
    epi_split = (
        int(cohort["all"]["n_asm_resistant"]),
        int(cohort["all"]["n_epilepsy_not_resistant"]),
    )
    entries: list[tuple[str, str, int]] = [
        ("cohort_flow", "Children recorded", int(cohort["raw_total"])),
        ("cohort_flow", "Analysed", int(cohort["analysed_total"])),
        ("cohort_flow", "Excluded", int(cohort["excluded_total"])),
        ("epilepsy_split", "Epilepsy | Drug-resistant", epi_split[0]),
        ("epilepsy_split", "Epilepsy | Not drug-resistant", epi_split[1]),
    ]
    cov_cols = (
        ("n_female", "Girls"),
        ("n_male", "Boys"),
        ("n_age_5_8", "5-8 years"),
        ("n_age_9_12", "9-12 years"),
        ("n_age_13_18", "13-18 years"),
    )
    for glbl, cov in (("ADHD", cohort["adhd"]), ("Non-ADHD", cohort["non_adhd"])):
        entries.extend(("covariate", f"{glbl} | {lbl}", int(cov[k])) for k, lbl in cov_cols)
    entries.extend((b["kind"], b["kind"], b["count"]) for b in bars)
    entries.extend(
        ("set_total", str(s["label"]), tot) for s, tot in zip(set_defs, set_totals, strict=True)
    )
    rows = [
        {"panel": pid, "element_type": e, "label": lbl, "value": v, "source_file": src}
        for e, lbl, v in entries
    ]
    data = {
        "title": str(panel_cfg["title"]),
        "subtitle": str(panel_cfg.get("subtitle_template", "")).format(**cohort),
        "adhd": cohort["adhd"],
        "non_adhd": cohort["non_adhd"],
        "bars": bars,
        "set_defs": set_defs,
        "set_totals": set_totals,
        "epi_split": epi_split,
        "dividers": list(panel_cfg.get("dividers", [1.5, 3.5])),
    }
    return data, rows


def _extract_cell_entries(
    indexed: pd.DataFrame, cohort: str, target: str, scope: str
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for dy, is_mat, kind, s_name in _SERIES_DEFS:
        key = (cohort, target, is_mat, scope, kind)
        if key not in indexed.index:
            continue
        hit = indexed.loc[key]
        src = hit.iloc[0] if isinstance(hit, pd.DataFrame) else hit
        is_desc = kind == "descriptors"
        entry = {
            "dy": dy,
            "series": s_name,
            "matched": is_mat,
            "kind": kind,
            **{c: src[c] if c in src.index else np.nan for c in _SCORE_COLS},
        }
        entry["above_chance"] = bool(entry["above_chance"]) if is_desc else False
        if not is_desc:
            entry["chance_p95"], entry["p_highest"] = float("nan"), float("nan")
        entries.append(entry)
    cov_auc = next(
        (float(e["highest_auc"]) for e in entries if e["kind"] == "metadata"), float("nan")
    )
    for entry in entries:
        entry["cov_ge_eeg"] = bool(
            entry["kind"] == "descriptors"
            and np.isfinite(cov_auc)
            and cov_auc >= float(entry["highest_auc"]) - 1e-12
        )
    return entries


def _prepare_score_panel(
    panel_cfg: Mapping[str, Any], chance_df: pd.DataFrame, source_file: str
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    pid = str(panel_cfg["id"])
    scopes = [tuple(s) for s in panel_cfg.get("scopes", list(_SCOPE_LABELS.items()))]
    row_specs = list(panel_cfg["rows"])
    indexed = chance_df.set_index(["cohort", "target", "matched", "scope", "kind"])
    cells, rows_out, peaks = {}, [], []

    for r_idx, spec in enumerate(row_specs):
        coh, tgt, skip = (
            spec.get("cohort"),
            str(spec["target"]),
            set(spec.get("scopes_not_run", ())),
        )
        for c_idx, (scope, scope_lbl) in enumerate(scopes):
            entries = (
                []
                if coh is None or scope in skip
                else _extract_cell_entries(indexed, str(coh), tgt, scope)
            )
            cells[(r_idx, scope)] = entries
            for e in entries:
                if e["matched"] and e["kind"] == "descriptors":
                    peaks.append(
                        {
                            "cohort": str(coh),
                            "scope": scope,
                            "group_label": str(spec["label"]),
                            "color": str(spec["color"]),
                            "n_children_best": int(round(e["n_children_best"])),
                            "highest_auc": float(e["highest_auc"]),
                        }
                    )
                meta = {
                    "panel": pid,
                    "subpanel": f"{pid}{c_idx + 1}",
                    "scope": scope,
                    "scope_label": scope_lbl,
                    "row_label": str(spec["label"]),
                    "group_key": str(spec.get("group_key", "")),
                    "cohort": str(coh),
                    "target": tgt,
                    "source_file": source_file,
                }
                rows_out.append({**meta, **{k: v for k, v in e.items() if k != "dy"}})
    return {**panel_cfg, "scopes": scopes, "rows": row_specs, "cells": cells}, rows_out, peaks


def _prepare_histograms_panel(
    panel_cfg: Mapping[str, Any], histograms: Mapping[str, Mapping[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pid = str(panel_cfg["id"])
    items, rows = [], []
    for idx, spec in enumerate(panel_cfg["groups"]):
        dist = histograms[str(spec["group_key"])]
        y, sc = np.asarray(dist["labels"], int), np.asarray(dist["scores"], float)
        ok = np.isfinite(sc) & np.isin(y, [0, 1])
        items.append({**dist, **spec, "s_pos": sc[ok & (y == 1)], "s_neg": sc[ok & (y == 0)]})
        rows.append(
            {"panel": pid, "subpanel": f"{pid}{idx + 1}", **{k: dist[k] for k in _HIST_COLS}}
        )
    return {**panel_cfg, "items": items}, rows


def _prepare_cloud_panel(
    panel_cfg: Mapping[str, Any],
    summaries: pd.DataFrame,
    peaks: Sequence[Mapping[str, Any]],
    source_file: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pid = str(panel_cfg["id"])
    cols = [c for c in ("cohort", "n_children", "child_auc", "guessing_position") if c in summaries]
    mask = (summaries["target"] == str(panel_cfg["target"])) & (
        summaries["kind"] == str(panel_cfg.get("kind", "descriptors"))
    )
    desc = summaries.loc[mask, cols].dropna(subset=["cohort", "n_children", "child_auc"]).copy()
    if "guessing_position" not in desc or desc["guessing_position"].isna().any():
        desc["guessing_position"] = classify_guessing_position(
            desc["n_children"].to_numpy(float), desc["child_auc"].to_numpy(float)
        )
    cgroups: Mapping[str, Mapping[str, str]] = panel_cfg["cohort_groups"]
    other_key = str(panel_cfg.get("other_key", "other"))
    desc["group_key"] = [
        next((str(s["key"]) for frag, s in cgroups.items() if frag in str(c)), other_key)
        for c in desc["cohort"]
    ]
    counts = desc.groupby(["group_key", "guessing_position"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["inside", "above", "below"], fill_value=0)
    n_tot = max(1, len(desc))
    n_in, n_hi, n_lo = (int(counts[c].sum()) for c in ("inside", "above", "below"))
    n_oth = int(counts.loc[other_key].sum()) if other_key in counts.index else 0
    summary_pairs = (
        ("n_total_analyses", len(desc)),
        ("n_coloured_analyses", len(desc) - n_oth),
        ("n_other_grey_analyses", n_oth),
        ("n_inside_guessing", n_in),
        ("pct_inside_guessing", round(100.0 * n_in / n_tot, 4)),
        ("n_above_upper_guessing", n_hi),
        ("pct_above_upper_guessing", round(100.0 * n_hi / n_tot, 4)),
        ("n_below_lower_guessing", n_lo),
        ("pct_below_lower_guessing", round(100.0 * n_lo / n_tot, 4)),
    )
    rows: list[dict[str, Any]] = [
        {"panel": pid, "row_type": "summary", "metric": m, "value": v, "source_file": source_file}
        for m, v in summary_pairs
    ]
    labels = {
        **{str(s["key"]): str(s["label"]) for s in cgroups.values()},
        other_key: str(panel_cfg.get("other_label", "Other subgroups")),
    }
    zero = pd.Series({"inside": 0, "above": 0, "below": 0})
    for gkey, glabel in labels.items():
        grp = counts.loc[gkey] if gkey in counts.index else zero
        rows.append(
            {
                "panel": pid,
                "row_type": "cloud_group_counts",
                "metric": f"cloud_counts_{gkey}",
                "group_key": gkey,
                "group_label": glabel,
                "value": int(grp.sum()),
                "n_inside": int(grp["inside"]),
                "n_above": int(grp["above"]),
                "n_below": int(grp["below"]),
                "source_file": source_file,
            }
        )
    rows.extend(
        {
            "panel": pid,
            "row_type": "peak",
            "metric": f"peak_{pk['cohort']}_{pk['scope']}",
            "group_label": pk["group_label"],
            "n_children_best": pk["n_children_best"],
            "value": pk["highest_auc"],
            "source_file": source_file,
        }
        for pk in peaks
    )
    key_to_color = {str(s["key"]): str(s["color"]) for s in cgroups.values()}
    return {**panel_cfg, "points": desc, "key_to_color": key_to_color, "peaks": list(peaks)}, rows


def prepare_figure_data(
    config: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Read each configured derived table once and return plotting data and numbers DataFrame."""
    paths, types = config["paths"], {str(p["type"]) for p in config["panels"]}
    chance_df = read_chance_summary(paths["chance_summary"]) if "score" in types else None
    summaries = read_analysis_summaries(paths["analysis_summaries"]) if "cloud" in types else None
    cohort = read_cohort_counts(paths["cohort_counts"]) if "cohort" in types else None
    schematic = read_schematic_counts(paths["schematic_counts"]) if "workflow" in types else None
    histograms = read_histogram_data(paths["histogram_data"]) if "histograms" in types else None

    figure_data, peaks_by_panel, all_rows = {}, {}, []
    for pcfg in config["panels"]:
        pid, ptype = str(pcfg["id"]), str(pcfg["type"])
        if ptype == "cohort":
            data, rows = _prepare_cohort_panel(pcfg, cohort)
        elif ptype == "workflow":
            src = str(schematic["source_file"])
            rows = [
                {"panel": pid, "metric": k, "value": v, "source_file": src}
                for k, v in schematic.items()
                if k not in {"source_file", "coverage_fraction"}
            ]
            data = {"title": str(pcfg["title"]), "counts": dict(schematic)}
        elif ptype == "score":
            data, rows, peaks = _prepare_score_panel(pcfg, chance_df, str(paths["chance_summary"]))
            peaks_by_panel[pid] = peaks
        elif ptype == "histograms":
            data, rows = _prepare_histograms_panel(pcfg, histograms)
        elif ptype == "cloud":
            peaks = peaks_by_panel.get(str(pcfg.get("peaks_from_panel", "")), [])
            data, rows = _prepare_cloud_panel(
                pcfg, summaries, peaks, str(paths["analysis_summaries"])
            )
        else:
            raise ValueError(f"Unknown panel type: {ptype!r}")
        figure_data[pid] = data
        all_rows.extend(rows)
    return figure_data, pd.DataFrame(all_rows)
