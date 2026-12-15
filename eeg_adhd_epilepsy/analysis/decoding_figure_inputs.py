"""Build derived decoding figure inputs, load tables, and extract plotted numbers."""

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
    DEFAULT_N_SHUFFLES,
    analysis_key,
    classify_guessing_position,
    drop_incomplete_pairs,
    summarize_histogram_group,
    summarize_score_matrix,
)
from eeg_adhd_epilepsy.analysis.utils.ensemble import child_column, child_scores, ranked_auc
from eeg_adhd_epilepsy.io.bids import read_participants
from eeg_adhd_epilepsy.io.decoding_tables import read_table, write_table

__all__ = [
    "build_analysis_summaries",
    "build_cohort_counts",
    "build_decoding_figure_inputs",
    "build_figure_numbers",
    "build_histogram_data",
    "build_schematic_counts",
    "build_score_matrix",
    "load_figure_tables",
]

_SCOPE_LABELS = {
    "EC_baseline": "Eyes closed",
    "EO_baseline": "Eyes open",
    "pooled": "Both eye states",
}
_PANEL_TABLES = {
    "cohort": ("cohort_counts",),
    "workflow": ("schematic_counts",),
    "score": ("chance_summary",),
    "histograms": ("histogram_data",),
    "cloud": ("analysis_summaries", "chance_summary"),
}
_SERIES_NAME = {
    (True, "descriptors"): "matched_eeg",
    (False, "descriptors"): "unmatched_eeg",
    (False, "metadata"): "covariates_only",
}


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
        n_c, aucs = frame["n_children"].to_numpy(float), frame["child_auc"].to_numpy(float)
        frame["guessing_position"] = classify_guessing_position(n_c, aucs)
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
    fits_df = pd.read_parquet(fits_parquet)
    preds_by_key = _group_predictions(pd.read_parquet(predictions_parquet))
    succ = fits_df.loc[fits_df["status"] == "success"].copy()
    summaries = build_analysis_summaries(succ, preds_by_key)
    matrices, chance_rows = {}, []
    n_shuf = int(summary_kwargs.get("n_shuffles", DEFAULT_N_SHUFFLES))
    grp_cols = ["cohort", "target", "matched", "scope", "kind"]
    for idx, ((coh, tgt, mat, sc, kind), grp) in enumerate(succ.groupby(grp_cols, sort=True)):
        is_mat = bool(mat)
        scores, meta = build_score_matrix(grp, preds_by_key, matched=is_mat)
        stem = f"{coh}__{tgt}__{'m' if is_mat else 'u'}__{sc}__{kind}"
        npz_p = write_table("score_matrix", (scores, meta), output_dir / "matrices" / f"{stem}.npz")
        if str(kind) == "descriptors":
            matrices[(str(coh), str(tgt), is_mat, str(sc))] = (scores, meta)
        task = {
            **summary_kwargs,
            "npz_path": npz_p,
            "n_shuffles": n_shuf if str(kind) == "descriptors" else 0,
            "seed": idx,
        }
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
        coverage_fraction=float(summary_kwargs.get("coverage_fraction", DEFAULT_COVERAGE_FRACTION)),
        n_shuffles=n_shuf,
    )
    outputs = [
        ("analysis_summaries", summaries, "analysis_summaries.parquet"),
        ("chance_summary", chance_df, "chance_summary.parquet"),
        ("cohort_counts", cohort, "cohort_counts.json"),
        (
            "histogram_data",
            build_histogram_data(matrices, chance_df, group_specs),
            "histogram_data.json",
        ),
        ("schematic_counts", schematic, "schematic_counts.json"),
    ]
    return {name: write_table(name, obj, output_dir / fname) for name, obj, fname in outputs}


def load_figure_tables(config: Mapping[str, Any]) -> dict[str, Any]:
    """Read each derived table required by ``config['panels']`` once via ``read_table``."""
    needed = {n for p in config["panels"] for n in _PANEL_TABLES.get(str(p["type"]), ())}
    tables = {n: read_table(n, config["paths"][n]) for n in needed if n in config["paths"]}
    if "analysis_summaries" in tables:
        df = tables["analysis_summaries"]
        if "guessing_position" not in df or df["guessing_position"].isna().any():
            df = df.copy()
            n_c, aucs = df["n_children"].to_numpy(float), df["child_auc"].to_numpy(float)
            df["guessing_position"] = classify_guessing_position(n_c, aucs)
            tables["analysis_summaries"] = df
    return tables


def _score_numbers(
    pcfg: Mapping[str, Any], chance_df: pd.DataFrame, src: str
) -> list[dict[str, Any]]:
    pid = str(pcfg["id"])
    scopes = [tuple(s) for s in pcfg.get("scopes", list(_SCOPE_LABELS.items()))]
    idx = chance_df.set_index(["cohort", "target", "matched", "scope", "kind"])
    rows: list[dict[str, Any]] = []
    for spec in pcfg["rows"]:
        coh, tgt, skip = (
            spec.get("cohort"),
            str(spec["target"]),
            set(spec.get("scopes_not_run", ())),
        )
        for c_i, (sc, sc_lbl) in enumerate(scopes):
            if coh is None or sc in skip:
                continue
            for (is_mat, kind), s_name in _SERIES_NAME.items():
                key = (str(coh), tgt, is_mat, sc, kind)
                if key not in idx.index:
                    continue
                hit = idx.loc[key]
                r = (hit.iloc[0] if isinstance(hit, pd.DataFrame) else hit).to_dict()
                if kind != "descriptors":
                    r.update(chance_p95=float("nan"), p_highest=float("nan"), above_chance=False)
                r.update(
                    panel=pid,
                    subpanel=f"{pid}{c_i + 1}",
                    scope=sc,
                    scope_label=sc_lbl,
                    row_label=str(spec["label"]),
                    group_key=str(spec.get("group_key", "")),
                    cohort=str(coh),
                    target=tgt,
                    series=s_name,
                    matched=is_mat,
                    kind=kind,
                    source_file=src,
                )
                rows.append(r)
    return rows


def build_figure_numbers(config: Mapping[str, Any], tables: Mapping[str, Any]) -> pd.DataFrame:
    """Extract the flat audit table of plotted numbers directly from loaded tables."""
    paths, rows = config["paths"], []
    for pcfg in config["panels"]:
        pid, ptype = str(pcfg["id"]), str(pcfg["type"])
        if ptype == "cohort":
            c, src = tables["cohort_counts"], str(paths["cohort_counts"])
            items = (
                ("Children recorded", c["raw_total"]),
                ("Analysed", c["analysed_total"]),
                ("Excluded", c["excluded_total"]),
            )
            rows.extend(
                {"panel": pid, "metric": k, "value": int(v), "source_file": src} for k, v in items
            )
        elif ptype == "workflow":
            src, skip = str(paths["schematic_counts"]), {"source_file", "coverage_fraction"}
            rows.extend(
                {"panel": pid, "metric": k, "value": v, "source_file": src}
                for k, v in tables["schematic_counts"].items()
                if k not in skip
            )
        elif ptype == "score":
            rows.extend(
                _score_numbers(pcfg, tables["chance_summary"], str(paths["chance_summary"]))
            )
        elif ptype == "histograms":
            h_map, src = tables["histogram_data"], str(paths["histogram_data"])
            for i, spec in enumerate(pcfg["groups"]):
                clean = {
                    k: v
                    for k, v in h_map[str(spec["group_key"])].items()
                    if k not in {"labels", "scores"}
                }
                rows.append(
                    {"panel": pid, "subpanel": f"{pid}{i + 1}", **clean, "source_file": src}
                )
        elif ptype == "cloud":
            df, src = tables["analysis_summaries"], str(paths["analysis_summaries"])
            m = (df["target"] == str(pcfg["target"])) & (
                df["kind"] == str(pcfg.get("kind", "descriptors"))
            )
            sub = df.loc[m]
            n_tot = max(1, len(sub))
            for pos in ("inside", "above", "below"):
                cnt = int((sub["guessing_position"] == pos).sum())
                rows.append(
                    {
                        "panel": pid,
                        "metric": f"n_{pos}_guessing",
                        "value": cnt,
                        "pct": round(100.0 * cnt / n_tot, 4),
                        "source_file": src,
                    }
                )
    return pd.DataFrame(rows)
