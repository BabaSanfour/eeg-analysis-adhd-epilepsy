"""All-children winning-analysis subgroup transfer scoring and difference tests."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from coco_pipe.io import read_table

from eeg_adhd_epilepsy.analysis import decoding_summary as ds
from eeg_adhd_epilepsy.analysis.cohort_summary import select_representative_row
from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL
from eeg_adhd_epilepsy.analysis.utils.ensemble import ranked_auc
from eeg_adhd_epilepsy.io.bids import read_participants
from eeg_adhd_epilepsy.metadata.patients import AGE_EXCLUDED_GROUP
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = (
    "build_complete_pairs build_subgroup_transfer_tables compare_subgroup_aucs "
    "main score_subgroup_transfer"
).split()

_SEX_LABELS = {"F": "girls", "M": "boys"}
_PREFIX = ("group_key", "cohort", "target", "matched", "scope", "best_analysis")
_RESULT_COLS = (
    "highest_auc n_pos_best n_neg_best n_children_best "
    "counts_label chance_p95 p_highest above_chance"
).split()


def build_complete_pairs(
    winner_preds: pd.DataFrame, by_child: Mapping[int, pd.DataFrame], strata_col: str, target: str
) -> tuple[pd.DataFrame, float, int, int]:
    """Extract complete within-stratum matched pairs from one winning fit and ``participants``."""
    pos_all, neg_all, pair_rows = [], [], []
    # Use a stratum shared by both partners so children recorded at two ages keep their match.
    for _, grp in winner_preds.groupby(winner_preds["Group"].astype(str).str.strip(), sort=True):
        labels, scores = grp["y_true"].to_numpy(np.int8), grp["y_proba_1"].to_numpy(float)
        if len(grp) != 2 or set(labels.tolist()) != {0, 1} or not np.isfinite(scores).all():
            continue
        cids = pd.to_numeric(grp["Group_id"]).astype(int).tolist()
        pos_idx = int(labels[1] == 1)
        pos_id, neg_id = cids[pos_idx], cids[1 - pos_idx]
        pos_sc, neg_sc = float(scores[pos_idx]), float(scores[1 - pos_idx])
        pos_all.append(pos_sc)
        neg_all.append(neg_sc)
        pos_rows, neg_rows = by_child[pos_id], by_child[neg_id]
        if target == "med_adhd_vs_ctrl":
            pos_rows = pos_rows.loc[pd.to_numeric(pos_rows["psychostimulant"]).eq(1)]
        neg_strata = neg_rows[strata_col].astype(str).str.strip()
        shared = pos_rows.loc[pos_rows[strata_col].astype(str).str.strip().isin(neg_strata)]
        if shared.empty:
            continue
        token = str(select_representative_row(shared)[strata_col]).strip()
        stratum = _SEX_LABELS[token] if strata_col == "sex" else token
        pos_key = ds._anon_key(pos_id)
        row = dict(pair_key=pos_key, stratum=stratum, pos_score=pos_sc, neg_score=neg_sc)
        pair_rows.append(row | dict(pos_child_id=pos_key, neg_child_id=ds._anon_key(neg_id)))
    all_y = np.r_[np.ones(len(pos_all), np.int8), np.zeros(len(pos_all), np.int8)]
    auc_all = float(ranked_auc(np.r_[pos_all, neg_all], all_y))
    return pd.DataFrame(pair_rows), auc_all, len(pos_all), len(pos_all) - len(pair_rows)


def score_subgroup_transfer(
    stratum_pairs: tuple[pd.DataFrame, float, int, int],
    factor_cfg: Mapping[str, Any],
    winner_meta: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Score one winning all-children matched analysis inside each configured stratum."""
    pairs_df, auc_all, n_pairs_all, n_cross = stratum_pairs
    scope = str(winner_meta["scope"])
    meta_one = pd.DataFrame([{**winner_meta, "kind": "descriptors", "coverage_frac": 1.0}])
    ch_kw: dict[str, Any] = {
        "required_scopes": (scope,),
        "require_balanced_labels": True,
        "coverage_fraction": 0.0,
        "ba_n_bootstrap": 0,
        "max_dropped_rows": 0,
        "seed": int(cfg["seed"]),
        "n_shuffles": int(cfg["n_shuffles"]),
        "max_dropped_pairs": int(cfg["max_dropped_pairs"]),
    }
    base: dict[str, Any] = {
        **{key: winner_meta[key] for key in _PREFIX[:4]},
        "scope": "best",
        "best_scope": scope,
        "kind": "descriptors",
        "search_variant": str(winner_meta["search_variant"]),
        "best_analysis": str(winner_meta["best_analysis"]),
        "factor": str(factor_cfg["column"]),
    }
    tail = dict(auc_all_children=auc_all, n_pairs_all=n_pairs_all, n_cross_stratum_pairs=n_cross)
    rows: list[dict[str, Any]] = []
    for stratum in map(str, factor_cfg["strata"]):
        sub = pairs_df.loc[pairs_df["stratum"] == stratum]
        scores = np.r_[sub["pos_score"].to_numpy(float), sub["neg_score"].to_numpy(float)]
        cids = np.r_[sub["pos_child_id"].to_numpy(np.int64), sub["neg_child_id"].to_numpy(np.int64)]
        y_arr = np.r_[np.ones(len(sub), np.int8), np.zeros(len(sub), np.int8)]
        pkeys, dim = np.tile(sub["pair_key"].to_numpy(np.int64), 2), "child"
        coords = {"y": (dim, y_arr), "child_id": (dim, cids), MATCH_PAIR_COL: (dim, pkeys)}
        data = xr.DataArray(scores[None, :], dims=("analysis", dim), coords=coords)
        res = ds.summarize_chance({scope: (data, meta_one)}, **ch_kw)
        rows.append(base | {"subgroup": stratum} | {col: res[col] for col in _RESULT_COLS} | tail)
    return pd.DataFrame(rows)


def compare_subgroup_aucs(
    stratum_pairs: tuple[pd.DataFrame, float, int, int],
    factor_cfg: Mapping[str, Any],
    winner_meta: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Whole-pair stratum-label permutation test for between-stratum AUC differences."""
    pairs_df, auc_all, n_pairs_all, n_cross = stratum_pairs
    pos_s, neg_s = pairs_df["pos_score"].to_numpy(float), pairs_df["neg_score"].to_numpy(float)
    labels = pairs_df["stratum"].astype(str).to_numpy()
    n_pool, strata, n_draws = len(labels), sorted(set(labels.tolist())), int(cfg["n_perm"])
    rng = np.random.default_rng(int(cfg["seed"]))
    perms = np.vstack([rng.permutation(n_pool) for _ in range(n_draws)])
    obs_n, obs_auc, null_aucs, offset = {}, {}, {}, 0
    for stratum in strata:
        mask = labels == stratum
        obs_n[stratum] = n_st = int(np.sum(mask))
        y_vec = np.r_[np.ones(n_st, np.int8), np.zeros(n_st, np.int8)]
        obs_auc[stratum] = float(ranked_auc(np.r_[pos_s[mask], neg_s[mask]], y_vec))
        sel = perms[:, offset : offset + n_st]
        offset += n_st
        null_aucs[stratum] = np.asarray(ranked_auc(np.c_[pos_s[sel], neg_s[sel]], y_vec), float)
    strata_col, rows = str(factor_cfg["column"]), []
    for item in factor_cfg["contrasts"]:
        st_a, st_b = str(item["stratum_a"]), str(item["stratum_b"])
        diff_obs = float(obs_auc[st_a] - obs_auc[st_b])
        diff_null = null_aucs[st_a] - null_aucs[st_b]
        count_ge = int(np.sum(np.abs(diff_null) >= abs(diff_obs) - 1e-15))
        p025, p975 = (float(val) for val in np.percentile(diff_null, [2.5, 97.5]))
        row: dict[str, Any] = {
            **{key: winner_meta[key] for key in _PREFIX},
            "auc_all_children": auc_all,
            "n_pairs_all": n_pairs_all,
            "contrast": str(item["name"]),
            "factor": strata_col,
            "stratum_a": st_a,
            "stratum_b": st_b,
            "n_pairs_a": obs_n[st_a],
            "n_pairs_b": obs_n[st_b],
            "n_pairs_pool": n_pool,
            "n_cross_stratum_pairs_excluded": n_cross,
            "auc_a": obs_auc[st_a],
            "auc_b": obs_auc[st_b],
            "diff_obs": diff_obs,
            "null_diff_mean": float(np.mean(diff_null)),
            "null_diff_p025": p025,
            "null_diff_p975": p975,
            "count_abs_ge": count_ge,
            "n_perm": n_draws,
            "p_two_sided_plus1": float((count_ge + 1) / (n_draws + 1)),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def build_subgroup_transfer_tables(
    config_path: str | Path,
    *,
    chance_summary_path: str | Path,
    fits_parquet: str | Path,
    predictions_dir: str | Path,
    participants_tsv: str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Score configured winning all-children fits by subgroup and write zero-ID output tables."""
    cfg = load_yaml_config(Path(config_path).expanduser().resolve())
    target, variant = str(cfg["target"]), str(cfg["search_variant"])
    base_q = f"target == {target!r} and kind == 'descriptors' and matched"
    ch_raw = read_table(Path(chance_summary_path).expanduser(), drop_all_empty=False)
    ch_df = ch_raw.query(f"{base_q} and search_variant == {variant!r}")
    fits_raw = read_table(Path(fits_parquet).expanduser(), drop_all_empty=False)
    fits_ok = fits_raw.query(f"status == 'success' and {base_q}")
    parts = read_participants(Path(participants_tsv).expanduser())
    valid = parts.loc[parts["age_group"].astype(str).str.strip() != AGE_EXCLUDED_GROUP]
    by_child = dict(iter(valid.groupby(pd.to_numeric(valid["patient_group_id"]).astype("Int64"))))
    preds_root, sc_out, df_out = Path(predictions_dir).expanduser(), [], []
    for item in cfg["cohorts"]:
        cohort, group_key = str(item["cohort"]), str(item["group_key"])
        win = ch_df.loc[(ch_df["cohort"] == cohort) & (ch_df["scope"] == "best")].iloc[0]
        scope, code = str(win["best_scope"]), str(win["best_analysis"]).strip()
        cfits = fits_ok.loc[(fits_ok["cohort"] == cohort) & (fits_ok["scope"] == scope)]
        fit_row = cfits.loc[[ds.analysis_key(row) == code for _, row in cfits.iterrows()]].iloc[0]
        preds = ds.load_cell_predictions(
            preds_root, cohort=cohort, target=target, matched=True, scope=scope, kind="descriptors"
        )[(str(fit_row["fit"]), str(fit_row["model"]))]
        wmeta = {**fit_row, "group_key": group_key, "best_analysis": code, "matched": True}
        wmeta["search_variant"] = variant
        for fcfg in cfg["factors"]:
            pairs = build_complete_pairs(preds, by_child, str(fcfg["column"]), target)
            sc_out.append(score_subgroup_transfer(pairs, fcfg, wmeta, cfg))
            df_out.append(compare_subgroup_aucs(pairs, fcfg, wmeta, cfg))
    out = Path(output_dir).expanduser().resolve()
    sc_df, df_df = pd.concat(sc_out, ignore_index=True), pd.concat(df_out, ignore_index=True)
    return {
        "subgroup_transfer_scores": write_table(sc_df, out / "subgroup_transfer_scores.parquet"),
        "subgroup_diff_tests": write_table(df_df, out / "subgroup_diff_tests.csv"),
    }


def main(argv: Sequence[str] | None = None) -> dict[str, Path]:
    """CLI entry point: ``python -m eeg_adhd_epilepsy.analysis.subgroup_transfer``."""
    parser = argparse.ArgumentParser(description="Subgroup transfer scoring and AUC tests.")
    flags = "config chance-summary fits-parquet predictions-dir participants-tsv output-dir".split()
    for flag in flags:
        parser.add_argument(f"--{flag}", type=Path, required=True)
    ns = dict(vars(parser.parse_args(argv)))
    ns["chance_summary_path"] = ns.pop("chance_summary")
    return build_subgroup_transfer_tables(ns.pop("config"), **ns)


if __name__ == "__main__":
    main()
