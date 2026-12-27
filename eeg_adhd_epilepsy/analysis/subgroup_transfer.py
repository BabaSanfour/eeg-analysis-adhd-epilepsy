"""All-children winning-analysis subgroup transfer scoring and difference tests."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from coco_pipe.decoding import ranked_auc
from coco_pipe.io import read_table

from eeg_adhd_epilepsy.analysis import decoding_summary as ds
from eeg_adhd_epilepsy.analysis.cohort_summary import select_representative_row
from eeg_adhd_epilepsy.analysis.descriptor_catalog import analysis_key
from eeg_adhd_epilepsy.analysis.utils.stats import summarize_chance
from eeg_adhd_epilepsy.io.bids import read_participants
from eeg_adhd_epilepsy.io.decoding import load_cell_predictions
from eeg_adhd_epilepsy.metadata.patients import AGE_EXCLUDED_GROUP
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.constants import MATCH_PAIR_COL
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config


def build_complete_pairs(
    winner_preds: pd.DataFrame, by_child: Mapping[int, pd.DataFrame], strata_col: str, target: str
) -> tuple[pd.DataFrame, int]:
    """Extract complete within-stratum matched pairs from one winning fit and ``participants``."""
    n_all_pairs, rows = 0, []
    # Use a stratum shared by both partners so children recorded at two ages keep their match.
    for _, group in winner_preds.groupby(winner_preds["Group"].astype(str).str.strip(), sort=True):
        labels, scores = group["y_true"].to_numpy(np.int8), group["y_proba_1"].to_numpy(float)
        if len(group) != 2 or set(labels.tolist()) != {0, 1} or not np.isfinite(scores).all():
            continue
        n_all_pairs += 1
        child_ids = pd.to_numeric(group["Group_id"]).astype(int).tolist()
        pos_idx = int(labels[1] == 1)
        pos_rows, neg_rows = by_child[child_ids[pos_idx]], by_child[child_ids[1 - pos_idx]]
        if target == "med_adhd_vs_ctrl":
            pos_rows = pos_rows.loc[pd.to_numeric(pos_rows["psychostimulant"]).eq(1)]
        neg_strata = neg_rows[strata_col].astype(str).str.strip()
        shared = pos_rows.loc[pos_rows[strata_col].astype(str).str.strip().isin(neg_strata)]
        if shared.empty:
            continue
        row = {
            "pair_key": ds._anon_key(child_ids[pos_idx]),
            "stratum": str(select_representative_row(shared)[strata_col]).strip(),
            "pos_score": float(scores[pos_idx]),
            "neg_score": float(scores[1 - pos_idx]),
            "neg_child_id": ds._anon_key(child_ids[1 - pos_idx]),
        }
        rows.append(row)
    pairs_df = pd.DataFrame(rows)
    if strata_col == "sex" and not pairs_df.empty:
        pairs_df["stratum"] = pairs_df["stratum"].replace({"F": "girls", "M": "boys"})
    return pairs_df, n_all_pairs - len(rows)


def score_subgroup_transfer(
    stratum_pairs: tuple[pd.DataFrame, int],
    factor_cfg: Mapping[str, Any],
    winner_meta: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Score one winning all-children matched analysis inside each configured stratum."""
    pairs_df, n_cross = stratum_pairs
    scope, strata_col = str(winner_meta["scope"]), str(factor_cfg["column"])
    meta_one = pd.DataFrame([{**winner_meta, "kind": "descriptors", "coverage_frac": 1.0}])
    extra = {
        "group_key": str(winner_meta["group_key"]),
        "scope": "best",
        "best_scope": scope,
        "factor": strata_col,
        "n_cross_stratum_pairs": n_cross,
    }
    rows: list[dict[str, Any]] = []
    for stratum in map(str, factor_cfg["strata"]):
        sub = pairs_df.loc[pairs_df["stratum"] == stratum]
        scores = np.r_[sub["pos_score"], sub["neg_score"]].astype(float)
        child_ids = np.r_[sub["pair_key"], sub["neg_child_id"]].astype(np.int64)
        y_arr = np.r_[np.ones(len(sub), np.int8), np.zeros(len(sub), np.int8)]
        pair_keys = np.tile(sub["pair_key"].to_numpy(np.int64), 2)
        dim = "child"
        coords = {"y": (dim, y_arr), "child_id": (dim, child_ids), MATCH_PAIR_COL: (dim, pair_keys)}
        data = xr.DataArray(scores[None, :], dims=("analysis", dim), coords=coords)
        result = summarize_chance(
            {scope: (data, meta_one)},
            required_scopes=(scope,),
            require_balanced_labels=True,
            coverage_fraction=0.0,
            ba_n_bootstrap=0,
            max_dropped_rows=0,
            search_variant=str(winner_meta["search_variant"]),
            seed=int(cfg["seed"]),
            n_shuffles=int(cfg["n_shuffles"]),
            max_dropped_pairs=int(cfg["max_dropped_pairs"]),
        )
        rows.append({**result, **extra, "subgroup": stratum})
    return pd.DataFrame(rows)


def compare_subgroup_aucs(
    pairs_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    factor_cfg: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Whole-pair stratum-label permutation test for between-stratum AUC differences."""
    strata = [str(label) for label in factor_cfg["strata"]]
    pos_arr, neg_arr = pairs_df["pos_score"].to_numpy(float), pairs_df["neg_score"].to_numpy(float)
    n_draws, rng = int(cfg["n_perm"]), np.random.default_rng(int(cfg["seed"]))
    perms = np.vstack([rng.permutation(len(pairs_df)) for _ in range(n_draws)])
    obs_n = dict(zip(scores_df["subgroup"], scores_df["n_pos_best"].astype(int), strict=True))
    obs_auc = dict(zip(scores_df["subgroup"], scores_df["highest_auc"].astype(float), strict=True))
    null_aucs, offset = {}, 0
    for stratum in sorted(strata):  # Alphabetical draw order keeps published permutation p values.
        n_stratum = obs_n[stratum]
        sel, offset = perms[:, offset : offset + n_stratum], offset + n_stratum
        y_vec = np.r_[np.ones(n_stratum, np.int8), np.zeros(n_stratum, np.int8)]
        null_aucs[stratum] = np.asarray(ranked_auc(np.c_[pos_arr[sel], neg_arr[sel]], y_vec), float)
    first, rows = scores_df.iloc[0], []
    meta_cols = ("group_key", "cohort", "target", "matched", "best_analysis", "factor")
    base = {col: first[col] for col in meta_cols}
    for stratum_a, stratum_b in combinations(strata, 2):
        diff_obs = float(obs_auc[stratum_a] - obs_auc[stratum_b])
        diff_null = null_aucs[stratum_a] - null_aucs[stratum_b]
        count_ge = int(np.sum(np.abs(diff_null) >= abs(diff_obs) - 1e-15))
        row = {
            **base,
            "scope": str(first["best_scope"]),
            "stratum_a": stratum_a,
            "stratum_b": stratum_b,
            "n_pairs_a": obs_n[stratum_a],
            "n_pairs_b": obs_n[stratum_b],
            "n_cross_stratum_pairs_excluded": int(first["n_cross_stratum_pairs"]),
            "auc_a": obs_auc[stratum_a],
            "auc_b": obs_auc[stratum_b],
            "diff_obs": diff_obs,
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
    base_query = f"target == {target!r} and kind == 'descriptors' and matched"
    chance_raw = read_table(Path(chance_summary_path).expanduser(), drop_all_empty=False)
    chance_df = chance_raw.query(f"{base_query} and search_variant == {variant!r}")
    fits_raw = read_table(Path(fits_parquet).expanduser(), drop_all_empty=False)
    fits_ok = fits_raw.query(f"status == 'success' and {base_query}")
    parts = read_participants(Path(participants_tsv).expanduser())
    valid = parts.loc[parts["age_group"].astype(str).str.strip() != AGE_EXCLUDED_GROUP]
    by_child = dict(iter(valid.groupby(pd.to_numeric(valid["patient_group_id"]).astype("Int64"))))
    preds_root, score_tables, diff_tables = Path(predictions_dir).expanduser(), [], []
    for item in cfg["cohorts"]:
        cohort, group_key = str(item["cohort"]), str(item["group_key"])
        winner = chance_df.query("cohort == @cohort and scope == 'best'").iloc[0]
        scope, code = str(winner["best_scope"]), str(winner["best_analysis"]).strip()
        cohort_fits = fits_ok.query("cohort == @cohort and scope == @scope")
        key_mask = [analysis_key(row) == code for _, row in cohort_fits.iterrows()]
        fit_row = cohort_fits.loc[key_mask].iloc[0]
        preds = load_cell_predictions(
            preds_root, cohort=cohort, target=target, matched=True, scope=scope, kind="descriptors"
        )[(str(fit_row["fit"]), str(fit_row["model"]))]
        winner_meta = dict(
            fit_row, group_key=group_key, best_analysis=code, matched=True, search_variant=variant
        )
        for factor_cfg in cfg["factors"]:
            pairs = build_complete_pairs(preds, by_child, str(factor_cfg["column"]), target)
            score_tables.append(
                scores_df := score_subgroup_transfer(pairs, factor_cfg, winner_meta, cfg)
            )
            diff_tables.append(compare_subgroup_aucs(pairs[0], scores_df, factor_cfg, cfg))
    out_dir = Path(output_dir).expanduser().resolve()
    scores_all = pd.concat(score_tables, ignore_index=True)
    diffs_all = pd.concat(diff_tables, ignore_index=True)
    scores_path = write_table(scores_all, out_dir / "subgroup_transfer_scores.parquet")
    diffs_path = write_table(diffs_all, out_dir / "subgroup_diff_tests.csv")
    return {"subgroup_transfer_scores": scores_path, "subgroup_diff_tests": diffs_path}


def main(argv: Sequence[str] | None = None) -> dict[str, Path]:
    """CLI entry point: ``python -m eeg_adhd_epilepsy.analysis.subgroup_transfer``."""
    parser = argparse.ArgumentParser(description="Subgroup transfer scoring and AUC tests.")
    flags = "config chance-summary fits-parquet predictions-dir participants-tsv output-dir".split()
    for flag in flags:
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = dict(vars(parser.parse_args(argv)))
    args["chance_summary_path"] = args.pop("chance_summary")
    return build_subgroup_transfer_tables(args.pop("config"), **args)


if __name__ == "__main__":
    main()
