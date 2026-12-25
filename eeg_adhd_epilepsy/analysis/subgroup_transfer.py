"""All-children winning-analysis subgroup transfer scoring and difference tests."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path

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


def build_complete_pairs(
    winner_preds: pd.DataFrame, by_child: Mapping[int, pd.DataFrame], strata_col: str, target: str
) -> tuple[pd.DataFrame, int]:
    """Extract complete within-stratum matched pairs from one winning fit and ``participants``."""
    cols = ("pair_key", "stratum", "pos_score", "neg_score", "pos_child_id", "neg_child_id")
    n_all, rows = 0, []
    # Use a stratum shared by both partners so children recorded at two ages keep their match.
    for _, grp in winner_preds.groupby(winner_preds["Group"].astype(str).str.strip(), sort=True):
        labels, scores = grp["y_true"].to_numpy(np.int8), grp["y_proba_1"].to_numpy(float)
        if len(grp) != 2 or set(labels.tolist()) != {0, 1} or not np.isfinite(scores).all():
            continue
        n_all += 1
        cids, pi = pd.to_numeric(grp["Group_id"]).astype(int).tolist(), int(labels[1] == 1)
        pos_r, neg_r = by_child[cids[pi]], by_child[cids[1 - pi]]
        if target == "med_adhd_vs_ctrl":
            pos_r = pos_r.loc[pd.to_numeric(pos_r["psychostimulant"]).eq(1)]
        neg_st = neg_r[strata_col].astype(str).str.strip()
        shared = pos_r.loc[pos_r[strata_col].astype(str).str.strip().isin(neg_st)]
        if shared.empty:
            continue
        st = str(select_representative_row(shared)[strata_col]).strip()
        pk, nk = ds._anon_key(cids[pi]), ds._anon_key(cids[1 - pi])
        rows.append((pk, st, float(scores[pi]), float(scores[1 - pi]), pk, nk))
    return pd.DataFrame(rows, columns=cols), n_all - len(rows)


def score_subgroup_transfer(
    pairs: tuple[pd.DataFrame, int], fcfg: Mapping, wm: Mapping, cfg: Mapping
) -> pd.DataFrame:
    """Score one winning all-children matched analysis inside each configured stratum."""
    pairs_df, n_x = pairs
    scope, d, col = str(wm["scope"]), "child", str(fcfg["column"])
    meta_one = pd.DataFrame([dict(wm, kind="descriptors", coverage_frac=1.0)])
    ch_kw = {k: int(cfg[k]) for k in ("seed", "n_shuffles", "max_dropped_pairs")}
    fixed = dict(required_scopes=(scope,), require_balanced_labels=True, coverage_fraction=0.0)
    tail = dict(ba_n_bootstrap=0, max_dropped_rows=0, search_variant=str(wm["search_variant"]))
    base, rows = dict(group_key=str(wm["group_key"]), scope="best", best_scope=scope), []
    for st in map(str, fcfg["strata"]):
        sub = pairs_df.loc[pairs_df["stratum"] == st]
        scores = np.r_[sub["pos_score"], sub["neg_score"]].astype(float)
        cids = np.r_[sub["pos_child_id"], sub["neg_child_id"]].astype(np.int64)
        y_arr = np.r_[np.ones(len(sub), np.int8), np.zeros(len(sub), np.int8)]
        pkeys = np.tile(sub["pair_key"].to_numpy(np.int64), 2)
        coords = {"y": (d, y_arr), "child_id": (d, cids), MATCH_PAIR_COL: (d, pkeys)}
        data = xr.DataArray(scores[None, :], dims=("analysis", d), coords=coords)
        res = ds.summarize_chance({scope: (data, meta_one)}, **fixed, **tail, **ch_kw)
        rows.append(dict(res, **base, factor=col, subgroup=st, n_cross_stratum_pairs=n_x))
    return pd.DataFrame(rows)


def compare_subgroup_aucs(
    pairs_df: pd.DataFrame, scores_df: pd.DataFrame, fcfg: Mapping, cfg: Mapping
) -> pd.DataFrame:
    """Whole-pair stratum-label permutation test for between-stratum AUC differences."""
    strata = [str(s) for s in fcfg["strata"]]
    pos_s, neg_s = pairs_df["pos_score"].to_numpy(float), pairs_df["neg_score"].to_numpy(float)
    n_draws, rng = int(cfg["n_perm"]), np.random.default_rng(int(cfg["seed"]))
    perms = np.vstack([rng.permutation(len(pairs_df)) for _ in range(n_draws)])
    obs_n = dict(zip(scores_df["subgroup"], scores_df["n_pos_best"].astype(int), strict=True))
    obs_auc = dict(zip(scores_df["subgroup"], scores_df["highest_auc"].astype(float), strict=True))
    null_aucs, offset = {}, 0
    for st in strata:
        n_st = obs_n[st]
        sel, offset = perms[:, offset : offset + n_st], offset + n_st
        y_vec = np.r_[np.ones(n_st, np.int8), np.zeros(n_st, np.int8)]
        null_aucs[st] = np.asarray(ranked_auc(np.c_[pos_s[sel], neg_s[sel]], y_vec), float)
    s0, rows = scores_df.iloc[0], []
    mkeys = "group_key cohort target matched best_analysis factor".split()
    head, n_x = (*(s0[k] for k in mkeys), str(s0["best_scope"])), int(s0["n_cross_stratum_pairs"])
    c2 = "scope stratum_a stratum_b n_pairs_a n_pairs_b n_cross_stratum_pairs_excluded"
    cols = [*mkeys, *c2.split(), *"auc_a auc_b diff_obs n_perm p_two_sided_plus1".split()]
    for a, b in combinations(strata, 2):
        diff = float(obs_auc[a] - obs_auc[b])
        ge = int(np.sum(np.abs(null_aucs[a] - null_aucs[b]) >= abs(diff) - 1e-15))
        tail = (obs_auc[a], obs_auc[b], diff, n_draws, float((ge + 1) / (n_draws + 1)))
        rows.append((*head, a, b, obs_n[a], obs_n[b], n_x, *tail))
    return pd.DataFrame(rows, columns=cols)


def build_subgroup_transfer_tables(
    config_path, *, chance_summary_path, fits_parquet, predictions_dir, participants_tsv, output_dir
) -> dict[str, Path]:
    """Score configured winning all-children fits by subgroup and write zero-ID output tables."""
    cfg = load_yaml_config(Path(config_path).expanduser().resolve())
    target, variant = str(cfg["target"]), str(cfg["search_variant"])
    q = f"target == {target!r} and kind == 'descriptors' and matched"
    ch_p, fit_p = Path(chance_summary_path).expanduser(), Path(fits_parquet).expanduser()
    ch = read_table(ch_p, drop_all_empty=False).query(f"{q} and search_variant == {variant!r}")
    fits = read_table(fit_p, drop_all_empty=False).query(f"status == 'success' and {q}")
    parts = read_participants(Path(participants_tsv).expanduser())
    valid = parts.loc[parts["age_group"].astype(str).str.strip() != AGE_EXCLUDED_GROUP]
    by_child = dict(iter(valid.groupby(pd.to_numeric(valid["patient_group_id"]).astype("Int64"))))
    p_root, sc_out, df_out = Path(predictions_dir).expanduser(), [], []
    for item in cfg["cohorts"]:
        coh, gkey = str(item["cohort"]), str(item["group_key"])
        win = ch.loc[(ch["cohort"] == coh) & (ch["scope"] == "best")].iloc[0]
        sc_n, code = str(win["best_scope"]), str(win["best_analysis"]).strip()
        cf = fits.loc[(fits["cohort"] == coh) & (fits["scope"] == sc_n)]
        frow = cf.loc[[ds.analysis_key(r) == code for _, r in cf.iterrows()]].iloc[0]
        kw = dict(cohort=coh, target=target, matched=True, scope=sc_n, kind="descriptors")
        preds = ds.load_cell_predictions(p_root, **kw)[(str(frow["fit"]), str(frow["model"]))]
        wm = dict(frow, group_key=gkey, best_analysis=code, matched=True, search_variant=variant)
        for fcfg in cfg["factors"]:
            pairs = build_complete_pairs(preds, by_child, str(fcfg["column"]), target)
            sc_out.append(sc := score_subgroup_transfer(pairs, fcfg, wm, cfg))
            df_out.append(compare_subgroup_aucs(pairs[0], sc, fcfg, cfg))
    out = Path(output_dir).expanduser().resolve()
    sc_df, df_df = pd.concat(sc_out, ignore_index=True), pd.concat(df_out, ignore_index=True)
    sc_p = write_table(sc_df, out / "subgroup_transfer_scores.parquet")
    df_p = write_table(df_df, out / "subgroup_diff_tests.csv")
    return {"subgroup_transfer_scores": sc_p, "subgroup_diff_tests": df_p}


def main(argv: Sequence[str] | None = None) -> dict[str, Path]:
    """CLI entry point: ``python -m eeg_adhd_epilepsy.analysis.subgroup_transfer``."""
    p = argparse.ArgumentParser(description="Subgroup transfer scoring and AUC tests.")
    flags = "config chance-summary fits-parquet predictions-dir participants-tsv output-dir".split()
    for f in flags:
        p.add_argument(f"--{f}", type=Path, required=True)
    ns = vars(p.parse_args(argv))
    cfg_p, ch_p = ns.pop("config"), ns.pop("chance_summary")
    return build_subgroup_transfer_tables(cfg_p, chance_summary_path=ch_p, **ns)


if __name__ == "__main__":
    main()
