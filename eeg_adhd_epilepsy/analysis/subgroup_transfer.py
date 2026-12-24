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

_Pairs = tuple[pd.DataFrame, float, int, int]
_PREFIX = ("group_key", "cohort", "target", "matched", "scope", "best_analysis")
_SEX = {"F": "girls", "M": "boys"}
_PAIR_COLS = "pair_key stratum pos_score neg_score pos_child_id neg_child_id".split()
_RES_COLS = (
    *"highest_auc n_pos_best n_neg_best n_children_best counts_label".split(),
    *"chance_p95 p_highest above_chance".split(),
)
_SCORE_COLS = [
    *"group_key cohort target matched scope best_scope kind search_variant best_analysis".split(),
    *"factor subgroup".split(),
    *_RES_COLS,
    *"auc_all_children n_pairs_all n_cross_stratum_pairs".split(),
]
_DIFF_COLS = [
    *_PREFIX,
    *"auc_all_children n_pairs_all contrast factor stratum_a stratum_b n_pairs_a n_pairs_b "
    "n_pairs_pool n_cross_stratum_pairs_excluded auc_a auc_b diff_obs null_diff_mean "
    "null_diff_p025 null_diff_p975 count_abs_ge n_perm p_two_sided_plus1".split(),
]


def build_complete_pairs(
    winner_preds: pd.DataFrame,
    metadata: pd.DataFrame,
    strata_col: str,
    target: str = "med_adhd_vs_ctrl",
) -> _Pairs:
    """Extract complete within-stratum matched pairs from one winning fit and ``participants``."""
    preds = winner_preds.assign(_cid=pd.to_numeric(winner_preds["Group_id"]).astype(int))
    complete = []
    for _, grp in preds.groupby(preds["Group"].astype(str).str.strip(), sort=True):
        ys, ss = grp["y_true"].to_numpy(np.int8), grp["y_proba_1"].to_numpy(float)
        if len(grp) == 2 and {int(ys[0]), int(ys[1])} == {0, 1} and np.isfinite(ss).all():
            cs, p = grp["_cid"].tolist(), (0 if ys[0] == 1 else 1)
            complete.append((ds._anon_key(cs[p]), cs[p], cs[1 - p], float(ss[p]), float(ss[1 - p])))
    n_all, s_all = len(complete), np.r_[[r[3] for r in complete], [r[4] for r in complete]]
    auc_all = float(ranked_auc(s_all, np.r_[np.ones(n_all, np.int8), np.zeros(n_all, np.int8)]))
    valid = metadata.loc[metadata["age_group"].astype(str).str.strip() != AGE_EXCLUDED_GROUP]
    valid = valid.assign(_st=valid[strata_col].astype(str).str.strip())
    grouped = dict(iter(valid.groupby(pd.to_numeric(valid["patient_group_id"]).astype("Int64"))))

    # Use a stratum shared by both partners so children recorded at two ages keep their match.
    def _pair_stratum(pos_c: int, neg_c: int) -> str | None:
        p_r, n_r = grouped[pos_c], grouped[neg_c]
        if target == "med_adhd_vs_ctrl":
            p_r = p_r.loc[pd.to_numeric(p_r["psychostimulant"]).eq(1)]
        shared = p_r.loc[p_r["_st"].isin(n_r["_st"])]
        if shared.empty:
            return None
        tok = str(select_representative_row(shared)["_st"])
        return _SEX[tok] if strata_col == "sex" else tok

    pair_rows = [
        (pkey, st, pos_s, neg_s, ds._anon_key(pos_c), ds._anon_key(neg_c))
        for pkey, pos_c, neg_c, pos_s, neg_s in complete
        if (st := _pair_stratum(pos_c, neg_c)) is not None
    ]
    return pd.DataFrame(pair_rows, columns=_PAIR_COLS), auc_all, n_all, n_all - len(pair_rows)


def score_subgroup_transfer(
    stratum_pairs: _Pairs,
    strata_col: str,
    strata_order: Sequence[str],
    winner_meta: Mapping[str, Any],
    *,
    n_shuffles: int = 1000,
    seed: int = 0,
    max_dropped_pairs: int = 0,
) -> pd.DataFrame:
    """Score one winning all-children matched analysis inside each configured stratum."""
    pairs_df, auc_all, n_pairs_all, n_cross = stratum_pairs
    scope, sv = str(winner_meta["scope"]), str(winner_meta["search_variant"])
    head = [winner_meta[k] for k in ("group_key", "cohort", "target", "matched")]
    head += ["best", scope, "descriptors", sv, str(winner_meta["best_analysis"])]
    parts = str(winner_meta["best_analysis"]).split("|")
    m_row = {**winner_meta, "kind": "descriptors", "coverage_frac": 1.0}
    meta_1 = pd.DataFrame([m_row | dict(zip(ds.ANALYSIS_KEY_COLS, parts, strict=True))])
    ch_kw = dict(coverage_fraction=0.0, ba_n_bootstrap=0, max_dropped_rows=0, seed=int(seed))
    ch_kw |= dict(n_shuffles=int(n_shuffles), max_dropped_pairs=int(max_dropped_pairs))
    tail, rows = [auc_all, n_pairs_all, n_cross], []
    for st in map(str, strata_order):
        sp = pairs_df.loc[pairs_df["stratum"] == st]
        s_v = np.r_[sp["pos_score"].to_numpy(float), sp["neg_score"].to_numpy(float)]
        c_v = np.r_[sp["pos_child_id"].to_numpy(np.int64), sp["neg_child_id"].to_numpy(np.int64)]
        y_v = np.r_[np.ones(len(sp), np.int8), np.zeros(len(sp), np.int8)]
        p_v = np.tile(sp["pair_key"].to_numpy(np.int64), 2)
        coords = {"y": ("child", y_v), "child_id": ("child", c_v), MATCH_PAIR_COL: ("child", p_v)}
        da = xr.DataArray(s_v[None, :], dims=("analysis", "child"), coords=coords)
        res = ds.summarize_chance(
            {scope: (da, meta_1)}, required_scopes=(scope,), require_balanced_labels=True, **ch_kw
        )
        rows.append(head + [strata_col, st] + [res[c] for c in _RES_COLS] + tail)
    return pd.DataFrame(rows, columns=_SCORE_COLS)


def compare_subgroup_aucs(
    stratum_pairs: _Pairs,
    strata_col: str,
    contrasts: Sequence[Mapping[str, Any]],
    winner_meta: Mapping[str, Any],
    *,
    n_perm: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Whole-pair stratum-label permutation test for between-stratum AUC differences."""
    pairs_df, auc_all, n_pairs_all, n_cross = stratum_pairs
    pos_a, neg_a = pairs_df["pos_score"].to_numpy(float), pairs_df["neg_score"].to_numpy(float)
    lbl_a = pairs_df["stratum"].astype(str).to_numpy()
    n_pool, strata, n_p = len(lbl_a), sorted(set(lbl_a.tolist())), int(n_perm)
    rng = np.random.default_rng(int(seed))
    perms = np.vstack([rng.permutation(n_pool) for _ in range(n_p)])
    obs_n, obs_auc, null_aucs, offset = {}, {}, {}, 0
    for st in strata:
        mask = lbl_a == st
        k = int(np.sum(mask))
        obs_n[st], y_k = k, np.r_[np.ones(k, np.int8), np.zeros(k, np.int8)]
        obs_auc[st] = float(ranked_auc(np.r_[pos_a[mask], neg_a[mask]], y_k))
        sel = perms[:, offset : offset + k]
        offset += k
        null_aucs[st] = np.asarray(ranked_auc(np.c_[pos_a[sel], neg_a[sel]], y_k), dtype=float)
    head, rows = [winner_meta[k] for k in _PREFIX] + [auc_all, n_pairs_all], []
    for item in contrasts:
        cname, st_a, st_b = str(item["name"]), str(item["stratum_a"]), str(item["stratum_b"])
        d_obs, d_null = float(obs_auc[st_a] - obs_auc[st_b]), null_aucs[st_a] - null_aucs[st_b]
        cnt = int(np.sum(np.abs(d_null) >= abs(d_obs) - 1e-15))
        p025, p975 = (float(x) for x in np.percentile(d_null, [2.5, 97.5]))
        meta_v = [cname, strata_col, st_a, st_b, obs_n[st_a], obs_n[st_b], n_pool, n_cross]
        stat_v = [obs_auc[st_a], obs_auc[st_b], d_obs, float(np.mean(d_null)), p025, p975]
        rows.append(head + meta_v + stat_v + [cnt, n_p, float((cnt + 1) / (n_p + 1))])
    return pd.DataFrame(rows, columns=_DIFF_COLS)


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
    tgt, sv, seed = str(cfg["target"]), str(cfg["search_variant"]), int(cfg["seed"])
    bq = f"target == {tgt!r} and kind == 'descriptors' and matched"
    ch_p, f_p = Path(chance_summary_path).expanduser(), Path(fits_parquet).expanduser()
    ch = read_table(ch_p, drop_all_empty=False).query(f"{bq} and search_variant == {sv!r}")
    fits_ok = read_table(f_p, drop_all_empty=False).query(f"status == 'success' and {bq}")
    participants = read_participants(Path(participants_tsv).expanduser())
    preds_root, s_frames, d_frames = Path(predictions_dir).expanduser(), [], []
    s_kw = dict(n_shuffles=int(cfg["n_shuffles"]), max_dropped_pairs=int(cfg["max_dropped_pairs"]))
    s_kw["seed"], d_kw = seed, dict(n_perm=int(cfg["n_perm"]), seed=seed)
    for item in cfg["cohorts"]:
        coh, gkey = str(item["cohort"]), str(item["group_key"])
        win = ch.loc[(ch["cohort"] == coh) & (ch["scope"] == "best")].iloc[0]
        scope, code = str(win["best_scope"]), str(win["best_analysis"]).strip()
        cf = fits_ok.loc[(fits_ok["cohort"] == coh) & (fits_ok["scope"] == scope)]
        frow = cf.loc[[ds.analysis_key(r) == code for _, r in cf.iterrows()]].iloc[0]
        preds = ds.load_cell_predictions(
            preds_root, cohort=coh, target=tgt, matched=True, scope=scope, kind="descriptors"
        )[(str(frow["fit"]), str(frow["model"]))]
        wm = dict(zip(_PREFIX, (gkey, coh, tgt, True, scope, code), strict=True), search_variant=sv)
        for fcfg in cfg["factors"]:
            col = str(fcfg["column"])
            sp = build_complete_pairs(preds, participants, col, target=tgt)
            s_frames.append(score_subgroup_transfer(sp, col, fcfg["strata"], wm, **s_kw))
            d_frames.append(compare_subgroup_aucs(sp, col, fcfg["contrasts"], wm, **d_kw))
    out = Path(output_dir).expanduser().resolve()
    s_df, d_df = pd.concat(s_frames, ignore_index=True), pd.concat(d_frames, ignore_index=True)
    return {
        "subgroup_transfer_scores": write_table(s_df, out / "subgroup_transfer_scores.parquet"),
        "subgroup_diff_tests": write_table(d_df, out / "subgroup_diff_tests.csv"),
    }


def main(argv: Sequence[str] | None = None) -> dict[str, Path]:
    """CLI entry point: ``python -m eeg_adhd_epilepsy.analysis.subgroup_transfer``."""
    p = argparse.ArgumentParser(description="Subgroup transfer scoring and AUC difference tests.")
    flags = "config chance-summary fits-parquet predictions-dir participants-tsv output-dir".split()
    for flag in flags:
        p.add_argument(f"--{flag}", type=Path, required=True)
    a = p.parse_args(argv)
    keys = "fits_parquet predictions_dir participants_tsv output_dir".split()
    return build_subgroup_transfer_tables(
        a.config, chance_summary_path=a.chance_summary, **{k: getattr(a, k) for k in keys}
    )


if __name__ == "__main__":
    main()
