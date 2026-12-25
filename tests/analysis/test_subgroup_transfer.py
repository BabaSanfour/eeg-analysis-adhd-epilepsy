"""Wrong-number tests for subgroup transfer scoring and permutation difference tests."""

from __future__ import annotations

import pandas as pd
import pytest

from eeg_adhd_epilepsy.analysis import subgroup_transfer as st


@pytest.mark.unit
def test_subgroup_transfer_longitudinal_aucs_and_diffs():
    # Exact AUCs: F 13/16=0.8125, M 10/16=0.625, 5-8 16/16=1.0, 9-12 7/16=0.4375.
    sexes, ages = ("F",) * 4 + ("M",) * 4, ("5-8",) * 3 + ("9-12", "5-8") + ("9-12",) * 3
    pos_s = (0.95, 0.85, 0.75, 0.30, 0.90, 0.80, 0.50, 0.10)
    neg_s = (0.45, 0.35, 0.25, 0.60, 0.55, 0.70, 0.40, 0.20)
    preds, parts = [], [(100, 6.0, "9-12", "F", 0), (203, 7.0, "5-8", "F", 0)]
    for i, (s, a, pv, nv) in enumerate(zip(sexes, ages, pos_s, neg_s, strict=True)):
        yr = 7.0 if a == "5-8" else 10.5
        preds += [(f"p{i}", str(100 + i), 1, pv), (f"p{i}", str(200 + i), 0, nv)]
        parts += [(100 + i, yr, a, s, 1), (200 + i, yr, a, s, 0)]
    pred_df = pd.DataFrame(preds, columns="Group Group_id y_true y_proba_1".split())
    pcols = "patient_group_id age age_group sex psychostimulant".split()
    by_child = dict(iter(pd.DataFrame(parts, columns=pcols).groupby("patient_group_id")))
    wkeys = "group_key cohort target scope search_variant variant representation analysis_mode"
    wkeys += " unit_name selection_mode reduction_mode model"
    wvals = "all c1 med_adhd_vs_ctrl pooled all base recording descriptor"
    wvals += " lziv_complexity baseline all_dimensions logreg"
    wmeta = {**dict(zip(wkeys.split(), wvals.split(), strict=True)), "matched": True}
    cfg = {"n_shuffles": 20, "n_perm": 20, "seed": 0, "max_dropped_pairs": 0}
    sc_l, df_l = [], []
    for col, strata in (("sex", ["girls", "boys"]), ("age_group", ["5-8", "9-12"])):
        pairs = st.build_complete_pairs(pred_df, by_child, col, wmeta["target"])
        sc = st.score_subgroup_transfer(pairs, {"column": col, "strata": strata}, wmeta, cfg)
        sc_l.append(sc)
        df_l.append(st.compare_subgroup_aucs(pairs[0], sc, {"column": col, "strata": strata}, cfg))
    sc, df = pd.concat(sc_l, ignore_index=True), pd.concat(df_l, ignore_index=True)
    ids = {"participant_id", "patient_group_id", "subject", "child_id", "match_pair"}
    assert not (ids & (set(sc) | set(df))) and sc["n_cross_stratum_pairs"].eq(0).all()
    assert sc["subgroup"].tolist() == ["girls", "boys", "5-8", "9-12"]
    assert sc["highest_auc"].tolist() == pytest.approx([0.8125, 0.625, 1.0, 0.4375])
    assert df["diff_obs"].tolist() == pytest.approx([0.1875, 0.5625])
    assert df["p_two_sided_plus1"].tolist() == pytest.approx([10 / 21, 3 / 21])
    assert sc["p_highest"].between(0, 1).all()
