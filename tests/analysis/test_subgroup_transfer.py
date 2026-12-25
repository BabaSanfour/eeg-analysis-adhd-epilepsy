"""Wrong-number tests for subgroup transfer scoring and permutation difference tests."""

from __future__ import annotations

import pandas as pd
import pytest

from eeg_adhd_epilepsy.analysis.subgroup_transfer import main as subgroup_transfer_main
from eeg_adhd_epilepsy.utils.artifacts import write_table


@pytest.mark.unit
def test_subgroup_transfer_end_to_end_longitudinal_and_diff_parity(tmp_path):
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text(
        "target: med_adhd_vs_ctrl\nsearch_variant: all\nn_shuffles: 20\nn_perm: 20\nseed: 0\n"
        "max_dropped_pairs: 0\ncohorts: [{group_key: all, cohort: pooled_01_all_subjects_total}]\n"
        "factors:\n  - {column: sex, strata: [girls, boys],\n"
        "     contrasts: [{name: g_m_b, stratum_a: girls, stratum_b: boys}]}\n"
        "  - {column: age_group, strata: ['5-8', '9-12'],\n"
        "     contrasts: [{name: a_diff, stratum_a: '5-8', stratum_b: '9-12'}]}\n",
        encoding="utf-8",
    )
    cohort, target = "pooled_01_all_subjects_total", "med_adhd_vs_ctrl"
    base_cell = dict(cohort=cohort, target=target, matched=True, kind="descriptors")
    code = "base|recording|descriptor|lziv_complexity|baseline|all_dimensions|logreg"
    ch_r = base_cell | dict(scope="best", best_scope="pooled", search_variant="all")
    ch_r |= dict(best_analysis=code, highest_auc=0.9)
    fit_r = base_cell | dict(status="success", scope="pooled", fit="fw", model="logreg")
    fit_r |= dict(variant="base", representation="recording", analysis_mode="descriptor")
    fit_r |= dict(unit_name="lziv_complexity", selection_mode="baseline")
    fit_r["reduction_mode"] = "all_dimensions"
    ch_p = write_table(pd.DataFrame([ch_r]), tmp_path / "c.parquet")
    fits_p = write_table(pd.DataFrame([fit_r]), tmp_path / "f.parquet")
    # Exact AUCs: girls 13/16=0.8125, boys 10/16=0.625, 5-8 16/16=1.0, 9-12 7/16=0.4375.
    sexes, ages = ("F",) * 4 + ("M",) * 4, ("5-8",) * 3 + ("9-12", "5-8") + ("9-12",) * 3
    pos_s = (0.95, 0.85, 0.75, 0.30, 0.90, 0.80, 0.50, 0.10)
    neg_s = (0.45, 0.35, 0.25, 0.60, 0.55, 0.70, 0.40, 0.20)
    preds = []
    parts = [("sub-0001", 100, 3.5, "0-4", "F", 1), ("sub-0002", 100, 6.0, "9-12", "F", 0)]
    parts.append(("sub-0003", 203, 7.0, "5-8", "F", 0))
    for idx, (sex, age_g, pos_v, neg_v) in enumerate(zip(sexes, ages, pos_s, neg_s)):
        age_yr = 7.0 if age_g == "5-8" else 10.5
        preds += [("fw", "logreg", f"p{idx}", str(100 + idx), 1, pos_v)]
        preds += [("fw", "logreg", f"p{idx}", str(200 + idx), 0, neg_v)]
        parts += [(f"sub-1{idx:03d}", 100 + idx, age_yr, age_g, sex, 1)]
        parts += [(f"sub-2{idx:03d}", 200 + idx, age_yr, age_g, sex, 0)]
    pdir, pcols = tmp_path / "preds", "fit Model Group Group_id y_true y_proba_1".split()
    pfile = pdir / f"{cohort}__{target}__matched__pooled__descriptors.parquet"
    write_table(pd.DataFrame(preds, columns=pcols), pfile)
    mcols = "participant_id patient_group_id age age_group sex psychostimulant".split()
    ptsv = write_table(pd.DataFrame(parts, columns=mcols), tmp_path / "participants.tsv")
    argv = ["--config", str(cfg_p), "--chance-summary", str(ch_p), "--fits-parquet", str(fits_p)]
    argv += ["--predictions-dir", str(pdir), "--participants-tsv", str(ptsv)]
    out = subgroup_transfer_main([*argv, "--output-dir", str(tmp_path / "o")])
    sc = pd.read_parquet(out["subgroup_transfer_scores"])
    df = pd.read_csv(out["subgroup_diff_tests"])
    ids = {"participant_id", "patient_group_id", "subject", "child_id", "match_pair"}
    assert not ids & set(sc) and not ids & set(df) and sc["n_cross_stratum_pairs"].eq(0).all()
    assert sc["n_children_best"].tolist() == [8, 8, 8, 8]
    assert sc["highest_auc"].tolist() == pytest.approx([0.8125, 0.625, 1.0, 0.4375])
    assert df["diff_obs"].tolist() == pytest.approx([0.1875, 0.5625])
    assert sc["p_highest"].between(0, 1).all() and df["p_two_sided_plus1"].between(0, 1).all()
