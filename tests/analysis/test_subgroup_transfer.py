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
        "target: med_adhd_vs_ctrl\nsearch_variant: all\nn_shuffles: 20\nn_perm: 20\n"
        "seed: 0\nmax_dropped_pairs: 0\n"
        "cohorts:\n  - {group_key: all, cohort: pooled_01_all_subjects_total}\n"
        "factors:\n  - {column: sex, strata: [girls, boys],\n"
        "     contrasts: [{name: g_m_b, stratum_a: girls, stratum_b: boys}]}\n"
        "  - {column: age_group, strata: ['5-8', '9-12'],\n"
        "     contrasts: [{name: a_diff, stratum_a: '5-8', stratum_b: '9-12'}]}\n",
        encoding="utf-8",
    )
    coh, tgt = "pooled_01_all_subjects_total", "med_adhd_vs_ctrl"
    code = "base|recording|descriptor|lziv_complexity|baseline|all_dimensions|logreg"
    ch_r = dict(cohort=coh, target=tgt, scope="best", best_scope="pooled", kind="descriptors")
    ch_r |= dict(matched=True, search_variant="all", best_analysis=code, highest_auc=0.9)
    ch_p = write_table(pd.DataFrame([ch_r]), tmp_path / "c.parquet")
    f_r = dict(status="success", cohort=coh, target=tgt, matched=True, scope="pooled", fit="fw")
    f_r |= dict(kind="descriptors", model="logreg", variant="base", representation="recording")
    f_r |= dict(analysis_mode="descriptor", unit_name="lziv_complexity", selection_mode="baseline")
    f_r["reduction_mode"] = "all_dimensions"
    fits_p = write_table(pd.DataFrame([f_r]), tmp_path / "f.parquet")
    p_cols = "fit Model Group Group_id y_true y_proba_1".split()
    m_cols = "participant_id patient_group_id age age_group sex psychostimulant".split()
    # Exact AUCs: girls 13/16=0.8125, boys 10/16=0.625, 5-8 16/16=1.0, 9-12 7/16=0.4375.
    sexes, ages = ("F",) * 4 + ("M",) * 4, ("5-8",) * 3 + ("9-12", "5-8") + ("9-12",) * 3
    pos_s = (0.95, 0.85, 0.75, 0.30, 0.90, 0.80, 0.50, 0.10)
    neg_s = (0.45, 0.35, 0.25, 0.60, 0.55, 0.70, 0.40, 0.20)
    preds = []
    parts = [
        ("sub-0001", 100, 3.5, "0-4", "F", 1),
        ("sub-0002", 100, 6.0, "9-12", "F", 0),
        ("sub-0003", 203, 7.0, "5-8", "F", 0),
    ]
    for i, (sex, ag, ps, ns) in enumerate(zip(sexes, ages, pos_s, neg_s, strict=True)):
        av = 7.0 if ag == "5-8" else 10.5
        preds += [("fw", "logreg", f"p{i}", str(100 + i), 1, ps)]
        preds += [("fw", "logreg", f"p{i}", str(200 + i), 0, ns)]
        parts += [(f"sub-1{i:03d}", 100 + i, av, ag, sex, 1)]
        parts += [(f"sub-2{i:03d}", 200 + i, av, ag, sex, 0)]
    pdir = tmp_path / "preds"
    pf = pdir / f"{coh}__{tgt}__matched__pooled__descriptors.parquet"
    write_table(pd.DataFrame(preds, columns=p_cols), pf)
    ptsv = write_table(pd.DataFrame(parts, columns=m_cols), tmp_path / "participants.tsv")
    argv = ["--config", str(cfg_p), "--chance-summary", str(ch_p), "--fits-parquet", str(fits_p)]
    argv += ["--predictions-dir", str(pdir), "--participants-tsv", str(ptsv)]
    out = subgroup_transfer_main([*argv, "--output-dir", str(tmp_path / "o")])
    sc = pd.read_parquet(out["subgroup_transfer_scores"])
    df = pd.read_csv(out["subgroup_diff_tests"])
    ids = {"participant_id", "patient_group_id", "subject", "child_id", "match_pair"}
    assert len(sc) == 4 and len(df) == 2 and not ids & set(sc) and not ids & set(df)
    assert sc["n_cross_stratum_pairs"].eq(0).all() and sc["n_pos_best"].tolist() == [4, 4, 4, 4]
    assert sc["scope"].eq("best").all() and sc["best_scope"].eq("pooled").all()
    assert sc["highest_auc"].tolist() == pytest.approx([0.8125, 0.625, 1.0, 0.4375])
    assert df["diff_obs"].tolist() == pytest.approx([0.1875, 0.5625])
