"""Wrong-number tests for subgroup transfer scoring and permutation difference tests."""

from __future__ import annotations

import numpy as np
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
    ch_r |= dict(n_pos_best=12, n_neg_best=12)
    ch_p = write_table(pd.DataFrame([ch_r]), tmp_path / "c.parquet")
    f_r = dict(status="success", cohort=coh, target=tgt, matched=True, scope="pooled", fit="fw")
    f_r |= dict(kind="descriptors", model="logreg", variant="base", representation="recording")
    f_r |= dict(analysis_mode="descriptor", unit_name="lziv_complexity", selection_mode="baseline")
    f_r["reduction_mode"] = "all_dimensions"
    fits_p = write_table(pd.DataFrame([f_r]), tmp_path / "f.parquet")
    p_cols = "fit Model Group Group_id y_true y_proba_1".split()
    m_cols = "participant_id patient_group_id age age_group sex psychostimulant".split()
    preds = []
    parts = [("sub-0001", 100, 3.5, "0-4", "F", 1), ("sub-0002", 100, 6.0, "9-12", "F", 0)]
    for i in range(12):
        sex, ag, av = ("F", "5-8", 7.0) if i < 6 else ("M", "9-12", 10.5)
        preds += [("fw", "logreg", f"p{i}", float(100 + i), 1, 0.92 - 0.02 * i)]
        preds += [("fw", "logreg", f"p{i}", float(200 + i), 0, 0.10 + 0.02 * i)]
        parts += [(f"sub-1{i:03d}", 100 + i, av, ag, sex, 1)]
        parts += [(f"sub-2{i:03d}", 200 + i, av, ag, sex, 0)]
    pdir = tmp_path / "preds"
    write_table(
        pd.DataFrame(preds, columns=p_cols),
        pdir / f"{coh}__{tgt}__matched__pooled__descriptors.parquet",
    )
    ptsv = write_table(pd.DataFrame(parts, columns=m_cols), tmp_path / "participants.tsv")
    argv = ["--config", str(cfg_p), "--chance-summary", str(ch_p), "--fits-parquet", str(fits_p)]
    argv += ["--predictions-dir", str(pdir), "--participants-tsv", str(ptsv)]
    out = subgroup_transfer_main([*argv, "--output-dir", str(tmp_path / "o")])
    sc = pd.read_parquet(out["subgroup_transfer_scores"])
    df = pd.read_csv(out["subgroup_diff_tests"])
    ids = {"participant_id", "patient_group_id", "subject", "child_id", "match_pair"}
    assert len(sc) == 4 and len(df) == 2 and not ids & set(sc) and not ids & set(df)
    assert sc["n_cross_stratum_pairs"].eq(0).all() and sc["n_pos"].tolist() == [6, 6, 6, 6]
    assert np.allclose(df["diff_obs"], df["auc_a"] - df["auc_b"])
    assert np.allclose(df["p_two_sided_plus1"], (df["count_abs_ge"] + 1) / (df["n_perm"] + 1))
