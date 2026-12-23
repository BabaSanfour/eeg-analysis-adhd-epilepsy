"""Minimal contract tests for cohort-scoped unit QC and decoding table rendering."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from coco_pipe.descriptors import save_descriptor_table

from eeg_adhd_epilepsy.analysis import cohort_summary as cs
from eeg_adhd_epilepsy.reports.decoding_figure import main as figure_cli_main
from eeg_adhd_epilepsy.reports.decoding_tables import build_descriptor_catalog_table
from eeg_adhd_epilepsy.reports.decoding_tables import main as table_cli_main
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config


@pytest.mark.unit
def test_usable_subjects_cohort_qc_and_catalog_table(tmp_path, request):
    cfg = request.config.rootpath / "configs"
    cat_cfg = load_yaml_config(cfg / "reports/descriptor_catalog_table.yaml")
    cat_cfg["paths"] = {
        "descriptors_yaml": cfg / "descriptors.yaml",
        "labels": cfg / "reports/decoding_labels.yaml",
        "fits_parquet": None,
        "descriptor_catalog": None,
    }
    df, tex = build_descriptor_catalog_table(cat_cfg)
    assert len(df) == 46 and "Alpha power (log)" in tex and "\\begin{tabular" not in tex

    cls_cfg = load_yaml_config(cfg / "analyses/decoding/classical.yaml")
    coh_cfgs = [
        load_yaml_config(
            cfg / "cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects/total.yaml"
        ),
        load_yaml_config(cfg / "cohorts/unmedicated_adhd_vs_controls/01_all_subjects/total.yaml"),
    ]
    n = list(range(1, 17))
    subs = [f"sub-{i:04d}" for i in n]
    fcols = ["band_abs_alpha_ch-Fz", "band_abs_beta_ch-Fz"]
    vals_base = [100.0 if i == 16 else i * 0.1 for i in n] + [i * 0.1 for i in n]
    vals_30hz = [i * 0.1 for i in n] * 2
    base_df = pd.DataFrame(
        {
            "subject": subs * 2,
            "session": "01",
            "condition": ["EC_baseline"] * 16 + ["EO_baseline"] * 16,
            "location_statistic": "mean",
            fcols[0]: vals_base,
            fcols[1]: [v + 0.5 for v in vals_base],
        }
    )
    fp = tmp_path / "base.parquet"
    save_descriptor_table(base_df, fp, feature_columns=fcols)
    fp_30hz = tmp_path / "base_30hz.parquet"
    save_descriptor_table(
        base_df.assign(**{fcols[0]: vals_30hz, fcols[1]: [v + 0.5 for v in vals_30hz]}),
        fp_30hz,
        feature_columns=fcols,
    )

    adhd = [1] * 10 + [0] * 6
    stim = [0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    bids = pd.DataFrame(
        {
            "participant_id": subs,
            "patient_group_id": [1 if i == 2 else i for i in n],
            "age": [6.0 if i == 1 else (7.0 if i == 2 else 10.0) for i in n],
            "age_group": "9-12",
            "adhd": adhd,
            "psychostimulant": stim,
            "combined_diagnosis": ["ADHD" if a else "Control" for a in adhd],
        }
    )
    p_tsv = write_table(bids, tmp_path / "p.tsv")

    ec_s, eo_s = cs.usable_subjects_from_features(
        [fp], participants_tsv=p_tsv, classical_config=cls_cfg, cohort_configs=coh_cfgs
    )
    assert len(eo_s) == 16 and len(ec_s) == 15
    assert {"0001", "0002"} <= ec_s and {"0001", "0002"} <= eo_s and "0016" not in ec_s
    ana_ids, coh_ids = cs.select_bids_cohort_ids(
        cs.read_participants(p_tsv), ec_subjects=ec_s, eo_subjects=eo_s
    )
    assert "1" in ana_ids and "1" in coh_ids

    ec_union, eo_union = cs.usable_subjects_from_features(
        [fp, fp_30hz], participants_tsv=p_tsv, classical_config=cls_cfg, cohort_configs=coh_cfgs
    )
    assert len(ec_union) == 16 and len(eo_union) == 16 and "0016" in ec_union


@pytest.mark.unit
def test_medication_figures_and_tables_public_contracts(tmp_path, request):
    cfg_dir, drv, out = request.config.rootpath / "configs/reports", tmp_path / "d", tmp_path / "o"
    drv.mkdir()
    ids = {"child_id", "subject_id", "participant_id", "patient_id", "sub_id", "subject"}
    cross, s2, cloud = [], [], []
    base = dict(search_variant="all", n_pos_best=40, bal_acc_pct=65.0, bal_acc_ci95_lo=55.0)
    base |= dict(bal_acc_ci95_hi=75.0, sens_pct=66.0, spec_pct=64.0)
    win = "base|epoch|flat|all|baseline|all_dimensions|logreg"
    kinds = ((True, "descriptors", 0.68), (False, "descriptors", 0.65), (False, "metadata", 0.48))
    for sec in load_yaml_config(cfg_dir / "medication_winners_table.yaml")["sections"]:
        for grp in sec["groups"]:
            for is_m, kind, auc in kinds:
                nn, d = (40 if is_m else 60), kind == "descriptors"
                r = base | dict(cohort=grp["cohort"], target=sec["target"], matched=is_m, kind=kind)
                r |= dict(highest_auc=auc, chance_p95=0.62 if d else np.nan, above_chance=d)
                r |= dict(p_highest=0.01 if d else np.nan, best_analysis=win if d else "")
                r |= dict(n_neg_best=nn, n_children_best=40 + nn, counts_label=f"40/{nn}")
                cross.append(r | {"scope": "best", "best_scope": "EC_baseline"})
                for sc in ("EC_baseline", "EO_baseline", "pooled"):
                    s2.append(r | {"scope": sc})
                    if d:
                        c = dict(cohort=grp["cohort"], target=sec["target"], matched=is_m, scope=sc)
                        cloud.append(
                            c
                            | dict(
                                kind=kind,
                                n_children=40 + nn,
                                child_auc=auc,
                                chance_position="above",
                            )
                        )
    cloud.append({**cloud[0], "n_children": 8})
    pd.DataFrame(cross).to_parquet(drv / "medication_cross_scope_chance.parquet", index=False)
    pd.DataFrame(s2).to_parquet(drv / "medication_chance_summary.parquet", index=False)
    pd.DataFrame(cloud).to_parquet(drv / "medication_analysis_summaries.parquet", index=False)
    iv = lambda m: {"median": m, "95": [m - 0.05, m + 0.05]}  # noqa: E731
    sh_ok = {"controls": {"none": 1.0}, "drawn": {"none": 1.0}}
    ad = dict(n_draws=100, n_reference=49, n_controls=98, share_of_draws_reference_higher=0.35)
    ad |= dict(reference_auc=iv(0.62), drawn_auc=iv(0.64), difference=iv(-0.02))
    ad["realised_match_shares"] = sh_ok
    dt = dict(
        n_draws=100,
        n_trained_adhd=112,
        n_trained_non_adhd=224,
        n_scored_transfer=112,
        methylphenidate_own_auc=iv(0.58),
        lisdexamfetamine_own_auc=iv(0.57),
        methylphenidate_model_on_lisdexamfetamine_auc=iv(0.59),
        lisdexamfetamine_model_on_methylphenidate_auc=iv(0.58),
        realised_match_shares=sh_ok,
    )
    tr = dict(
        n_draws=100,
        n_trained_adhd=98,
        n_trained_non_adhd=98,
        n_scored_transfer=49,
        unmedicated_vs_control_auc=iv(0.52),
        medicated_vs_control_auc=iv(0.60),
        realised_match_shares=sh_ok,
    )
    s_obj = dict(requested_match=[], against_draws=ad, drug_transfer=dt, transfer=tr)
    sids = "none sex age_group autism age_sex autism_age_sex epilepsy_asm epilepsy_asm_age_sex"
    grid = {"feature_names": ["band_abs_alpha_ch-Fz"], "schemes": {s: s_obj for s in sids.split()}}
    (drv / "medication_contrast_grid.json").write_text(json.dumps(grid), encoding="utf-8")
    for cfg, n_exp in (("medication_figure.yaml", 74), ("medication_checks_figure.yaml", 145)):
        args = ["--config", str(cfg_dir / cfg), "--derived-dir", str(drv), "--output-dir", str(out)]
        pdf_p, png_p, csv_p = figure_cli_main(args)
        df_f = pd.read_csv(csv_p)
        assert pdf_p.is_file() and png_p.is_file() and len(df_f) == n_exp and not ids & set(df_f)
    t_cfgs = (("medication_winners_table.yaml", 48), ("medication_contrast_table.yaml", 7))
    for cfg, n_exp in (*t_cfgs, ("medication_transfer_table.yaml", 12)):
        args = ["--config", str(cfg_dir / cfg), "--derived-dir", str(drv), "--output-dir", str(out)]
        csv_p, tex_out = table_cli_main(args)
        df_t = pd.read_csv(csv_p)
        tex = (
            tex_out.read_text(encoding="utf-8")
            if isinstance(tex_out, type(csv_p))
            else "\n".join(p.read_text(encoding="utf-8") for p in tex_out.values())
        )
        assert len(df_t) == n_exp and not ids & set(df_t)
        assert "\\begin{tabular" not in tex and "\\begin{table}" not in tex
        if cfg == "medication_winners_table.yaml":
            assert r"\textbf{LDX / MPH} \textit{(Group 1 / 2: LDX / MPH)}" in tex
            assert "MPH / LDX" not in tex
        if cfg == "medication_transfer_table.yaml":
            assert "112 per drug, 224 non-ADHD per draw" in tex
            assert "98 medicated and 98 non-ADHD trained; 49 unmedicated scored per draw" in tex


@pytest.mark.unit
def test_cohort_summary_and_stratified_cohort_tables(tmp_path, request):
    cfg_dir, drv, out = request.config.rootpath / "configs/reports", tmp_path / "d", tmp_path / "o"
    drv.mkdir()
    g = dict.fromkeys("n_age_0_4 n_age_missing n_adhd_uncertain_missing n_med_none".split(), 0)
    g |= dict(n_children=10, n_raw_recordings_total=12, raw_recordings_per_child_median=1.0)
    g |= dict(raw_recordings_per_child_min=1, raw_recordings_per_child_max=2, age_median=11.0)
    g |= dict(age_min=6.0, age_max=16.0, n_age_5_8=2, n_age_9_12=4, n_age_13_18=4, n_female=5)
    g |= dict(n_adhd_yes=5, n_adhd_no=5, n_epilepsy_yes=7, n_asm_resistant=1, n_autism_yes=2)
    g |= dict(n_med_mph=6, n_med_ldx=3, n_med_other_stim=1, n_with_ec=9, n_with_eo=8)
    s_g = {k: g | {"n_children": 10 + i} for i, k in enumerate(cs.SEX_STRATIFIED_GROUPS)}
    a_g = {k: g | {"n_children": 10 + i} for i, k in enumerate(cs.AGE_STRATIFIED_GROUPS)}
    raw = {"dataset_totals": {"raw_unique_children": 100}, "groups": {k: g for k in cs.ALL_GROUPS}}
    agg = cs.normalize_cohort_aggregates(raw | {"sex_stratified": s_g, "age_stratified": a_g})
    assert list(agg["sex_stratified"]) == list(cs.SEX_STRATIFIED_GROUPS)
    assert list(agg["age_stratified"]) == list(cs.AGE_STRATIFIED_GROUPS)
    (drv / "cohort_aggregates.json").write_text(json.dumps(agg), encoding="utf-8")
    specs = (
        ("decoding_cohort_table.yaml", 22, r"\textbf{Analysed (\textit{n} = 10)}"),
        ("sex_cohort_table.yaml", 12, r"\textbf{Girls (\textit{n} = 21)}"),
        ("age_cohort_table.yaml", 7, r"\textbf{5--8 years (\textit{n} = 21)}"),
    )
    for cfg, n_rows, needle in specs:
        csv_p, tex_p = table_cli_main(
            ["--config", str(cfg_dir / cfg), "--derived-dir", str(drv), "--output-dir", str(out)]
        )
        tex = "\n".join(p.read_text(encoding="utf-8") for p in tex_p.values())
        assert len(pd.read_csv(csv_p)) == n_rows and needle in tex
        if cfg != "decoding_cohort_table.yaml":
            assert r"\quad MPH & 6 (" in tex and " & --" in tex


@pytest.mark.unit
def test_sex_age_winners_tables_and_figures(tmp_path, request):
    cfg_dir, drv, out = request.config.rootpath / "configs/reports", tmp_path / "d", tmp_path / "o"
    drv.mkdir()
    base = dict(search_variant="all", n_pos_best=30, bal_acc_pct=65.0, bal_acc_ci95_lo=55.0)
    base |= dict(bal_acc_ci95_hi=75.0, sens_pct=66.0, spec_pct=64.0)
    win = "base|recording|sensor|O1|sfs|all_dimensions|logreg"
    kinds = ((True, "descriptors", 0.68), (False, "descriptors", 0.65), (False, "metadata", 0.52))
    for pfx, tbl in (("sex", "sex_winners_table.yaml"), ("age", "age_winners_table.yaml")):
        cross, per_sc, cloud = [], [], []
        for sec in load_yaml_config(cfg_dir / tbl)["sections"]:
            for grp in sec["groups"]:
                for is_m, kind, auc in kinds:
                    nn, d = (30 if is_m else 40), kind == "descriptors"
                    r = base | dict(cohort=grp["cohort"], target=sec["target"], matched=is_m)
                    r |= dict(kind=kind, highest_auc=auc, chance_p95=0.60 if d else np.nan)
                    r |= dict(above_chance=d, p_highest=0.01 if d else np.nan)
                    r |= dict(best_analysis=win if d else "", n_neg_best=nn)
                    r |= dict(n_children_best=30 + nn, counts_label=f"30/{nn}")
                    cross.append(r | {"scope": "best", "best_scope": "EC_baseline"})
                    for sc in ("EC_baseline", "EO_baseline", "pooled"):
                        per_sc.append(r | {"scope": sc})
                        if d:
                            c_r = dict(cohort=grp["cohort"], target=sec["target"], kind=kind)
                            c_r |= dict(
                                n_children=30 + nn, child_auc=auc, guessing_position="above"
                            )
                            cloud.append(c_r)
        if pfx == "age":
            cloud.append({**cloud[0], "cohort": "pooled_01_all_subjects_age_9-18"})
        pd.DataFrame(cross).to_parquet(drv / f"{pfx}_cross_scope_chance.parquet", index=False)
        pd.DataFrame(per_sc).to_parquet(drv / f"{pfx}_chance_summary.parquet", index=False)
        pd.DataFrame(cloud).to_parquet(drv / f"{pfx}_analysis_summaries.parquet", index=False)
    cohs = "01_all_subjects 03_no_autism 07_epilepsy_only 02_no_epilepsy".split()
    t0 = dict(target="med_adhd_vs_ctrl", matched=True, scope="pooled", auc=0.66, chance_p95=0.58)
    t0 |= dict(p_highest=0.002, above_chance=True, counts_label="30/30")
    tr = [
        t0 | dict(cohort=f"pooled_{c}_total", factor=f, subgroup=sg)
        for c in cohs
        for f, sgs in (("sex", ("girls", "boys")), ("age_group", ("5-8", "9-12", "13-18")))
        for sg in sgs
    ]
    pd.DataFrame(tr).to_parquet(drv / "subgroup_transfer_scores.parquet", index=False)
    for tbl, n_exp in (("sex_winners_table.yaml", 42), ("age_winners_table.yaml", 54)):
        args = ["--config", str(cfg_dir / tbl), "--derived-dir", str(drv), "--output-dir", str(out)]
        csv_p, tex_p = table_cli_main(args)
        tex = tex_p.read_text(encoding="utf-8")
        assert len(pd.read_csv(csv_p)) == n_exp and "Group 1 / 2:" not in tex
        if tbl == "age_winners_table.yaml":
            assert (
                r"\parbox[t]{39.0mm}{\raggedright Electrode O1\\(one electrode, forward selection)}"
                in tex
            )
            assert r"\addlinespace[0.35pt]" in tex
    f_specs = (("sex_age_figure.yaml", 71), ("sex_checks_figure.yaml", 124))
    for cfg, n_exp in (*f_specs, ("age_checks_figure.yaml", 163)):
        args = ["--config", str(cfg_dir / cfg), "--derived-dir", str(drv), "--output-dir", str(out)]
        pdf_p, png_p, csv_p = figure_cli_main(args)
        df_f = pd.read_csv(csv_p)
        assert pdf_p.is_file() and png_p.is_file() and len(df_f) == n_exp
        if cfg == "age_checks_figure.yaml":
            cs_df = df_f.loc[df_f["row_type"] == "cloud_summary", "n_analyses_kept"]
            assert int(cs_df.iat[0]) == 108
