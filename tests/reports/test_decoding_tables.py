"""Minimal contract tests for usable-subject unit QC and decoding table rendering."""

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
def test_usable_subjects_unit_qc_and_catalog_table(tmp_path, request):
    cfg = request.config.rootpath / "configs"
    cat_cfg = load_yaml_config(cfg / "reports/descriptor_catalog_table.yaml")
    cat_cfg["paths"] = {
        "descriptors_yaml": cfg / "descriptors.yaml",
        "labels": cfg / "reports/decoding_labels.yaml",
    }
    df, tex = build_descriptor_catalog_table(cat_cfg)
    assert len(df) == 46 and "Alpha power (log)" in tex

    n = list(range(1, 13))
    subs = [f"sub-{i:04d}" for i in n]
    fcols = ["band_abs_alpha_ch-Fz", "band_abs_beta_ch-Fz"]
    vals = [100.0 if i == 12 else i * 0.1 for i in n] + [i * 0.1 for i in n]
    fdf = pd.DataFrame(
        {
            "subject": subs * 2,
            "session": "01",
            "condition": ["EC_baseline"] * 12 + ["EO_baseline"] * 12,
            "location_statistic": "mean",
            fcols[0]: vals,
            fcols[1]: [v + 0.5 for v in vals],
        }
    )
    fp = tmp_path / "f.parquet"
    save_descriptor_table(fdf, fp, feature_columns=fcols)
    bids = pd.DataFrame({"participant_id": subs, "patient_group_id": n, "adhd": [i % 2 for i in n]})
    p_tsv = write_table(bids, tmp_path / "p.tsv")
    with pytest.raises(TypeError):
        cs.usable_subjects_from_features(fp, participants_tsv=p_tsv)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="qc"):
        cs.usable_subjects_from_features(fp, participants_tsv=p_tsv, classical_config={})
    with pytest.raises(TypeError):
        cs.build_cohort_aggregates(  # type: ignore[call-arg]
            patients_metadata_csv=p_tsv,
            removed_json=p_tsv,
            recording_features_parquet=fp,
            participants_tsv=p_tsv,
        )
    with pytest.raises(SystemExit):
        cs.main(
            [
                "--patients-metadata",
                str(p_tsv),
                "--removed-json",
                str(p_tsv),
                "--recording-features",
                str(fp),
                "--participants-tsv",
                str(p_tsv),
                "--output",
                str(tmp_path / "out.json"),
            ]
        )
    ec_s, eo_s = cs.usable_subjects_from_features(
        fp,
        participants_tsv=p_tsv,
        classical_config=load_yaml_config(cfg / "analyses/decoding/classical.yaml"),
    )
    assert len(eo_s) == 12 and "0012" not in ec_s and len(ec_s) == 11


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
                        cloud.append(c | dict(kind=kind, n_children=40 + nn, child_auc=auc))
    cloud.append({**cloud[0], "n_children": 8})
    pd.DataFrame(cross).to_parquet(drv / "medication_cross_scope_chance.parquet", index=False)
    pd.DataFrame(s2).to_parquet(drv / "medication_chance_summary.parquet", index=False)
    pd.DataFrame(cloud).to_parquet(drv / "medication_analysis_summaries.parquet", index=False)
    iv = lambda m: {"median": m, "95": [m - 0.05, m + 0.05]}  # noqa: E731
    ad = dict(n_draws=100, n_reference=49, n_controls=98, share_of_draws_reference_higher=0.35)
    ad |= dict(reference_auc=iv(0.62), drawn_auc=iv(0.64), difference=iv(-0.02))
    dt = dict(n_draws=100, n_reference=112, n_controls=224, methylphenidate_own_auc=iv(0.58))
    dt |= dict(lisdexamfetamine_own_auc=iv(0.57))
    dt["methylphenidate_model_on_lisdexamfetamine_auc"] = iv(0.59)
    dt["lisdexamfetamine_model_on_methylphenidate_auc"] = iv(0.58)
    tr = dict(unmedicated_vs_control_auc=iv(0.52), medicated_vs_control_auc=iv(0.60))
    fr = dict(against_draws=True, drug_transfer=True, transfer=True)
    s_obj = dict(fully_realised=fr, against_draws=ad, drug_transfer=dt, transfer=tr)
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
        csv_p, tex_p = table_cli_main(args)
        df_t, tex = pd.read_csv(csv_p), tex_p.read_text(encoding="utf-8")
        assert len(df_t) == n_exp and not ids & set(df_t) and "\\begin{tabular*}" in tex
        assert "\\begin{table}" not in tex
