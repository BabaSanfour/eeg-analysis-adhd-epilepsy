"""Minimal contract tests for cohort-scoped unit QC and decoding table rendering."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from coco_pipe.descriptors import save_descriptor_table

from eeg_adhd_epilepsy.analysis import cohort_summary as cs
from eeg_adhd_epilepsy.reports import decoding_tables as dt
from eeg_adhd_epilepsy.reports.decoding_figure import main as figure_cli_main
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
    df, tex = dt.build_descriptor_catalog_table(cat_cfg)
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
def test_sex_and_age_cohort_table_header_counts(tmp_path, request):
    cfg_dir, drv, out = request.config.rootpath / "configs/reports", tmp_path / "d", tmp_path / "o"
    drv.mkdir()
    f1 = "n_age_5_8 n_age_9_12 n_age_13_18 n_female n_epilepsy_yes n_asm_resistant".split()
    f2 = "n_autism_yes n_med_mph n_med_ldx n_med_other_stim n_with_ec n_with_eo".split()
    pfxs, base = ("girls", "boys", "age_5_8", "age_9_12", "age_13_18"), dict.fromkeys(f1 + f2, 1)
    keys = [f"{p}_{s}" for p in pfxs for s in ("med_adhd", "non_adhd")]
    groups = {k: {**base, "n_children": 10 + i} for i, k in enumerate(keys)}
    (drv / "cohort_aggregates.json").write_text(
        json.dumps({"dataset_totals": {}, "groups": groups}), encoding="utf-8"
    )
    tail = ["--derived-dir", str(drv), "--output-dir", str(out)]
    for cfg, exp in (
        ("sex_cohort_table.yaml", r"\textbf{Girls (\textit{n} = 21)}"),
        ("age_cohort_table.yaml", r"\textbf{5--8 years (\textit{n} = 29)}"),
    ):
        _, tex = table_cli_main(["--config", str(cfg_dir / cfg), *tail])
        assert exp in tex["header"].read_text(encoding="utf-8")


@pytest.mark.unit
def test_analysis_counts_table_excludes_failed_fits(tmp_path):
    r = dict(cohort="p_01_all_total", target="t1", kind="descriptors", matched=True, scope="ec")
    r |= dict(variant="b", representation="rec", model="lr", analysis_mode="flat")
    ok = r | {"selection_mode": "baseline", "reduction_mode": "all_dimensions", "unit_name": "u1"}
    ok |= {"status": "success"}
    rows = [ok, ok | {"matched": False, "selection_mode": "sfs"}]
    rows += [ok | {"cohort": "p_01_all_female", "kind": "metadata"}, ok | {"status": "failed"}]
    fp = write_table(pd.DataFrame(rows), tmp_path / "f.parquet")
    sections = [
        {
            "key": "kinds",
            "column": "kind_row",
            "rows": [{"key": k, "label": k} for k in ("flat", "sfs", "metadata")],
        },
        {"key": "total", "column": "status", "rows": [{"key": "success", "label": "Total"}]},
        {
            "key": "matched",
            "column": "matched",
            "rows": [{"key": True, "label": "M"}, {"key": False, "label": "U"}],
        },
        {
            "key": "child_sets",
            "column": "child_set",
            "rows": [{"key": "01_all", "label": "All ({n})", "count_col": "cohort"}],
        },
        {"key": "eye", "column": "scope", "heading": "Eye", "rows": [{"key": "ec", "label": "EC"}]},
    ]
    cfg = dict(paths={"fits_parquet": fp}, comparisons={"t1": "C"}, sections=sections)
    out, tex = dt.build_analysis_counts_table(cfg)
    comp = out.set_index("key")["total"]
    assert [comp[k] for k in ("groups", "success", True, False)] == [2, 3, 2, 1]
    assert comp["01_all"] == 3 and "All (2)" in tex["child_sets"] and "100.0\\%" in tex["eye"]
    for bad in ({"comparisons": {"t1": "C", "x": "X"}}, {"comparisons": {}}):
        pytest.raises(KeyError, dt.build_analysis_counts_table, cfg | bad)
