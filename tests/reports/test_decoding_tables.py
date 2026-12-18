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
    cfg_dir = request.config.rootpath / "configs/reports"
    derived, out_dir = tmp_path / "derived", tmp_path / "out"
    derived.mkdir()
    id_cols = {"child_id", "subject_id", "participant_id", "patient_id", "sub_id", "subject"}

    s5_cfg = load_yaml_config(cfg_dir / "medication_winners_table.yaml")
    cross_rows, s2_rows, cloud_rows = [], [], []
    for sec in s5_cfg["sections"]:
        tgt = str(sec["target"])
        for grp in sec["groups"]:
            coh = str(grp["cohort"])
            for is_m, kind, auc_v in (
                (True, "descriptors", 0.68),
                (False, "descriptors", 0.65),
                (False, "metadata", 0.48),
            ):
                base = {
                    "cohort": coh,
                    "target": tgt,
                    "matched": is_m,
                    "kind": kind,
                    "search_variant": "all",
                    "highest_auc": auc_v,
                    "chance_p95": 0.62 if kind == "descriptors" else np.nan,
                    "p_highest": 0.01 if kind == "descriptors" else np.nan,
                    "above_chance": kind == "descriptors",
                    "best_analysis": "base|epoch|flat|all|baseline|all_dimensions|logreg"
                    if kind == "descriptors"
                    else "",
                    "n_pos_best": 40,
                    "n_neg_best": 40 if is_m else 60,
                    "n_children_best": 80 if is_m else 100,
                    "counts_label": "40/40" if is_m else "40/60",
                    "bal_acc_pct": 65.0,
                    "bal_acc_ci95_lo": 55.0,
                    "bal_acc_ci95_hi": 75.0,
                    "sens_pct": 66.0,
                    "spec_pct": 64.0,
                }
                cross_rows.append({**base, "scope": "best", "best_scope": "EC_baseline"})
                for sc in ("EC_baseline", "EO_baseline", "pooled"):
                    s2_rows.append({**base, "scope": sc})
                    if kind == "descriptors":
                        cloud_rows.append(
                            {
                                "cohort": coh,
                                "target": tgt,
                                "matched": is_m,
                                "scope": sc,
                                "kind": kind,
                                "n_children": 80 if is_m else 100,
                                "child_auc": auc_v,
                            }
                        )
    cloud_rows.append(
        {
            "cohort": "mph_01_all_subjects_total",
            "target": "med_adhd_vs_ctrl",
            "matched": True,
            "scope": "EC_baseline",
            "kind": "descriptors",
            "n_children": 8,
            "child_auc": 0.60,
        }
    )
    pd.DataFrame(cross_rows).to_parquet(
        derived / "medication_cross_scope_chance.parquet", index=False
    )
    pd.DataFrame(s2_rows).to_parquet(derived / "medication_chance_summary.parquet", index=False)
    pd.DataFrame(cloud_rows).to_parquet(
        derived / "medication_analysis_summaries.parquet", index=False
    )

    sids = [
        "none",
        "sex",
        "age_group",
        "autism",
        "age_sex",
        "autism_age_sex",
        "epilepsy_asm",
        "epilepsy_asm_age_sex",
    ]
    grid = {
        "feature_names": ["band_abs_alpha_ch-Fz"],
        "schemes": {
            sid: {
                "fully_realised": {"against_draws": True, "drug_transfer": True, "transfer": True},
                "against_draws": {
                    "n_draws": 100,
                    "n_reference": 49,
                    "n_controls": 98,
                    "reference_auc": {"median": 0.62, "95": [0.55, 0.70]},
                    "drawn_auc": {"median": 0.64, "95": [0.58, 0.71]},
                    "difference": {"median": -0.02, "95": [-0.10, 0.06]},
                    "share_of_draws_reference_higher": 0.35,
                },
                "drug_transfer": {
                    "n_draws": 100,
                    "n_reference": 112,
                    "n_controls": 224,
                    "methylphenidate_model_on_lisdexamfetamine_auc": {
                        "median": 0.59,
                        "95": [0.54, 0.63],
                    },
                    "methylphenidate_own_auc": {"median": 0.58, "95": [0.52, 0.63]},
                    "lisdexamfetamine_model_on_methylphenidate_auc": {
                        "median": 0.58,
                        "95": [0.53, 0.62],
                    },
                    "lisdexamfetamine_own_auc": {"median": 0.57, "95": [0.51, 0.62]},
                },
                "transfer": {
                    "unmedicated_vs_control_auc": {"median": 0.52, "95": [0.45, 0.59]},
                    "medicated_vs_control_auc": {"median": 0.60, "95": [0.54, 0.66]},
                },
            }
            for sid in sids
        },
    }
    (derived / "medication_contrast_grid.json").write_text(json.dumps(grid), encoding="utf-8")

    for cfg_name, exp_rows in (
        ("medication_figure.yaml", 74),
        ("medication_checks_figure.yaml", 145),
    ):
        pdf_p, png_p, csv_p = figure_cli_main(
            [
                "--config",
                str(cfg_dir / cfg_name),
                "--derived-dir",
                str(derived),
                "--output-dir",
                str(out_dir),
            ]
        )
        df_fig = pd.read_csv(csv_p)
        assert pdf_p.is_file() and png_p.is_file() and len(df_fig) == exp_rows
        assert not id_cols.intersection(df_fig.columns)

    for cfg_name, exp_rows in (
        ("medication_winners_table.yaml", 48),
        ("medication_contrast_table.yaml", 7),
        ("medication_transfer_table.yaml", 12),
    ):
        csv_p, tex_p = table_cli_main(
            [
                "--config",
                str(cfg_dir / cfg_name),
                "--derived-dir",
                str(derived),
                "--output-dir",
                str(out_dir),
            ]
        )
        df_tab = pd.read_csv(csv_p)
        tex = tex_p.read_text(encoding="utf-8")
        assert len(df_tab) == exp_rows and not id_cols.intersection(df_tab.columns)
        assert "\\begin{table}" not in tex and "\\begin{tabular*}" in tex
