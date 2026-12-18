"""Public-contract tests for cohort summary, descriptor catalog, and table builders."""

from __future__ import annotations

import pandas as pd
import pytest
from coco_pipe.descriptors import save_descriptor_table
from coco_pipe.io import write_json

from eeg_adhd_epilepsy.analysis import cohort_summary as cs
from eeg_adhd_epilepsy.analysis import descriptor_catalog as dc
from eeg_adhd_epilepsy.reports import decoding_tables as dt
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

_COLS = (
    "patient_group_id study_id age age_group sex adhd epilepsy asm_resistant autism "
    "psychostimulant psychostimulant_category first_eeg"
).split()


@pytest.mark.unit
def test_cohort_catalog_and_table_builders_contracts(tmp_path, request):
    cfg_dir = request.config.rootpath / "configs"
    specs = [
        (10.0, "9-12", "F", 1, 1, "methylphenidate"),
        (11.0, "9-12", "M", 1, 1, "lisdexamfetamine"),
        (12.0, "9-12", "M", 1, 1, "Dextroamphetamine"),
        (8.0, "5-8", "F", 1, 0, "no psychostimulant"),
        (7.0, "5-8", "M", 0, 0, "no psychostimulant"),
        (3.0, "0-4", "F", 0, 0, "no psychostimulant"),
        *((9.0, "9-12", "M", 0, 0, "no psychostimulant") for _ in range(4)),
    ]
    rows = [
        [i, i, a, ag, s, ad, 0, 0, 0, ps, cat, 1]
        for i, (a, ag, s, ad, ps, cat) in enumerate(specs, 1)
    ]
    raw = pd.DataFrame(rows, columns=_COLS)
    bids = raw.iloc[:7].assign(participant_id=[f"sub-{i:04d}" for i in range(1, 8)])
    reasons = ("no_eeg_files", "missing_diagnosis", "medication_mismatch")
    rems = [{"patient_group_id": i, "drop_reason": r} for i, r in enumerate(reasons, 8)]
    agg = cs.build_cohort_aggregates(
        patients_metadata_csv=write_table(raw, tmp_path / "raw.csv"),
        removed_json=write_json(tmp_path / "r.json", {"removed_rows": rems}),
        participants_tsv=write_table(bids, tmp_path / "p.tsv"),
        ec_subjects=["0001", "0002", "0003", "0004", "0005"],
        eo_subjects=[],
    )
    assert set(agg["groups"]) == set(cs.ALL_GROUPS) and agg["groups"]["analysed"]["n_children"] == 5
    agg_p = write_json(tmp_path / "cohort_aggregates.json", agg)

    labels_y, desc_y = cfg_dir / "reports/decoding_labels.yaml", cfg_dir / "descriptors.yaml"
    c_cfg = load_yaml_config(cfg_dir / "reports/decoding_cohort_table.yaml")
    c_cfg["paths"] = {"cohort_aggregates": agg_p, "labels": labels_y}
    df1, tex1 = dt.build_cohort_characteristics_table(c_cfg)
    assert int(df1.loc[0, "all_n"]) == 10 and r"\begin{tabular*}" in tex1

    cat_cfg = load_yaml_config(cfg_dir / "reports/descriptor_catalog_table.yaml")
    cat_cfg["paths"] = {"descriptors_yaml": desc_y, "labels": labels_y}
    df2, tex2 = dt.build_descriptor_catalog_table(cat_cfg)
    assert (
        len(df2) == 46 and set(dc.CSV_COLUMNS) == set(df2.columns) and "Alpha power (log)" in tex2
    )

    b = dict.fromkeys(("n_pos_best", "n_neg_best", "n_children_best"), 20)
    b |= dict.fromkeys(
        ("bal_acc_pct", "bal_acc_ci95_lo", "bal_acc_ci95_hi", "sens_pct", "spec_pct"), 60.0
    )
    b |= {"cohort": "pooled_01_all_subjects_total", "target": "t1", "scope": "EC_baseline"}
    b |= {"search_variant": "all", "highest_auc": 0.65, "chance_p95": 0.60, "p_highest": 0.01}
    wk = "base_30hz|epoch|flat|all|baseline|pca_0.95|logreg"
    ch_rows = [
        {**b, "matched": True, "kind": "descriptors", "above_chance": True, "best_analysis": wk},
        {**b, "matched": False, "kind": "metadata", "above_chance": False, "best_analysis": ""},
    ]
    ch_p = write_table(pd.DataFrame(ch_rows), tmp_path / "chance.parquet")
    w_cfg = load_yaml_config(cfg_dir / "reports/decoding_winners_table.yaml")
    w_cfg |= {"target": "t1", "group_keys": ["all"], "scope_keys": ["EC_baseline"]}
    w_cfg["analyses"] = [
        {"series": "matched_eeg", "matched": True, "kind": "descriptors"},
        {"series": "matching_variables_only", "matched": False, "kind": "metadata"},
    ]
    w_cfg["paths"] = {
        "chance_summary": ch_p,
        "descriptors_yaml": desc_y,
        "descriptor_catalog_table": cfg_dir / "reports/descriptor_catalog_table.yaml",
        "labels": labels_y,
    }
    df3, tex3 = dt.build_decoding_winners_table(w_cfg)
    assert len(df3) == 2 and "All descriptors (all features, PCA 95\\%)" in tex3
    c_p, t_p = dt.main(
        [
            "--config",
            str(cfg_dir / "reports/decoding_cohort_table.yaml"),
            "--derived-dir",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert c_p.is_file() and t_p.is_file()


@pytest.mark.unit
def test_usable_subjects_uses_repository_loader_and_unit_qc(tmp_path, request):
    cfg_dir = request.config.rootpath / "configs"
    cls_cfg = load_yaml_config(cfg_dir / "analyses/decoding/classical.yaml")
    bids = pd.DataFrame(
        [
            {
                "participant_id": f"sub-{i:04d}",
                "patient_group_id": i,
                "adhd": i % 2,
                "age": 10.0,
                "age_group": "9-12",
                "sex": "F",
                "epilepsy": 0,
                "asm_resistant": 0,
                "autism": 0,
                "psychostimulant": i % 2,
                "psychostimulant_category": "methylphenidate" if i % 2 else "no psychostimulant",
                "first_eeg": 1,
            }
            for i in range(1, 13)
        ]
    )
    p_tsv = write_table(bids, tmp_path / "participants.tsv")
    feat_rows = []
    for cond in ("EC_baseline", "EO_baseline"):
        for i in range(1, 13):
            val = 100.0 if (cond == "EC_baseline" and i == 12) else float(i) * 0.1
            feat_rows.append(
                {
                    "subject": f"sub-{i:04d}",
                    "session": "01",
                    "condition": cond,
                    "location_statistic": "mean",
                    "band_abs_alpha_ch-Fz": val,
                    "band_abs_beta_ch-Fz": val + 0.5,
                }
            )
    feat_p = tmp_path / "features.parquet"
    save_descriptor_table(
        pd.DataFrame(feat_rows),
        feat_p,
        feature_columns=["band_abs_alpha_ch-Fz", "band_abs_beta_ch-Fz"],
    )
    ec_s, eo_s = cs.usable_subjects_from_features(
        feat_p, participants_tsv=p_tsv, classical_config=cls_cfg
    )
    assert len(eo_s) == 12
    assert "0012" not in ec_s and len(ec_s) == 11
