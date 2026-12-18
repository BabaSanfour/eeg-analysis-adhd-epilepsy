"""Minimal contract tests for cohort-scoped unit QC and decoding table rendering."""

from __future__ import annotations

import pandas as pd
import pytest
from coco_pipe.descriptors import save_descriptor_table

from eeg_adhd_epilepsy.analysis import cohort_summary as cs
from eeg_adhd_epilepsy.reports.decoding_tables import build_descriptor_catalog_table
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config


@pytest.mark.unit
def test_usable_subjects_cohort_qc_and_catalog_table(tmp_path, request):
    cfg = request.config.rootpath / "configs"
    cat_cfg = load_yaml_config(cfg / "reports/descriptor_catalog_table.yaml")
    cat_cfg["paths"] = {
        "descriptors_yaml": cfg / "descriptors.yaml",
        "labels": cfg / "reports/decoding_labels.yaml",
    }
    df, tex = build_descriptor_catalog_table(cat_cfg)
    assert len(df) == 46 and "Alpha power (log)" in tex

    cls_p = cfg / "analyses/decoding/classical.yaml"
    coh_ps = [
        cfg / "cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects/total.yaml",
        cfg / "cohorts/unmedicated_adhd_vs_controls/01_all_subjects/total.yaml",
    ]
    cls_cfg = load_yaml_config(cls_p)
    coh_cfgs = [load_yaml_config(p) for p in coh_ps]

    # Child 1 switches treatment: younger unmedicated (sub-0001) -> older medicated (sub-0002).
    # Remaining subjects supply >= 4 children per class (medicated, unmedicated, non-ADHD),
    # with sub-0016 carrying an EC-only extreme outlier in fp (clean in fp_30hz).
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

    adhd = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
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

    with pytest.raises(TypeError):
        cs.usable_subjects_from_features([fp], participants_tsv=p_tsv, cohort_configs=coh_cfgs)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        cs.usable_subjects_from_features([fp], participants_tsv=p_tsv, classical_config=cls_cfg)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        cs.usable_subjects_from_features(
            fp, participants_tsv=p_tsv, classical_config=cls_cfg, cohort_configs=coh_cfgs
        )  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        cs.usable_subjects_from_features(
            [fp], participants_tsv=p_tsv, classical_config={}, cohort_configs=coh_cfgs
        )
    with pytest.raises(ValueError, match="non-empty"):
        cs.usable_subjects_from_features(
            [fp], participants_tsv=p_tsv, classical_config=cls_cfg, cohort_configs=[]
        )
    with pytest.raises(TypeError):
        cs.build_cohort_aggregates(  # type: ignore[call-arg]
            patients_metadata_csv=p_tsv,
            removed_json=p_tsv,
            features_parquets=[fp],
            classical_config_yaml=cls_p,
            participants_tsv=p_tsv,
        )
    base_cli = [
        *("--patients-metadata", str(p_tsv), "--removed-json", str(p_tsv)),
        *("--features-parquet", str(fp), "--participants-tsv", str(p_tsv)),
        *("--output", str(tmp_path / "out.json")),
    ]
    with pytest.raises(SystemExit):
        cs.main([*base_cli, "--cohort-config", str(coh_ps[0])])
    with pytest.raises(SystemExit):
        cs.main([*base_cli, "--classical-config", str(cls_p)])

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
