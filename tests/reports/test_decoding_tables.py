"""Minimal contract tests for usable-subject unit QC and decoding table rendering."""

from __future__ import annotations

import pandas as pd
import pytest
from coco_pipe.descriptors import save_descriptor_table

from eeg_adhd_epilepsy.analysis import cohort_summary as cs
from eeg_adhd_epilepsy.reports.decoding_tables import build_descriptor_catalog_table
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
    bids = pd.DataFrame(
        {
            "participant_id": subs,
            "patient_group_id": [1 if i == 2 else i for i in n],
            "age": [6.0 if i == 1 else (7.0 if i == 2 else 10.0) for i in n],
            "adhd": [i % 2 for i in n],
        }
    )
    p_tsv = write_table(bids, tmp_path / "p.tsv")
    with pytest.raises(TypeError):
        cs.usable_subjects_from_features(fp, participants_tsv=p_tsv)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="qc"):
        cs.usable_subjects_from_features(fp, participants_tsv=p_tsv, classical_config={})
    with pytest.raises(TypeError):
        cs.build_cohort_aggregates(  # type: ignore[call-arg]
            patients_metadata_csv=p_tsv,
            removed_json=p_tsv,
            features_parquet=fp,
            participants_tsv=p_tsv,
        )
    with pytest.raises(SystemExit):
        cs.main(
            [
                "--patients-metadata",
                str(p_tsv),
                "--removed-json",
                str(p_tsv),
                "--features-parquet",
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
    assert len(eo_s) == 12 and {"0001", "0002"} <= ec_s and "0012" not in ec_s and len(ec_s) == 11
