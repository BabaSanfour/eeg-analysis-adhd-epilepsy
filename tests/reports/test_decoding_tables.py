"""Public-contract tests for cohort summary, descriptor catalog, and table builders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from coco_pipe.io import write_json

from eeg_adhd_epilepsy.analysis import cohort_summary as cs
from eeg_adhd_epilepsy.analysis import descriptor_catalog as dc
from eeg_adhd_epilepsy.io import write_table
from eeg_adhd_epilepsy.reports import decoding_tables as dt

_CFG = Path(__file__).resolve().parents[2] / "configs"


@pytest.mark.unit
def test_cohort_catalog_and_table_builders_contracts(tmp_path):
    cols = (
        "patient_group_id study_id age age_group sex adhd epilepsy asm_resistant autism "
        "psychostimulant psychostimulant_category first_eeg"
    ).split()
    rows = [
        [1, 1, 10.0, "9-12", "F", 1, 1, 0, 0, 1, "methylphenidate", 1],
        [2, 2, 7.0, "5-8", "M", 0, 0, 0, 0, 0, "", 1],
        [3, 3, 3.0, "0-4", "F", 0, 0, 0, 0, 0, "", 1],
    ]
    raw = pd.DataFrame(rows, columns=cols)
    raw_p = write_table(raw, tmp_path / "raw.csv")
    p_tsv = write_table(
        raw.assign(participant_id=["sub-0001", "sub-0002", "sub-0003"]), tmp_path / "p.tsv"
    )
    rem_p = write_json(tmp_path / "r.json", {"removed_rows": []})
    agg = cs.build_cohort_aggregates(
        patients_metadata_csv=raw_p,
        removed_json=rem_p,
        participants_tsv=p_tsv,
        ec_subjects=["0001", "0002"],
        eo_subjects=[],
    )
    assert set(agg["groups"]) == set(cs.ALL_GROUPS) and agg["groups"]["analysed"]["n_children"] == 2
    agg_p = write_json(tmp_path / "cohort_aggregates.json", agg)
    df1, tex1 = dt.build_cohort_characteristics_table({"paths": {"cohort_aggregates": agg_p}})
    assert int(df1.loc[0, "all_n"]) == 3 and r"\begin{tabular*}" in tex1

    desc_yaml = _CFG / "descriptors.yaml"
    df2, tex2 = dt.build_descriptor_catalog_table({"paths": {"descriptors_yaml": desc_yaml}})
    assert (
        len(df2) == 46 and set(dc.CSV_COLUMNS) == set(df2.columns) and "Alpha power (log)" in tex2
    )

    base = {
        **dict.fromkeys("n_pos_best n_neg_best n_children_best".split(), 20),
        **dict.fromkeys(
            "bal_acc_pct bal_acc_ci95_lo bal_acc_ci95_hi sens_pct spec_pct".split(), 60.0
        ),
        **dict(cohort="c1", target="t1", scope="EC_baseline", search_variant="all"),
        **dict(highest_auc=0.65, chance_p95=0.60, p_highest=0.01, above_chance=True),
    }
    w_key = "base_30hz|epoch|flat|all|baseline|pca_0.95|logreg"
    ch_rows = [
        {**base, "matched": True, "kind": "descriptors", "best_analysis": w_key},
        {**base, "matched": False, "kind": "metadata", "above_chance": False, "best_analysis": ""},
    ]
    ch_p = write_table(pd.DataFrame(ch_rows), tmp_path / "chance.parquet")
    ana = [
        {"series": "matched_eeg", "label": "Matched", "matched": True, "kind": "descriptors"},
        {
            "series": "matching_variables_only",
            "label": "Meta",
            "matched": False,
            "kind": "metadata",
        },
    ]
    win_cfg = {
        "target": "t1",
        "paths": {"chance_summary": ch_p, "descriptors_yaml": desc_yaml},
        "groups": [{"key": "all", "cohort": "c1", "label": "All"}],
        "scopes": [{"scope": "EC_baseline", "label": "Eyes closed"}],
        "analyses": ana,
    }
    df3, tex3 = dt.build_decoding_winners_table(win_cfg)
    assert len(df3) == 2 and "All descriptors (all features, PCA 95\\%)" in tex3
    c_p, t_p = dt.main(
        [
            "--config",
            str(_CFG / "reports/decoding_cohort_table.yaml"),
            "--derived-dir",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert c_p.is_file() and t_p.is_file()
