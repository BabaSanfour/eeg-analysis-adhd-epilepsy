"""Public-contract tests for cohort summary, descriptor catalog, and table builders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from coco_pipe.io import write_json

from eeg_adhd_epilepsy.analysis import cohort_summary as cs
from eeg_adhd_epilepsy.analysis import descriptor_catalog as dc
from eeg_adhd_epilepsy.reports import decoding_tables as dt
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

_CFG = Path(__file__).resolve().parents[2] / "configs"
_COLS = (
    "patient_group_id",
    "study_id",
    "age",
    "age_group",
    "sex",
    "adhd",
    "epilepsy",
    "asm_resistant",
    "autism",
    "psychostimulant",
    "psychostimulant_category",
    "first_eeg",
)


def _write_synthetic_cohort(
    tmp_path: Path, raw_rows: list[list[object]], removed_rows: list[dict[str, object]]
) -> dict[str, Path]:
    raw = pd.DataFrame(raw_rows, columns=_COLS)
    bids = raw.iloc[
        [
            i
            for i, r in enumerate(raw_rows)
            if i not in {int(x["patient_group_id"]) - 1 for x in removed_rows}
        ]
    ].copy()
    bids["participant_id"] = [f"sub-{int(pid):04d}" for pid in bids["patient_group_id"]]
    return {
        "patients_metadata_csv": write_table(raw, tmp_path / "raw.csv"),
        "removed_json": write_json(tmp_path / "r.json", {"removed_rows": removed_rows}),
        "participants_tsv": write_table(bids, tmp_path / "p.tsv"),
    }


@pytest.mark.unit
def test_cohort_catalog_and_table_builders_contracts(tmp_path):
    rows = [
        [1, 1, 10.0, "9-12", "F", 1, 1, 1, 0, 1, "methylphenidate", 1],
        [2, 2, 11.0, "9-12", "M", 1, 0, 0, 0, 1, "lisdexamfetamine", 1],
        [3, 3, 12.0, "9-12", "M", 1, 0, 0, 0, 1, "Dextroamphetamine", 1],
        [4, 4, 8.0, "5-8", "F", 1, 0, 0, 0, 0, "no psychostimulant", 1],
        [5, 5, 7.0, "5-8", "M", 0, 0, 0, 0, 0, "no psychostimulant", 1],
        [6, 6, 3.0, "0-4", "F", 0, 0, 0, 0, 0, "no psychostimulant", 1],
        [7, 7, 14.0, "13-18", "F", 0, 0, 0, 0, 0, "no psychostimulant", 1],
        [8, 8, 9.0, "9-12", "M", 0, 0, 0, 0, 0, "no psychostimulant", 1],
        [9, 9, 9.0, "9-12", "F", 0, 0, 0, 0, 0, "no psychostimulant", 1],
        [10, 10, 9.0, "9-12", "M", 0, 0, 0, 0, 0, "no psychostimulant", 1],
    ]
    removed = [
        {"patient_group_id": 8, "drop_reason": "no_eeg_files"},
        {"patient_group_id": 9, "drop_reason": "non_confirmed_diagnosis"},
        {"patient_group_id": 10, "drop_reason": "medication_mismatch"},
    ]
    inputs = _write_synthetic_cohort(tmp_path, rows, removed)
    agg = cs.build_cohort_aggregates(
        **inputs,
        ec_subjects=["0001", "0002", "0003", "0004", "0005"],
        eo_subjects=[],
    )
    assert set(agg["groups"]) == set(cs.ALL_GROUPS) and agg["groups"]["analysed"]["n_children"] == 5
    agg_p = write_json(tmp_path / "cohort_aggregates.json", agg)

    labels_yaml = _CFG / "reports/decoding_labels.yaml"
    cohort_cfg = load_yaml_config(_CFG / "reports/decoding_cohort_table.yaml")
    cohort_cfg["paths"] = {"cohort_aggregates": agg_p, "labels": labels_yaml}
    df1, tex1 = dt.build_cohort_characteristics_table(cohort_cfg)
    assert int(df1.loc[0, "all_n"]) == 10 and r"\begin{tabular*}" in tex1

    desc_yaml = _CFG / "descriptors.yaml"
    cat_cfg = load_yaml_config(_CFG / "reports/descriptor_catalog_table.yaml")
    cat_cfg["paths"] = {"descriptors_yaml": desc_yaml, "labels": labels_yaml}
    df2, tex2 = dt.build_descriptor_catalog_table(cat_cfg)
    assert (
        len(df2) == 46 and set(dc.CSV_COLUMNS) == set(df2.columns) and "Alpha power (log)" in tex2
    )

    base = {
        **dict.fromkeys(("n_pos_best", "n_neg_best", "n_children_best"), 20),
        **dict.fromkeys(
            ("bal_acc_pct", "bal_acc_ci95_lo", "bal_acc_ci95_hi", "sens_pct", "spec_pct"), 60.0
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
    win_base = load_yaml_config(_CFG / "reports/decoding_winners_table.yaml")
    win_cfg = {
        **win_base,
        "target": "t1",
        "paths": {
            "chance_summary": ch_p,
            "descriptors_yaml": desc_yaml,
            "descriptor_catalog_table": _CFG / "reports/descriptor_catalog_table.yaml",
            "labels": labels_yaml,
        },
        "groups": [{"key": "all", "cohort": "c1", "label": "All", "tex_label": "All"}],
        "scopes": [{"scope": "EC_baseline", "label": "Eyes closed"}],
        "analyses": [
            {"series": "matched_eeg", "label": "Matched", "matched": True, "kind": "descriptors"},
            {
                "series": "matching_variables_only",
                "label": "Meta",
                "matched": False,
                "kind": "metadata",
            },
        ],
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

    with pytest.raises(ValueError):
        cs.build_cohort_aggregates(
            **_write_synthetic_cohort(
                tmp_path / "unreasoned",
                rows[:2],
                [],
            )
            | {
                "patients_metadata_csv": write_table(
                    pd.DataFrame(rows[:2], columns=_COLS), tmp_path / "unreasoned" / "raw.csv"
                ),
                "participants_tsv": write_table(
                    pd.DataFrame(rows[:1], columns=_COLS).assign(participant_id=["sub-0001"]),
                    tmp_path / "unreasoned" / "p.tsv",
                ),
            },
            ec_subjects=["0001"],
            eo_subjects=[],
        )

    bad_flag_rows = [list(rows[0]), list(rows[1])]
    bad_flag_rows[0][5] = 9
    with pytest.raises(ValueError):
        cs.build_cohort_aggregates(
            **_write_synthetic_cohort(tmp_path / "bad_flag", bad_flag_rows, []),
            ec_subjects=["0001", "0002"],
            eo_subjects=[],
        )

    with pytest.raises(KeyError):
        dt.build_decoding_winners_table({k: v for k, v in win_cfg.items() if k != "target"})
