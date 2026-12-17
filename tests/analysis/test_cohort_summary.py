"""Unit tests for zero-identifier cohort summary construction and invariants."""

from __future__ import annotations

import pandas as pd
import pytest

from eeg_adhd_epilepsy.analysis.cohort_summary import (
    ALL_GROUPS,
    ANALYSED_GROUPS,
    EXCLUDED_GROUPS,
    build_cohort_aggregates,
    normalize_cohort_aggregates,
)


def _raw_row(gid: int, sid: int, **kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "patient_group_id": gid,
        "study_id": sid,
        "age": 10.0,
        "age_group": "9-12",
        "sex": "F",
        "adhd": 1,
        "epilepsy": 1,
        "asm_resistant": 0,
        "autism": 0,
        "psychostimulant": 1,
        "psychostimulant_category": "methylphenidate",
        "first_eeg": 1,
    }
    return {**base, **kw}


def _bids_row(gid: int, sub: str, **kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "participant_id": sub,
        "patient_group_id": gid,
        "age": 10.0,
        "age_group": "9-12",
        "sex": "F",
        "adhd": 1,
        "epilepsy": 1,
        "asm_resistant": 0,
        "autism": 0,
        "psychostimulant": 1,
        "psychostimulant_category": "methylphenidate",
        "first_eeg": 1,
    }
    return {**base, **kw}


@pytest.mark.unit
def test_build_cohort_aggregates_precedence_and_zero_id_invariants(tmp_path):
    raw_df = pd.DataFrame(
        [
            _raw_row(1, 101, psychostimulant_category="methylphenidate"),
            _raw_row(
                2,
                102,
                psychostimulant_category="lisdexamfetamine",
                sex="M",
                age=14.0,
                age_group="13-18",
            ),
            _raw_row(3, 103, psychostimulant_category="dextroamphetamine", asm_resistant=1),
            _raw_row(4, 104, psychostimulant=0, psychostimulant_category="", autism=1),
            _raw_row(
                5,
                105,
                adhd=0,
                epilepsy=0,
                psychostimulant=0,
                psychostimulant_category="",
                age=7.0,
                age_group="5-8",
            ),
            _raw_row(
                6,
                106,
                adhd=None,
                age=None,
                age_group=None,
                sex=None,
                psychostimulant=0,
                psychostimulant_category="",
            ),
            _raw_row(7, 107, adhd=None),
            _raw_row(8, 108, adhd=0, psychostimulant=1, psychostimulant_category="methylphenidate"),
            _raw_row(
                9,
                109,
                adhd=0,
                psychostimulant=0,
                psychostimulant_category="",
                age=3.0,
                age_group="0-4",
            ),
            _raw_row(
                10,
                110,
                adhd=0,
                psychostimulant=0,
                psychostimulant_category="",
                age=11.0,
                age_group="9-12",
            ),
        ]
    )
    bids_df = pd.DataFrame(
        [
            _bids_row(1, "sub-0101", psychostimulant_category="methylphenidate"),
            _bids_row(
                2,
                "sub-0102",
                psychostimulant_category="lisdexamfetamine",
                sex="M",
                age=14.0,
                age_group="13-18",
            ),
            _bids_row(3, "sub-0103", psychostimulant_category="dextroamphetamine", asm_resistant=1),
            _bids_row(4, "sub-0104", psychostimulant=0, psychostimulant_category="", autism=1),
            _bids_row(
                5,
                "sub-0105",
                adhd=0,
                epilepsy=0,
                psychostimulant=0,
                psychostimulant_category="",
                age=7.0,
                age_group="5-8",
            ),
            _bids_row(
                9,
                "sub-0109",
                adhd=0,
                psychostimulant=0,
                psychostimulant_category="",
                age=3.0,
                age_group="0-4",
            ),
            _bids_row(
                10,
                "sub-0110",
                adhd=0,
                psychostimulant=0,
                psychostimulant_category="",
                age=11.0,
                age_group="9-12",
            ),
        ]
    )
    feat_df = pd.DataFrame(
        [
            {"subject": "0101", "condition": "EC_baseline", "band_alpha": 1.0},
            {"subject": "0102", "condition": "EO_baseline", "band_alpha": 1.0},
            {"subject": "0103", "condition": "EC_baseline", "band_alpha": 1.0},
            {"subject": "0104", "condition": "EO_baseline", "band_alpha": 1.0},
            {"subject": "0105", "condition": "EC_baseline", "band_alpha": 1.0},
            {"subject": "0109", "condition": "EC_baseline", "band_alpha": 1.0},
        ]
    )
    raw_p = tmp_path / "raw.csv"
    p_tsv = tmp_path / "participants.tsv"
    feat_p = tmp_path / "feat.parquet"
    rem_p = tmp_path / "removed.json"
    raw_df.to_csv(raw_p, index=False)
    bids_df.to_csv(p_tsv, sep="\t", index=False)
    feat_df.to_parquet(feat_p, index=False)
    rem_p.write_text(
        '{"removed_rows": [{"patient_group_id": 6, "drop_reason": "no_eeg_files"}, '
        '{"patient_group_id": 6, "drop_reason": "diagnosis_changed"}, '
        '{"patient_group_id": 7, "drop_reason": "non_confirmed_diagnosis"}, '
        '{"patient_group_id": 8, "drop_reason": "medication_mismatch"}]}',
        encoding="utf-8",
    )

    agg = build_cohort_aggregates(
        patients_metadata_csv=raw_p,
        removed_json=rem_p,
        participants_tsv=p_tsv,
        recording_features_parquet=feat_p,
    )
    groups = agg["groups"]
    assert set(groups) == set(ALL_GROUPS)
    assert groups["med_mph"]["n_children"] == 1
    assert groups["med_ldx"]["n_children"] == 1
    assert groups["med_other_stim"]["n_children"] == 1
    assert groups["adhd_stimulant"]["n_children"] == 3
    assert groups["analysed"]["n_children"] == 5
    assert groups["excl_missing_corrupt_eeg"]["n_children"] == 1
    assert groups["excl_uncertain_diag"]["n_children"] == 1
    assert groups["excl_med_mismatch"]["n_children"] == 1
    assert groups["excl_age_0_4"]["n_children"] == 1
    assert groups["excl_no_usable_rest"]["n_children"] == 1
    assert groups["excluded"]["n_children"] == 5
    assert groups["all"]["n_children"] == 10
    assert sum(groups[g]["n_children"] for g in ANALYSED_GROUPS) == 5
    assert sum(groups[g]["n_children"] for g in EXCLUDED_GROUPS) == 5

    # Reject identifier leakage if introduced into a copy before normalize_cohort_aggregates.
    bad = {
        "dataset_totals": agg["dataset_totals"],
        "groups": {k: dict(v) for k, v in groups.items()},
    }
    bad["groups"]["all"]["extra"] = "sub-0101"
    with pytest.raises(ValueError, match="Sensitive identifier token"):
        normalize_cohort_aggregates(bad)
