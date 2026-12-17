"""Zero-identifier cohort and exclusion-pathway aggregate summary builder."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.io import read_json, read_table, write_json

from eeg_adhd_epilepsy.analysis.decoding_summary import assert_no_identifiers
from eeg_adhd_epilepsy.io.bids import bids_subject, read_participants
from eeg_adhd_epilepsy.metadata.cohort import (
    patient_id_col,
    summarize_demographics,
    summarize_medications,
)

__all__ = [
    "ALL_GROUPS",
    "ANALYSED_GROUPS",
    "EXCLUDED_GROUPS",
    "STIMULANT_SUBGROUPS",
    "build_cohort_aggregates",
    "main",
    "normalize_cohort_aggregates",
    "usable_subjects_from_features",
]

STIMULANT_SUBGROUPS = ("med_mph", "med_ldx", "med_other_stim")
ANALYSED_GROUPS = ("adhd_stimulant", "adhd_no_medication", "non_adhd")
_PRE_EXCL = ("excl_missing_corrupt_eeg", "excl_uncertain_diag", "excl_med_mismatch")
_POST_EXCL = ("excl_age_0_4", "excl_no_usable_rest")
EXCLUDED_GROUPS = (*_PRE_EXCL, *_POST_EXCL)
ALL_GROUPS = (
    *STIMULANT_SUBGROUPS,
    *ANALYSED_GROUPS,
    "analysed",
    *EXCLUDED_GROUPS,
    "excluded",
    "all",
)
_REASON_TO_GROUP = {
    "no_eeg_files": "excl_missing_corrupt_eeg",
    "missing_or_corrupt_eeg_file": "excl_missing_corrupt_eeg",
    "non_confirmed_diagnosis": "excl_uncertain_diag",
    "diagnosis_changed": "excl_uncertain_diag",
    "missing_diagnosis": "excl_uncertain_diag",
    "medication_mismatch": "excl_med_mismatch",
}
_STIM_KEY = {"methylphenidate": "med_mph", "lisdexamfetamine": "med_ldx"}
_REP_COLS = ("age", "age_group", "sex", "psychostimulant", "psychostimulant_category")
_CLIN = (
    ("n_adhd_yes", "adhd_child", "yes"),
    ("n_adhd_no", "adhd_child", "no"),
    ("n_adhd_uncertain_missing", "adhd_child", "unc"),
    ("n_epilepsy_yes", "epilepsy_yes", None),
    ("n_asm_resistant", "asm_res", None),
    ("n_autism_yes", "autism_yes", None),
)


def usable_subjects_from_features(features_parquet: Path) -> tuple[set[str], set[str]]:
    """Return bare BIDS subject IDs with usable EC and EO descriptor rows."""
    df = read_table(Path(features_parquet).expanduser(), drop_all_empty=False)
    fcols = [c for c in df.columns if str(c).startswith(("band_", "param_", "complexity_"))]
    u = df.loc[df[fcols].notna().any(axis=1)] if fcols else df
    return tuple(
        {bids_subject(s) for s in u.loc[u["condition"] == c, "subject"].dropna()}
        for c in ("EC_baseline", "EO_baseline")
    )


def _first_row(df: pd.DataFrame) -> pd.Series:
    w = df.assign(
        _f=pd.to_numeric(df.get("first_eeg", 0), errors="coerce").fillna(0),
        _a=pd.to_numeric(df.get("age"), errors="coerce"),
    )
    ties = [c for c in ("subject", "study_id") if c in w.columns]
    asc = [False, True, *([True] * len(ties))]
    return w.sort_values(["_f", "_a", *ties], ascending=asc, na_position="last").iloc[0]


def _summarize_subset(rows: pd.DataFrame, *, include_rest: bool) -> dict[str, Any]:
    e = rows.empty
    rc = np.array([], int) if e else rows["n_raw_rows"].to_numpy(int)
    return {
        "n_children": len(rows),
        "n_raw_recordings_total": int(rc.sum()),
        "raw_recordings_per_child_median": float(np.median(rc)) if len(rc) else 0.0,
        "raw_recordings_per_child_min": int(rc.min()) if len(rc) else 0,
        "raw_recordings_per_child_max": int(rc.max()) if len(rc) else 0,
        **summarize_demographics(rows),
        **summarize_medications(rows),
        **{k: 0 if e else int((rows[c] == v if v else rows[c]).sum()) for k, c, v in _CLIN},
        "n_with_ec": (0 if e else int(rows["has_ec"].sum())) if include_rest else None,
        "n_with_eo": (0 if e else int(rows["has_eo"].sum())) if include_rest else None,
    }


def normalize_cohort_aggregates(
    agg_data: Mapping[str, Any], med_subgroups_data: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Validate and normalize a zero-ID cohort aggregate dictionary."""
    groups = {str(k): dict(v) for k, v in agg_data["groups"].items()}
    if med_subgroups_data is not None:
        groups.update({k: dict(med_subgroups_data["groups"][k]) for k in STIMULANT_SUBGROUPS})
    if missing := [k for k in ALL_GROUPS if k not in groups]:
        raise ValueError(f"Cohort aggregate JSON is missing required groups: {missing}")
    for k, g in groups.items():
        assert_no_identifiers(list(g), f"cohort_aggregates[{k}]")
    return {
        "dataset_totals": dict(agg_data["dataset_totals"]),
        "groups": {k: groups[k] for k in ALL_GROUPS},
    }


def _classify_child(
    r_rows: pd.DataFrame, b_rows: pd.DataFrame | None, reasons: set[str]
) -> dict[str, Any]:
    adhd_v = set(pd.to_numeric(r_rows["adhd"], errors="coerce").dropna().astype(int))
    stim_sub, has_ec, has_eo = None, False, False
    if b_rows is None or b_rows.empty:
        ch = next((r for r in _REASON_TO_GROUP if r in reasons), "medication_mismatch")
        grp_k, rep = _REASON_TO_GROUP.get(ch, "excl_med_mismatch"), _first_row(r_rows)
    else:
        age_ok = b_rows["age_group"].astype(str).str.strip() != "0-4"
        elig = b_rows.loc[age_ok & b_rows["has_rest"]]
        if not elig.empty:
            is_a = pd.to_numeric(elig["adhd"], errors="coerce").fillna(0).eq(1)
            is_s = pd.to_numeric(elig["psychostimulant"], errors="coerce").fillna(0).eq(1)
            if not (pool := elig.loc[is_a & is_s]).empty:
                grp_k, rep = "adhd_stimulant", _first_row(pool)
                cat = str(rep.get("psychostimulant_category", "")).strip().lower()
                stim_sub = _STIM_KEY.get(cat, "med_other_stim")
            elif not (pool := elig.loc[is_a]).empty:
                grp_k, rep = "adhd_no_medication", _first_row(pool)
            else:
                grp_k, pool, rep = "non_adhd", elig, _first_row(elig)
            has_ec, has_eo = bool(pool["has_ec"].any()), bool(pool["has_eo"].any())
        else:
            all_y, ge5 = (~age_ok).all(), b_rows.loc[age_ok]
            grp_k = "excl_age_0_4" if all_y else "excl_no_usable_rest"
            rep = _first_row(b_rows if all_y or ge5.empty else ge5)
            has_ec, has_eo = bool(b_rows["has_ec"].any()), bool(b_rows["has_eo"].any())
    rec = {k: rep.get(k) for k in _REP_COLS}
    rec["group"], rec["stim_subgroup"] = grp_k, stim_sub
    rec["is_analysed"], rec["n_raw_rows"] = grp_k in ANALYSED_GROUPS, len(r_rows)
    rec["has_ec"], rec["has_eo"] = has_ec, has_eo
    rec["adhd_child"] = "yes" if adhd_v == {1} else ("no" if adhd_v == {0} else "unc")
    for dst, src in (("epilepsy_yes", "epilepsy"), ("asm_res", "asm_resistant")):
        rec[dst] = int(pd.to_numeric(r_rows[src], errors="coerce").fillna(0).eq(1).any())
    rec["autism_yes"] = int(pd.to_numeric(rep.get("autism"), errors="coerce") == 1)
    return rec


def build_cohort_aggregates(
    *,
    patients_metadata_csv: Path,
    removed_json: Path,
    participants_tsv: Path | None = None,
    bids_root: Path | None = None,
    recording_features_parquet: Path | None = None,
    ec_subjects: Sequence[str] | None = None,
    eo_subjects: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute mutually exclusive child-level cohort and exclusion aggregates (zero IDs)."""
    raw_df = read_table(Path(patients_metadata_csv).expanduser(), drop_all_empty=False)
    rem_df = pd.DataFrame(read_json(Path(removed_json).expanduser()).get("removed_rows", []))
    bids_df = read_participants(Path(participants_tsv or Path(bids_root) / "participants.tsv"))
    if ec_subjects is not None and eo_subjects is not None:
        ec_s, eo_s = {bids_subject(s) for s in ec_subjects}, {bids_subject(s) for s in eo_subjects}
    else:
        ec_s, eo_s = usable_subjects_from_features(Path(recording_features_parquet))
    has_ec, has_eo = bids_df["subject"].isin(ec_s), bids_df["subject"].isin(eo_s)
    bids_df = bids_df.assign(has_ec=has_ec, has_eo=has_eo, has_rest=has_ec | has_eo)
    ic, bc = patient_id_col(raw_df), patient_id_col(bids_df)
    raw_by = {int(g): grp for g, grp in raw_df.groupby(raw_df[ic].astype(int))}
    bids_by = {int(g): grp for g, grp in bids_df.groupby(bids_df[bc].astype(int))}
    rem_g = rem_df.groupby(rem_df[ic].astype(int)) if not rem_df.empty and ic in rem_df else ()
    rem_by = {int(g): set(grp["drop_reason"].dropna().astype(str)) for g, grp in rem_g}
    cdf = pd.DataFrame(
        [
            _classify_child(r, bids_by.get(g), rem_by.get(g, set()))
            for g, r in sorted(raw_by.items())
        ]
    )
    subsets = [
        *((mk, cdf["stim_subgroup"] == mk, True) for mk in STIMULANT_SUBGROUPS),
        *((ak, cdf["group"] == ak, True) for ak in ANALYSED_GROUPS),
        ("analysed", cdf["is_analysed"], True),
        *((pk, cdf["group"] == pk, False) for pk in _PRE_EXCL),
        *((sk, cdf["group"] == sk, True) for sk in _POST_EXCL),
        ("excluded", ~cdf["is_analysed"], False),
        ("all", pd.Series(True, index=cdf.index), False),
    ]
    n_a, n_b, n_r = int(cdf["is_analysed"].sum()), len(bids_by), len(raw_by)
    t_k = (
        "raw_metadata_rows raw_unique_children clean_bids_rows clean_bids_unique_children "
        "pre_cleaning_excluded_children post_cleaning_excluded_children "
        "analysed_children excluded_children"
    ).split()
    t_v = (len(raw_df), n_r, len(bids_df), n_b, n_r - n_b, n_b - n_a, n_a, n_r - n_a)
    groups = {k: _summarize_subset(cdf.loc[m], include_rest=inc) for k, m, inc in subsets}
    return normalize_cohort_aggregates(
        {"dataset_totals": dict(zip(t_k, t_v, strict=True)), "groups": groups}
    )


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point to compute zero-ID cohort summary aggregates from pipeline outputs."""
    p = argparse.ArgumentParser(description="Build zero-ID cohort characteristics JSON.")
    for f in "--patients-metadata --removed-json --recording-features --output".split():
        p.add_argument(f, type=Path, required=True)
    for f in ("--participants-tsv", "--bids-root"):
        p.add_argument(f, type=Path, default=None)
    a = p.parse_args(argv)
    kw = dict(
        patients_metadata_csv=a.patients_metadata,
        removed_json=a.removed_json,
        participants_tsv=a.participants_tsv,
        bids_root=a.bids_root,
        recording_features_parquet=a.recording_features,
    )
    return write_json(Path(a.output).expanduser().resolve(), build_cohort_aggregates(**kw))


def cli() -> None:
    """Console entry point registered as ``eeg-cohort-summary``."""
    main()


if __name__ == "__main__":
    cli()
