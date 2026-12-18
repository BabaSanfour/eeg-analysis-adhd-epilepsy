"""Zero-identifier cohort and exclusion-pathway aggregate summary builder."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.io import read_json, read_table, write_json

from eeg_adhd_epilepsy.analysis.dataset import descriptor_feature_columns
from eeg_adhd_epilepsy.analysis.privacy import assert_no_identifiers
from eeg_adhd_epilepsy.io.bids import bids_subject, read_participants
from eeg_adhd_epilepsy.metadata.cohort import (
    DROP_REASON_TO_EXCLUSION_GROUP,
    STIMULANT_CATEGORY_TO_KEY,
    patient_id_col,
    summarize_demographics,
    summarize_medications,
    validate_clinical_columns,
)
from eeg_adhd_epilepsy.metadata.patients import AGE_EXCLUDED_GROUP
from eeg_adhd_epilepsy.utils.artifacts import require_columns

__all__ = [
    "ALL_GROUPS",
    "ANALYSED_GROUPS",
    "EXCLUDED_GROUPS",
    "STIMULANT_SUBGROUPS",
    "build_cohort_aggregates",
    "main",
    "normalize_cohort_aggregates",
    "select_bids_cohort_ids",
    "usable_subjects_from_features",
]

STIMULANT_SUBGROUPS = ("med_mph", "med_ldx", "med_other_stim")
ANALYSED_GROUPS = ("adhd_stimulant", "adhd_no_medication", "non_adhd")
_PRE_EXCLUDED_GROUPS = ("excl_missing_corrupt_eeg", "excl_uncertain_diag", "excl_med_mismatch")
_POST_EXCLUDED_GROUPS = ("excl_age_0_4", "excl_no_usable_rest")
EXCLUDED_GROUPS = (*_PRE_EXCLUDED_GROUPS, *_POST_EXCLUDED_GROUPS)
ALL_GROUPS = (
    *STIMULANT_SUBGROUPS,
    *ANALYSED_GROUPS,
    "analysed",
    *EXCLUDED_GROUPS,
    "excluded",
    "all",
)
_COHORT_COMPARE_GROUPS = ("adhd_stimulant", "non_adhd")
_REP_COLS = ("age", "age_group", "sex", "psychostimulant", "psychostimulant_category")
_CLINICAL_COUNTS = (
    ("n_adhd_yes", "adhd_child", "yes"),
    ("n_adhd_no", "adhd_child", "no"),
    ("n_adhd_uncertain_missing", "adhd_child", "unc"),
    ("n_epilepsy_yes", "epilepsy_yes", None),
    ("n_asm_resistant", "asm_res", None),
    ("n_autism_yes", "autism_yes", None),
)
_DATASET_TOTAL_KEYS = (
    "raw_metadata_rows",
    "raw_unique_children",
    "clean_bids_rows",
    "clean_bids_unique_children",
    "pre_cleaning_excluded_children",
    "post_cleaning_excluded_children",
    "analysed_children",
    "excluded_children",
)


def usable_subjects_from_features(features_parquet: Path) -> tuple[set[str], set[str]]:
    """Return bare BIDS subject IDs with usable EC and EO descriptor rows."""
    path = Path(features_parquet).expanduser()
    df = read_table(path, drop_all_empty=False)
    require_columns(df, ("condition", "subject"), str(path))
    feature_cols = descriptor_feature_columns(df.columns)
    if not feature_cols:
        raise ValueError(f"No descriptor feature columns found in {path}.")
    usable_mask = df[feature_cols].notna().any(axis=1)
    if int((usable_mask & df["subject"].isna()).sum()):
        raise ValueError(f"{path}: usable feature rows contain missing subject entries.")
    usable = df.loc[usable_mask]
    return (
        {bids_subject(s) for s in usable.loc[usable["condition"] == "EC_baseline", "subject"]},
        {bids_subject(s) for s in usable.loc[usable["condition"] == "EO_baseline", "subject"]},
    )


def _representative_row(df: pd.DataFrame) -> pd.Series:
    """Select one representative row by ``first_eeg`` desc then youngest ``age``; fail on ties."""
    require_columns(df, ("first_eeg", "age"), "representative_row")
    if len(df) == 1:
        return df.iloc[0]
    work = df.assign(
        _first=pd.to_numeric(df["first_eeg"], errors="raise"),
        _age=pd.to_numeric(df["age"], errors="raise"),
    ).sort_values(["_first", "_age"], ascending=[False, True], na_position="last")
    top = work.iloc[0]
    same_first = work["_first"] == top["_first"]
    same_age = work["_age"].isna() if pd.isna(top["_age"]) else (work["_age"] == top["_age"])
    tied = work.loc[same_first & same_age]
    if len(tied) > 1:
        raise ValueError(
            f"Ambiguous representative row tie ({len(tied)} rows) after first_eeg and age."
        )
    return df.loc[tied.index[0]]


def _classify_bids_child_pool(
    bids_rows: pd.DataFrame,
) -> tuple[str, pd.DataFrame, bool, bool]:
    """Assign one BIDS child's group key, representative-candidate pool, and EC/EO flags."""
    age_ok = bids_rows["age_group"].astype(str).str.strip() != AGE_EXCLUDED_GROUP
    eligible = bids_rows.loc[age_ok & bids_rows["has_rest"]]
    if not eligible.empty:
        is_adhd = pd.to_numeric(eligible["adhd"], errors="raise").astype(int).eq(1)
        is_stim = pd.to_numeric(eligible["psychostimulant"], errors="raise").astype(int).eq(1)
        if not (pool := eligible.loc[is_adhd & is_stim]).empty:
            group_key = "adhd_stimulant"
        elif not (pool := eligible.loc[is_adhd]).empty:
            group_key = "adhd_no_medication"
        else:
            group_key, pool = "non_adhd", eligible
        return group_key, pool, bool(pool["has_ec"].any()), bool(pool["has_eo"].any())

    all_under_five = bool((~age_ok).all())
    older_rows = bids_rows.loc[age_ok]
    group_key = "excl_age_0_4" if all_under_five else "excl_no_usable_rest"
    pool = bids_rows if (all_under_five or older_rows.empty) else older_rows
    return group_key, pool, bool(bids_rows["has_ec"].any()), bool(bids_rows["has_eo"].any())


def _annotate_bids_rest_availability(
    participants_df: pd.DataFrame,
    ec_subjects: Sequence[str] | set[str],
    eo_subjects: Sequence[str] | set[str],
) -> pd.DataFrame:
    require_columns(participants_df, ("subject",), "participants.tsv")
    if int(participants_df["subject"].isna().sum()):
        raise ValueError("participants.tsv: column 'subject' contains missing values.")
    ec_set = {bids_subject(s) for s in ec_subjects}
    eo_set = {bids_subject(s) for s in eo_subjects}
    subjects = participants_df["subject"].map(bids_subject)
    has_ec = subjects.isin(ec_set)
    has_eo = subjects.isin(eo_set)
    return participants_df.assign(has_ec=has_ec, has_eo=has_eo, has_rest=has_ec | has_eo)


def select_bids_cohort_ids(
    participants_df: pd.DataFrame,
    *,
    ec_subjects: Sequence[str] | set[str],
    eo_subjects: Sequence[str] | set[str],
) -> tuple[list[str], list[str]]:
    """Return unique analysed IDs and main-comparison cohort IDs using the canonical BIDS rules."""
    id_col = patient_id_col(participants_df)
    require_columns(
        participants_df,
        (
            id_col,
            "subject",
            "age",
            "age_group",
            "sex",
            "adhd",
            "psychostimulant",
            "psychostimulant_category",
        ),
        "participants.tsv",
    )
    validate_clinical_columns(
        participants_df,
        "participants.tsv",
        binary_cols=("adhd", "psychostimulant"),
        allow_missing_binary=(),
        allow_missing_demographics=False,
    )
    annotated = _annotate_bids_rest_availability(participants_df, ec_subjects, eo_subjects)
    if int(annotated[id_col].isna().sum()):
        raise ValueError(f"participants.tsv: column {id_col!r} contains missing values.")
    analysed_ids: list[str] = []
    cohort_ids: list[str] = []
    for child_id, bids_rows in annotated.groupby(annotated[id_col].astype(str), sort=True):
        group_key, _, _, _ = _classify_bids_child_pool(bids_rows)
        if group_key in ANALYSED_GROUPS:
            analysed_ids.append(str(child_id))
        if group_key in _COHORT_COMPARE_GROUPS:
            cohort_ids.append(str(child_id))
    return analysed_ids, cohort_ids


def _summarize_subset(rows: pd.DataFrame, *, include_rest: bool) -> dict[str, Any]:
    is_empty = rows.empty
    raw_counts = np.array([], dtype=int) if is_empty else rows["n_raw_rows"].to_numpy(int)
    clin = {
        key: 0 if is_empty else int((rows[col] == target if target else rows[col]).sum())
        for key, col, target in _CLINICAL_COUNTS
    }
    return {
        "n_children": len(rows),
        "n_raw_recordings_total": int(raw_counts.sum()),
        "raw_recordings_per_child_median": float(np.median(raw_counts)) if len(raw_counts) else 0.0,
        "raw_recordings_per_child_min": int(raw_counts.min()) if len(raw_counts) else 0,
        "raw_recordings_per_child_max": int(raw_counts.max()) if len(raw_counts) else 0,
        **summarize_demographics(rows),
        **summarize_medications(rows),
        **clin,
        "n_with_ec": (0 if is_empty else int(rows["has_ec"].sum())) if include_rest else None,
        "n_with_eo": (0 if is_empty else int(rows["has_eo"].sum())) if include_rest else None,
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
    for key, group in groups.items():
        assert_no_identifiers(list(group), f"cohort_aggregates[{key}]")
    return {
        "dataset_totals": dict(agg_data["dataset_totals"]),
        "groups": {k: groups[k] for k in ALL_GROUPS},
    }


def _classify_child(
    raw_rows: pd.DataFrame, bids_rows: pd.DataFrame | None, reasons: set[str]
) -> dict[str, Any]:
    """Classify one child from raw and BIDS rows.

    Epilepsy and drug-resistant epilepsy use any-row occurrence across a child's
    visits, whereas autism follows the single representative row so
    longitudinally changed autism labels match the paper's Table S1 counts.
    """
    adhd_values = set(raw_rows["adhd"].dropna().astype(int))
    stim_subgroup, has_ec, has_eo = None, False, False
    if bids_rows is None or bids_rows.empty:
        matched_reason = next((r for r in DROP_REASON_TO_EXCLUSION_GROUP if r in reasons), None)
        if matched_reason is None:
            raise ValueError("Child absent from BIDS participants.tsv has no recorded drop reason.")
        group_key = DROP_REASON_TO_EXCLUSION_GROUP[matched_reason]
        representative = _representative_row(raw_rows)
    else:
        group_key, pool, has_ec, has_eo = _classify_bids_child_pool(bids_rows)
        representative = _representative_row(pool)
        if group_key == "adhd_stimulant":
            cat = str(representative["psychostimulant_category"]).strip().lower()
            if cat not in STIMULANT_CATEGORY_TO_KEY:
                raise ValueError(f"Unmapped stimulant category {cat!r} for adhd_stimulant child.")
            stim_subgroup = STIMULANT_CATEGORY_TO_KEY[cat]

    record = {col: representative[col] for col in _REP_COLS}
    record["group"], record["stim_subgroup"] = group_key, stim_subgroup
    record["is_analysed"] = group_key in ANALYSED_GROUPS
    record["n_raw_rows"] = len(raw_rows)
    record["has_ec"], record["has_eo"] = has_ec, has_eo
    record["adhd_child"] = "yes" if adhd_values == {1} else ("no" if adhd_values == {0} else "unc")
    for dst, src in (("epilepsy_yes", "epilepsy"), ("asm_res", "asm_resistant")):
        record[dst] = int(raw_rows[src].dropna().astype(int).eq(1).any())
    aut_val = representative["autism"]
    record["autism_yes"] = int(pd.notna(aut_val) and int(aut_val) == 1)
    return record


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
    raw_path = Path(patients_metadata_csv).expanduser()
    raw_df = read_table(raw_path, drop_all_empty=False)
    validate_clinical_columns(
        raw_df,
        str(raw_path),
        binary_cols=("adhd", "epilepsy", "autism", "asm_resistant", "first_eeg"),
        allow_missing_binary=("adhd", "epilepsy", "autism"),
        allow_missing_demographics=True,
    )

    rem_path = Path(removed_json).expanduser()
    rem_payload = read_json(rem_path)
    if "removed_rows" not in rem_payload:
        raise KeyError(f"Missing required key 'removed_rows' in {rem_path}.")
    rem_df = pd.DataFrame(rem_payload["removed_rows"])

    if participants_tsv is None and bids_root is None:
        raise ValueError("Provide either participants_tsv or bids_root.")
    part_path = (
        Path(participants_tsv)
        if participants_tsv is not None
        else Path(bids_root) / "participants.tsv"
    )
    bids_df = read_participants(part_path)
    validate_clinical_columns(
        bids_df,
        str(part_path),
        binary_cols=("adhd", "epilepsy", "autism", "asm_resistant", "first_eeg"),
        allow_missing_binary=(),
        allow_missing_demographics=False,
    )

    if ec_subjects is None or eo_subjects is None:
        if recording_features_parquet is None:
            raise ValueError(
                "Provide recording_features_parquet when ec_subjects and eo_subjects are unset."
            )
        ec_set, eo_set = usable_subjects_from_features(Path(recording_features_parquet))
    else:
        ec_set = {bids_subject(s) for s in ec_subjects}
        eo_set = {bids_subject(s) for s in eo_subjects}
    bids_df = _annotate_bids_rest_availability(bids_df, ec_set, eo_set)

    raw_id_col, bids_id_col = patient_id_col(raw_df), patient_id_col(bids_df)
    if int(raw_df[raw_id_col].isna().sum()) or int(bids_df[bids_id_col].isna().sum()):
        raise ValueError("Child identifier column contains missing values.")
    raw_by = {int(g): grp for g, grp in raw_df.groupby(raw_df[raw_id_col].astype(int))}
    bids_by = {int(g): grp for g, grp in bids_df.groupby(bids_df[bids_id_col].astype(int))}
    if rem_df.empty:
        rem_by: dict[int, set[str]] = {}
    else:
        require_columns(rem_df, (raw_id_col, "drop_reason"), str(rem_path))
        if int(rem_df[raw_id_col].isna().sum()) or int(rem_df["drop_reason"].isna().sum()):
            raise ValueError(f"{rem_path}: removed_rows contains missing ID or drop_reason.")
        rem_by = {
            int(g): set(grp["drop_reason"].astype(str))
            for g, grp in rem_df.groupby(rem_df[raw_id_col].astype(int))
        }

    missing_reason_count = sum(
        1
        for gid in raw_by
        if gid not in bids_by
        and not any(r in rem_by.get(gid, set()) for r in DROP_REASON_TO_EXCLUSION_GROUP)
    )
    if missing_reason_count:
        raise ValueError(
            f"{missing_reason_count} child(ren) absent from BIDS participants.tsv "
            "have no recorded drop reason."
        )

    child_df = pd.DataFrame(
        [
            _classify_child(
                raw_rows,
                bids_by[gid] if gid in bids_by else None,
                rem_by[gid] if gid in rem_by else set(),
            )
            for gid, raw_rows in sorted(raw_by.items())
        ]
    )
    subsets = [
        *((mk, child_df["stim_subgroup"] == mk, True) for mk in STIMULANT_SUBGROUPS),
        *((ak, child_df["group"] == ak, True) for ak in ANALYSED_GROUPS),
        ("analysed", child_df["is_analysed"], True),
        *((pk, child_df["group"] == pk, False) for pk in _PRE_EXCLUDED_GROUPS),
        *((sk, child_df["group"] == sk, True) for sk in _POST_EXCLUDED_GROUPS),
        ("excluded", ~child_df["is_analysed"], False),
        ("all", pd.Series(True, index=child_df.index), False),
    ]
    n_analysed = int(child_df["is_analysed"].sum())
    n_bids_children = len(bids_by)
    n_raw_children = len(raw_by)
    total_values = (
        len(raw_df),
        n_raw_children,
        len(bids_df),
        n_bids_children,
        n_raw_children - n_bids_children,
        n_bids_children - n_analysed,
        n_analysed,
        n_raw_children - n_analysed,
    )
    groups = {
        key: _summarize_subset(child_df.loc[mask], include_rest=inc) for key, mask, inc in subsets
    }
    return normalize_cohort_aggregates(
        {
            "dataset_totals": dict(zip(_DATASET_TOTAL_KEYS, total_values, strict=True)),
            "groups": groups,
        }
    )


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point to compute zero-ID cohort summary aggregates from pipeline outputs."""
    parser = argparse.ArgumentParser(description="Build zero-ID cohort characteristics JSON.")
    for flag in ("--patients-metadata", "--removed-json", "--recording-features", "--output"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--participants-tsv", type=Path, default=None)
    parser.add_argument("--bids-root", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.participants_tsv is None and args.bids_root is None:
        parser.error("One of --participants-tsv or --bids-root is required.")
    result = build_cohort_aggregates(
        patients_metadata_csv=args.patients_metadata,
        removed_json=args.removed_json,
        participants_tsv=args.participants_tsv,
        bids_root=args.bids_root,
        recording_features_parquet=args.recording_features,
    )
    return write_json(Path(args.output).expanduser().resolve(), result)


def cli() -> None:
    """Console entry point registered as ``eeg-cohort-summary``."""
    main()


if __name__ == "__main__":
    cli()
