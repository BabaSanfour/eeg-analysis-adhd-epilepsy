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

__all__ = [
    "ANALYSED_GROUPS",
    "ALL_GROUPS",
    "EXCLUDED_GROUPS",
    "PRECLEAN_REASON_PRIORITY",
    "STIMULANT_SUBGROUPS",
    "build_cohort_aggregates",
    "main",
    "normalize_cohort_aggregates",
]

STIMULANT_SUBGROUPS: tuple[str, ...] = ("med_mph", "med_ldx", "med_other_stim")
ANALYSED_GROUPS: tuple[str, ...] = ("adhd_stimulant", "adhd_no_medication", "non_adhd")
PRECLEAN_EXCLUDED_GROUPS: tuple[str, ...] = (
    "excl_missing_corrupt_eeg",
    "excl_uncertain_diag",
    "excl_med_mismatch",
)
POSTCLEAN_EXCLUDED_GROUPS: tuple[str, ...] = ("excl_age_0_4", "excl_no_usable_rest")
EXCLUDED_GROUPS: tuple[str, ...] = (*PRECLEAN_EXCLUDED_GROUPS, *POSTCLEAN_EXCLUDED_GROUPS)
ALL_GROUPS: tuple[str, ...] = (
    *STIMULANT_SUBGROUPS,
    *ANALYSED_GROUPS,
    "analysed",
    *EXCLUDED_GROUPS,
    "excluded",
    "all",
)

PRECLEAN_REASON_PRIORITY: tuple[str, ...] = (
    "no_eeg_files",
    "missing_or_corrupt_eeg_file",
    "non_confirmed_diagnosis",
    "diagnosis_changed",
    "missing_diagnosis",
    "medication_mismatch",
)

_REASON_TO_GROUP: dict[str, str] = {
    "no_eeg_files": "excl_missing_corrupt_eeg",
    "missing_or_corrupt_eeg_file": "excl_missing_corrupt_eeg",
    "non_confirmed_diagnosis": "excl_uncertain_diag",
    "diagnosis_changed": "excl_uncertain_diag",
    "missing_diagnosis": "excl_uncertain_diag",
    "medication_mismatch": "excl_med_mismatch",
}

_SENSITIVE_TEXT_TOKENS: tuple[str, ...] = (
    "participant_id",
    "patient_group_id",
    "subject_id",
    "study_id",
    "pid_hash",
    "sub-",
)

_COUNT_FIELDS: tuple[str, ...] = (
    "n_children",
    "n_raw_recordings_total",
    "n_bids_children",
    "n_bids_recordings_total",
    "age_n_known",
    "age_n_missing",
    "n_age_0_4",
    "n_age_5_8",
    "n_age_9_12",
    "n_age_13_18",
    "n_age_gt_18_completed_years",
    "n_age_missing",
    "n_female",
    "n_male",
    "n_sex_missing",
    "n_adhd_yes",
    "n_adhd_no",
    "n_adhd_uncertain_missing",
    "n_epilepsy_yes",
    "n_epilepsy_no",
    "n_epilepsy_missing",
    "n_asm_resistant",
    "n_autism_yes",
    "n_autism_no",
    "n_autism_missing",
    "n_med_mph",
    "n_med_ldx",
    "n_med_other_stim",
    "n_med_none",
)


def _assert_zero_identifiers_recursive(obj: Any, context: str) -> None:
    if isinstance(obj, Mapping):
        assert_no_identifiers([str(k) for k in obj], context)
        for val in obj.values():
            _assert_zero_identifiers_recursive(val, context)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_zero_identifiers_recursive(item, context)
    elif isinstance(obj, str):
        low = obj.lower()
        for tok in _SENSITIVE_TEXT_TOKENS:
            if tok in low:
                raise ValueError(f"Sensitive identifier token {tok!r} found in {context}.")


def _usable_subjects_from_features(features_parquet: Path) -> tuple[set[str], set[str]]:
    df = read_table(Path(features_parquet).expanduser(), drop_all_empty=False)
    if "subject" not in df.columns or "condition" not in df.columns:
        raise ValueError(
            f"Recording feature table {features_parquet} must hold 'subject' and 'condition'."
        )
    feat_cols = [c for c in df.columns if str(c).startswith(("band_", "param_", "complexity_"))]
    if feat_cols:
        usable = df.loc[df[feat_cols].notna().any(axis=1)]
    else:
        usable = df
    ec_subs = {
        bids_subject(s)
        for s in usable.loc[usable["condition"] == "EC_baseline", "subject"].dropna()
    }
    eo_subs = {
        bids_subject(s)
        for s in usable.loc[usable["condition"] == "EO_baseline", "subject"].dropna()
    }
    return ec_subs, eo_subs


def _classify_med(row: pd.Series) -> str:
    on_stim = pd.to_numeric(row.get("psychostimulant", 0), errors="coerce")
    if pd.isna(on_stim) or int(on_stim) != 1:
        return "none"
    cat = str(row.get("psychostimulant_category", "")).strip().lower()
    if cat == "methylphenidate":
        return "mph"
    if cat == "lisdexamfetamine":
        return "ldx"
    return "other_stim"


def _age_bucket(row: pd.Series) -> str:
    raw_ag = row.get("age_group")
    if pd.notna(raw_ag):
        txt = str(raw_ag).strip()
        if txt in {"0-4", "5-8", "9-12", "13-18"}:
            return txt
    age_val = pd.to_numeric(row.get("age"), errors="coerce")
    if pd.isna(age_val):
        return "missing"
    yrs = float(age_val)
    if yrs < 5.0:
        return "0-4"
    if yrs < 9.0:
        return "5-8"
    if yrs < 13.0:
        return "9-12"
    if yrs < 19.0:
        return "13-18"
    return "gt_18"


def _pick_representative(frame: pd.DataFrame) -> pd.Series:
    sort_cols: list[str] = []
    ascending: list[bool] = []
    work = frame.copy()
    if "first_eeg" in work.columns:
        work["_first"] = pd.to_numeric(work["first_eeg"], errors="coerce").fillna(0)
        sort_cols.append("_first")
        ascending.append(False)
    if "age" in work.columns:
        work["_age_ok"] = pd.to_numeric(work["age"], errors="coerce").notna().astype(int)
        work["_age_num"] = pd.to_numeric(work["age"], errors="coerce")
        sort_cols.extend(["_age_ok", "_age_num"])
        ascending.extend([False, True])
    for tie in ("subject", "study_id"):
        if tie in work.columns:
            sort_cols.append(tie)
            ascending.append(True)
    if sort_cols:
        work = work.sort_values(sort_cols, ascending=ascending, na_position="last")
    return work.iloc[0]


def _summarize_child_subset(rows: pd.DataFrame, *, include_rest: bool) -> dict[str, Any]:
    if rows.empty:
        return {
            "n_children": 0,
            "n_raw_recordings_total": 0,
            "raw_recordings_per_child_median": 0.0,
            "raw_recordings_per_child_min": 0,
            "raw_recordings_per_child_max": 0,
            "n_children_multi_raw_recordings": 0,
            "n_bids_children": 0,
            "n_bids_recordings_total": 0,
            "age_n_known": 0,
            "age_n_missing": 0,
            "age_median": None,
            "age_q25": None,
            "age_q75": None,
            "age_min": None,
            "age_max": None,
            "n_age_0_4": 0,
            "n_age_5_8": 0,
            "n_age_9_12": 0,
            "n_age_13_18": 0,
            "n_age_gt_18_completed_years": 0,
            "n_age_missing": 0,
            "n_female": 0,
            "n_male": 0,
            "n_sex_missing": 0,
            "n_adhd_yes": 0,
            "n_adhd_no": 0,
            "n_adhd_uncertain_missing": 0,
            "n_epilepsy_yes": 0,
            "n_epilepsy_no": 0,
            "n_epilepsy_missing": 0,
            "n_asm_resistant": 0,
            "n_asm_resistant_without_epilepsy": 0,
            "n_autism_yes": 0,
            "n_autism_no": 0,
            "n_autism_missing": 0,
            "n_med_mph": 0,
            "n_med_ldx": 0,
            "n_med_other_stim": 0,
            "n_med_none": 0,
            "n_with_ec": 0 if include_rest else None,
            "n_with_eo": 0 if include_rest else None,
            "n_with_ec_bids_subset": 0,
            "n_with_eo_bids_subset": 0,
        }
    ages = pd.to_numeric(rows["age"], errors="coerce").dropna().to_numpy(dtype=float)
    raw_counts = rows["n_raw_rows"].to_numpy(dtype=int)
    ec_bids = int(rows["has_ec"].fillna(False).astype(bool).sum())
    eo_bids = int(rows["has_eo"].fillna(False).astype(bool).sum())
    return {
        "n_children": int(len(rows)),
        "n_raw_recordings_total": int(raw_counts.sum()),
        "raw_recordings_per_child_median": float(np.median(raw_counts)),
        "raw_recordings_per_child_min": int(raw_counts.min()),
        "raw_recordings_per_child_max": int(raw_counts.max()),
        "n_children_multi_raw_recordings": int(np.sum(raw_counts > 1)),
        "n_bids_children": int((rows["n_bids_rows"] > 0).sum()),
        "n_bids_recordings_total": int(rows["n_bids_rows"].sum()),
        "age_n_known": int(len(ages)),
        "age_n_missing": int(len(rows) - len(ages)),
        "age_median": float(np.median(ages)) if len(ages) else None,
        "age_q25": float(np.percentile(ages, 25)) if len(ages) else None,
        "age_q75": float(np.percentile(ages, 75)) if len(ages) else None,
        "age_min": float(np.min(ages)) if len(ages) else None,
        "age_max": float(np.max(ages)) if len(ages) else None,
        "n_age_0_4": int((rows["age_bucket"] == "0-4").sum()),
        "n_age_5_8": int((rows["age_bucket"] == "5-8").sum()),
        "n_age_9_12": int((rows["age_bucket"] == "9-12").sum()),
        "n_age_13_18": int((rows["age_bucket"] == "13-18").sum()),
        "n_age_gt_18_completed_years": int((rows["age_bucket"] == "gt_18").sum()),
        "n_age_missing": int((rows["age_bucket"] == "missing").sum()),
        "n_female": int((rows["sex_clean"] == "F").sum()),
        "n_male": int((rows["sex_clean"] == "M").sum()),
        "n_sex_missing": int((rows["sex_clean"] == "missing").sum()),
        "n_adhd_yes": int((rows["adhd_child"] == "yes").sum()),
        "n_adhd_no": int((rows["adhd_child"] == "no").sum()),
        "n_adhd_uncertain_missing": int((rows["adhd_child"] == "uncertain_missing").sum()),
        "n_epilepsy_yes": int((rows["epilepsy_child"] == "yes").sum()),
        "n_epilepsy_no": int((rows["epilepsy_child"] == "no").sum()),
        "n_epilepsy_missing": int((rows["epilepsy_child"] == "missing").sum()),
        "n_asm_resistant": int((rows["asm_resistant_child"] == 1).sum()),
        "n_asm_resistant_without_epilepsy": int(
            ((rows["asm_resistant_child"] == 1) & (rows["epilepsy_child"] != "yes")).sum()
        ),
        "n_autism_yes": int((rows["autism_child"] == "yes").sum()),
        "n_autism_no": int((rows["autism_child"] == "no").sum()),
        "n_autism_missing": int((rows["autism_child"] == "missing").sum()),
        "n_med_mph": int((rows["med_group"] == "mph").sum()),
        "n_med_ldx": int((rows["med_group"] == "ldx").sum()),
        "n_med_other_stim": int((rows["med_group"] == "other_stim").sum()),
        "n_med_none": int((rows["med_group"] == "none").sum()),
        "n_with_ec": ec_bids if include_rest else None,
        "n_with_eo": eo_bids if include_rest else None,
        "n_with_ec_bids_subset": ec_bids,
        "n_with_eo_bids_subset": eo_bids,
    }


def _verify_group_invariants(groups: Mapping[str, Mapping[str, Any]]) -> None:
    for field in _COUNT_FIELDS:
        s_stim = sum(int(groups[k][field]) for k in STIMULANT_SUBGROUPS)
        if s_stim != int(groups["adhd_stimulant"][field]):
            raise AssertionError(f"{field}: sum(stimulant subgroups) != adhd_stimulant")
        s_ana = sum(int(groups[k][field]) for k in ANALYSED_GROUPS)
        s_exc = sum(int(groups[k][field]) for k in EXCLUDED_GROUPS)
        if s_ana != int(groups["analysed"][field]):
            raise AssertionError(f"{field}: sum(analysed groups) != analysed")
        if s_exc != int(groups["excluded"][field]):
            raise AssertionError(f"{field}: sum(excluded groups) != excluded")
        if int(groups["analysed"][field]) + int(groups["excluded"][field]) != int(
            groups["all"][field]
        ):
            raise AssertionError(f"{field}: analysed + excluded != all")

    for field in ("n_with_ec", "n_with_eo"):
        s_stim = sum(int(groups[k][field]) for k in STIMULANT_SUBGROUPS)
        if s_stim != int(groups["adhd_stimulant"][field]):
            raise AssertionError(f"{field}: sum(stimulant subgroups) != adhd_stimulant")
        s_ana = sum(int(groups[k][field]) for k in ANALYSED_GROUPS)
        if s_ana != int(groups["analysed"][field]):
            raise AssertionError(f"{field}: sum(analysed groups) != analysed")
        if groups["excl_no_usable_rest"][field] != 0:
            raise AssertionError(f"{field} in excl_no_usable_rest must equal 0")
        for col_k in (*PRECLEAN_EXCLUDED_GROUPS, "excluded", "all"):
            if groups[col_k][field] is not None:
                raise AssertionError(f"{field} in {col_k} must be None")

    for k in ALL_GROUPS:
        g = groups[k]
        n = int(g["n_children"])
        age_sum = (
            int(g["n_age_0_4"])
            + int(g["n_age_5_8"])
            + int(g["n_age_9_12"])
            + int(g["n_age_13_18"])
            + int(g["n_age_missing"])
        )
        if age_sum != n:
            raise AssertionError(f"{k}: age categories sum ({age_sum}) != n_children ({n})")
        if int(g["n_female"]) + int(g["n_male"]) + int(g["n_sex_missing"]) != n:
            raise AssertionError(f"{k}: sex categories do not sum to n_children")
        if int(g["n_adhd_yes"]) + int(g["n_adhd_no"]) + int(g["n_adhd_uncertain_missing"]) != n:
            raise AssertionError(f"{k}: ADHD categories do not sum to n_children")
        if int(g["n_epilepsy_yes"]) + int(g["n_epilepsy_no"]) + int(g["n_epilepsy_missing"]) != n:
            raise AssertionError(f"{k}: epilepsy categories do not sum to n_children")
        if int(g["n_asm_resistant_without_epilepsy"]) != 0:
            raise AssertionError(f"{k}: drug-resistant epilepsy without confirmed epilepsy")
        if int(g["n_autism_yes"]) + int(g["n_autism_no"]) + int(g["n_autism_missing"]) != n:
            raise AssertionError(f"{k}: autism categories do not sum to n_children")
        if (
            int(g["n_med_mph"])
            + int(g["n_med_ldx"])
            + int(g["n_med_other_stim"])
            + int(g["n_med_none"])
            != n
        ):
            raise AssertionError(f"{k}: medication categories do not sum to n_children")


def normalize_cohort_aggregates(
    agg_data: Mapping[str, Any],
    med_subgroups_data: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and normalize a zero-ID cohort aggregate dictionary."""
    groups = {str(k): dict(v) for k, v in agg_data["groups"].items()}
    if med_subgroups_data is not None:
        sub_groups = med_subgroups_data["groups"]
        for mk in STIMULANT_SUBGROUPS:
            gm = dict(sub_groups[mk])
            gm.setdefault("n_bids_children", gm["n_children"])
            gm.setdefault("age_n_known", gm["n_children"])
            gm.setdefault("age_n_missing", 0)
            gm.setdefault("n_age_gt_18_completed_years", 0)
            gm.setdefault("n_children_multi_raw_recordings", 0)
            gm.setdefault("n_with_ec_bids_subset", gm["n_with_ec"])
            gm.setdefault("n_with_eo_bids_subset", gm["n_with_eo"])
            groups[mk] = gm
        if "med_none" in sub_groups and "adhd_no_medication" in groups:
            for field in (
                "n_children",
                "n_raw_recordings_total",
                "n_bids_recordings_total",
                "n_with_ec",
                "n_with_eo",
            ):
                if int(sub_groups["med_none"][field]) != int(groups["adhd_no_medication"][field]):
                    raise AssertionError(f"Unmedicated subgroup mismatch on {field}")

    missing = [k for k in ALL_GROUPS if k not in groups]
    if missing:
        raise ValueError(f"Cohort aggregate JSON is missing required groups: {missing}")

    _verify_group_invariants(groups)
    out = {
        "privacy_guarantee": "Zero child/participant/subject/study/patient_group identifiers.",
        "dataset_totals": dict(agg_data["dataset_totals"]),
        "groups": {k: groups[k] for k in ALL_GROUPS},
    }
    _assert_zero_identifiers_recursive(out, "cohort_aggregates")
    return out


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
    rem_obj = read_json(Path(removed_json).expanduser())
    rem_df = pd.DataFrame(rem_obj.get("removed_rows", []))

    p_path = participants_tsv or (Path(bids_root).expanduser() / "participants.tsv")
    bids_df = read_participants(Path(p_path).expanduser())

    if ec_subjects is not None and eo_subjects is not None:
        ec_set = {bids_subject(s) for s in ec_subjects}
        eo_set = {bids_subject(s) for s in eo_subjects}
    elif recording_features_parquet is not None:
        ec_set, eo_set = _usable_subjects_from_features(recording_features_parquet)
    else:
        raise ValueError(
            "Provide either recording_features_parquet or both ec_subjects and eo_subjects."
        )

    bids_df = bids_df.copy()
    bids_df["has_ec"] = bids_df["subject"].isin(ec_set)
    bids_df["has_eo"] = bids_df["subject"].isin(eo_set)
    bids_df["has_rest"] = bids_df["has_ec"] | bids_df["has_eo"]

    raw_by_gid = {
        int(gid): grp for gid, grp in raw_df.groupby(raw_df["patient_group_id"].astype(int))
    }
    bids_by_gid = {
        int(gid): grp for gid, grp in bids_df.groupby(bids_df["patient_group_id"].astype(int))
    }
    rem_reasons_by_gid: dict[int, set[str]] = {}
    if not rem_df.empty and "patient_group_id" in rem_df.columns:
        for gid, grp in rem_df.groupby(rem_df["patient_group_id"].astype(int)):
            rem_reasons_by_gid[int(gid)] = set(grp["drop_reason"].dropna().astype(str))

    child_records: list[dict[str, Any]] = []
    for gid in sorted(raw_by_gid):
        r_rows = raw_by_gid[gid]
        b_rows = bids_by_gid.get(gid)

        adhd_vals = set(pd.to_numeric(r_rows["adhd"], errors="coerce").dropna().astype(int))
        if adhd_vals == {1}:
            adhd_child = "yes"
        elif adhd_vals == {0}:
            adhd_child = "no"
        else:
            adhd_child = "uncertain_missing"

        epi_vals = set(pd.to_numeric(r_rows["epilepsy"], errors="coerce").dropna().astype(int))
        if 1 in epi_vals:
            epilepsy_child = "yes"
        elif 0 in epi_vals:
            epilepsy_child = "no"
        else:
            epilepsy_child = "missing"

        asm_res_child = int(
            pd.to_numeric(r_rows["asm_resistant"], errors="coerce").fillna(0).eq(1).any()
        )

        stim_subgroup: str | None = None
        if b_rows is None or b_rows.empty:
            reasons = rem_reasons_by_gid.get(gid, set())
            chosen = next(
                (r for r in PRECLEAN_REASON_PRIORITY if r in reasons),
                sorted(reasons)[0] if reasons else "medication_mismatch",
            )
            group = _REASON_TO_GROUP.get(chosen, "excl_med_mismatch")
            rep_row = _pick_representative(r_rows)
            has_ec = False
            has_eo = False
        else:
            age_ok = b_rows["age_group"].astype(str).str.strip() != "0-4"
            eligible = b_rows.loc[age_ok & b_rows["has_rest"]]
            if not eligible.empty:
                is_adhd = pd.to_numeric(eligible["adhd"], errors="coerce").fillna(0).eq(1)
                is_stim = (
                    pd.to_numeric(eligible["psychostimulant"], errors="coerce").fillna(0).eq(1)
                )
                stim_visits = eligible.loc[is_adhd & is_stim]
                if not stim_visits.empty:
                    group = "adhd_stimulant"
                    rep_pool = stim_visits
                    rep_row = _pick_representative(rep_pool)
                    stim_subgroup = f"med_{_classify_med(rep_row)}"
                else:
                    unmed_visits = eligible.loc[is_adhd]
                    if not unmed_visits.empty:
                        group = "adhd_no_medication"
                        rep_pool = unmed_visits
                    else:
                        group = "non_adhd"
                        rep_pool = eligible
                    rep_row = _pick_representative(rep_pool)
                has_ec = bool(rep_pool["has_ec"].any())
                has_eo = bool(rep_pool["has_eo"].any())
            else:
                if (b_rows["age_group"].astype(str).str.strip() == "0-4").all():
                    group = "excl_age_0_4"
                    rep_pool = b_rows
                else:
                    group = "excl_no_usable_rest"
                    ge5 = b_rows.loc[age_ok]
                    rep_pool = ge5 if not ge5.empty else b_rows
                rep_row = _pick_representative(rep_pool)
                has_ec = bool(b_rows["has_ec"].any())
                has_eo = bool(b_rows["has_eo"].any())

        sex_raw = rep_row.get("sex")
        sex_clean = (
            str(sex_raw).strip().upper()
            if pd.notna(sex_raw) and str(sex_raw).strip().upper() in {"F", "M"}
            else "missing"
        )
        aut_val = pd.to_numeric(rep_row.get("autism"), errors="coerce")
        if pd.isna(aut_val):
            autism_child = "missing"
        elif int(aut_val) == 1:
            autism_child = "yes"
        else:
            autism_child = "no"

        child_records.append(
            {
                "group": group,
                "stim_subgroup": stim_subgroup,
                "is_analysed": group in ANALYSED_GROUPS,
                "n_raw_rows": int(len(r_rows)),
                "n_bids_rows": int(len(b_rows)) if b_rows is not None else 0,
                "age": pd.to_numeric(rep_row.get("age"), errors="coerce"),
                "age_bucket": _age_bucket(rep_row),
                "sex_clean": sex_clean,
                "adhd_child": adhd_child,
                "epilepsy_child": epilepsy_child,
                "asm_resistant_child": asm_res_child,
                "autism_child": autism_child,
                "med_group": _classify_med(rep_row),
                "has_ec": has_ec,
                "has_eo": has_eo,
            }
        )

    cdf = pd.DataFrame(child_records)
    groups: dict[str, dict[str, Any]] = {}
    for mk in STIMULANT_SUBGROUPS:
        groups[mk] = _summarize_child_subset(cdf.loc[cdf["stim_subgroup"] == mk], include_rest=True)
    for ak in ANALYSED_GROUPS:
        groups[ak] = _summarize_child_subset(cdf.loc[cdf["group"] == ak], include_rest=True)
    groups["analysed"] = _summarize_child_subset(cdf.loc[cdf["is_analysed"]], include_rest=True)
    for pk in PRECLEAN_EXCLUDED_GROUPS:
        groups[pk] = _summarize_child_subset(cdf.loc[cdf["group"] == pk], include_rest=False)
    for sk in POSTCLEAN_EXCLUDED_GROUPS:
        groups[sk] = _summarize_child_subset(cdf.loc[cdf["group"] == sk], include_rest=True)
    groups["excluded"] = _summarize_child_subset(cdf.loc[~cdf["is_analysed"]], include_rest=False)
    groups["all"] = _summarize_child_subset(cdf, include_rest=False)

    n_analysed = int(cdf["is_analysed"].sum())
    n_bids = int(len(bids_by_gid))
    raw = {
        "dataset_totals": {
            "raw_metadata_rows": int(len(raw_df)),
            "raw_unique_children": int(len(raw_by_gid)),
            "clean_bids_rows": int(len(bids_df)),
            "clean_bids_unique_children": n_bids,
            "pre_cleaning_excluded_children": int(len(raw_by_gid) - n_bids),
            "post_cleaning_excluded_children": int(n_bids - n_analysed),
            "analysed_children": n_analysed,
            "excluded_children": int(len(raw_by_gid) - n_analysed),
        },
        "groups": groups,
    }
    return normalize_cohort_aggregates(raw)


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point to compute zero-ID cohort summary aggregates from pipeline outputs."""
    p = argparse.ArgumentParser(description="Build zero-ID cohort characteristics JSON.")
    p.add_argument("--patients-metadata", type=Path, required=True)
    p.add_argument("--removed-json", type=Path, required=True)
    p.add_argument("--participants-tsv", type=Path, default=None)
    p.add_argument("--bids-root", type=Path, default=None)
    p.add_argument("--recording-features", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.participants_tsv is None and args.bids_root is None:
        raise ValueError("Provide either --participants-tsv or --bids-root.")
    agg = build_cohort_aggregates(
        patients_metadata_csv=args.patients_metadata,
        removed_json=args.removed_json,
        participants_tsv=args.participants_tsv,
        bids_root=args.bids_root,
        recording_features_parquet=args.recording_features,
    )
    return write_json(Path(args.output).expanduser().resolve(), agg)


def cli() -> None:
    """Console entry point registered as ``eeg-cohort-summary``."""
    main()


if __name__ == "__main__":
    cli()
