"""Zero-identifier cohort and exclusion-pathway aggregate summary builder."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.io import read_json, read_table, write_json

from eeg_adhd_epilepsy.analysis.dataset import (
    GROUP_BY_COLUMN,
    KNOWN_FAMILY_TOKENS,
    attach_subject_metadata,
    compute_grouped_qc_masks,
    drop_children_with_few_windows,
    load_descriptor_table,
)
from eeg_adhd_epilepsy.analysis.utils.common import apply_unit_qc, qc_keys
from eeg_adhd_epilepsy.io.bids import bids_subject, read_participants
from eeg_adhd_epilepsy.metadata.cohort import (
    DROP_REASON_TO_EXCLUSION_GROUP,
    STIMULANT_CATEGORY_TO_KEY,
    patient_id_col,
    summarize_demographics,
    summarize_medications,
)
from eeg_adhd_epilepsy.metadata.patients import AGE_EXCLUDED_GROUP
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = (
    "ALL_GROUPS ANALYSED_GROUPS EXCLUDED_GROUPS STIMULANT_SUBGROUPS build_cohort_aggregates "
    "main normalize_cohort_aggregates select_bids_cohort_ids select_representative_row "
    "usable_subjects_from_features"
).split()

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
_REP_COLS = ("age", "age_group", "sex", "psychostimulant", "psychostimulant_category")
_TOTAL_KEYS = (
    "raw_metadata_rows raw_unique_children clean_bids_rows clean_bids_unique_children "
    "pre_cleaning_excluded_children post_cleaning_excluded_children analysed_children "
    "excluded_children"
).split()


def usable_subjects_from_features(
    features_parquet: Path,
    *,
    participants_tsv: Path,
    classical_config: Mapping[str, Any],
) -> tuple[set[str], set[str]]:
    """Return bare BIDS subject IDs surviving the analysis descriptor QC in EC and EO."""
    if (
        not isinstance(classical_config, Mapping)
        or not isinstance(classical_config.get("qc"), Mapping)
        or not classical_config["qc"]
    ):
        raise ValueError("classical_config must provide a non-empty analysis 'qc' mapping.")
    qc_cfg = dict(classical_config["qc"])
    outlier_cfg = qc_cfg.get("outlier") or {}
    group_by = outlier_cfg.get("group_by")
    if group_by not in GROUP_BY_COLUMN:
        raise ValueError(
            f"qc.outlier.group_by must be one of {sorted(GROUP_BY_COLUMN)}; got {group_by!r}."
        )
    col_prune = qc_cfg.get("column_prune") or {}
    bids_df = read_participants(Path(participants_tsv).expanduser())
    subjects = sorted({bids_subject(s) for s in bids_df["subject"].dropna().unique()})
    min_win = int(classical_config.get("min_windows_per_child") or 0)
    res: list[set[str]] = []
    for cond in ("EC_baseline", "EO_baseline"):
        container = load_descriptor_table(
            table_path=Path(features_parquet).expanduser(),
            known_families=KNOWN_FAMILY_TOKENS,
            condition=cond,
            target_col=None,
            subjects=subjects,
            subject_col="subject",
            descriptor_families=classical_config.get("descriptor_families"),
            descriptor_max_abs_value=float(classical_config.get("descriptor_max_abs_value", 1e12)),
            drop_degenerate_columns=bool(col_prune.get("enabled", False)),
            max_missing_rate=float(col_prune.get("max_missing_rate", 0.20)),
            drop_constant_columns=bool(col_prune.get("drop_constant", True)),
            max_row_drop_rate=col_prune.get("max_row_drop_rate"),
            location_statistic=classical_config.get("location_statistic"),
        )
        container = attach_subject_metadata(container, bids_df, "subject")
        family_masks, _ = compute_grouped_qc_masks(
            container, subject_col="subject", qc_config=qc_cfg
        )
        ids = qc_keys(container)
        container.meta = {
            **dict(container.meta),
            "family_qc_bad_ids": {f: ids[~m].tolist() for f, m in family_masks.items()},
            "family_qc_group_by": group_by,
        }
        kept, _ = apply_unit_qc(container, container, classical_config)
        if "epoch" in kept.coords and min_win > 1:
            kept = drop_children_with_few_windows(kept, min_win)
        res.append({bids_subject(s) for s in np.asarray(kept.coords["subject"]).astype(str)})
    return res[0], res[1]


def select_representative_row(pool: pd.DataFrame) -> pd.Series:
    """Pick the child's youngest visit (tie-broken by subject/participant ID), matching decoding."""
    if len(pool) == 1:
        return pool.iloc[0]
    sort_cols, work = [], pool.copy()
    if "age" in pool.columns:
        work["_a"] = pd.to_numeric(pool["age"], errors="coerce")
        sort_cols.append("_a")
    for id_name in ("subject", "participant_id"):
        if id_name in pool.columns:
            work["_s"] = pool[id_name].astype(str)
            sort_cols.append("_s")
            break
    if sort_cols:
        work = work.sort_values(sort_cols, ascending=True, na_position="last")
    return pool.loc[work.index[0]]


def _classify_bids_child_pool(bids_rows: pd.DataFrame) -> tuple[str, pd.DataFrame, bool, bool]:
    age_ok = bids_rows["age_group"].astype(str).str.strip() != AGE_EXCLUDED_GROUP
    elig = bids_rows.loc[age_ok & bids_rows["has_rest"]]
    if not elig.empty:
        is_adhd = pd.to_numeric(elig["adhd"]).astype(int).eq(1)
        is_stim = pd.to_numeric(elig["psychostimulant"]).astype(int).eq(1)
        if not (pool := elig.loc[is_adhd & is_stim]).empty:
            gk = "adhd_stimulant"
        elif not (pool := elig.loc[is_adhd]).empty:
            gk = "adhd_no_medication"
        else:
            gk, pool = "non_adhd", elig
        return gk, pool, bool(pool["has_ec"].any()), bool(pool["has_eo"].any())
    under5, older = bool((~age_ok).all()), bids_rows.loc[age_ok]
    gk = "excl_age_0_4" if under5 else "excl_no_usable_rest"
    pool = bids_rows if (under5 or older.empty) else older
    return gk, pool, bool(bids_rows["has_ec"].any()), bool(bids_rows["has_eo"].any())


def _annotate_bids_rest_availability(
    participants_df: pd.DataFrame, ec: Sequence[str] | set[str], eo: Sequence[str] | set[str]
) -> pd.DataFrame:
    ec_s, eo_s = {bids_subject(s) for s in ec}, {bids_subject(s) for s in eo}
    sub = participants_df["subject"].map(bids_subject)
    h_ec, h_eo = sub.isin(ec_s), sub.isin(eo_s)
    return participants_df.assign(has_ec=h_ec, has_eo=h_eo, has_rest=h_ec | h_eo)


def select_bids_cohort_ids(
    participants_df: pd.DataFrame,
    *,
    ec_subjects: Sequence[str] | set[str],
    eo_subjects: Sequence[str] | set[str],
) -> tuple[list[str], list[str]]:
    """Return unique analysed IDs and main-comparison cohort IDs using the canonical BIDS rules."""
    id_col = patient_id_col(participants_df)
    ann = _annotate_bids_rest_availability(participants_df, ec_subjects, eo_subjects)
    ana_ids, coh_ids = [], []
    for cid, rows in ann.groupby(ann[id_col].astype(str), sort=True):
        gk = _classify_bids_child_pool(rows)[0]
        if gk in ANALYSED_GROUPS:
            ana_ids.append(str(cid))
        if gk in ("adhd_stimulant", "non_adhd"):
            coh_ids.append(str(cid))
    return ana_ids, coh_ids


def normalize_cohort_aggregates(
    agg_data: Mapping[str, Any], med_subgroups_data: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Normalize a zero-ID cohort aggregate dictionary."""
    groups = {str(k): dict(v) for k, v in agg_data["groups"].items()}
    if med_subgroups_data is not None:
        groups.update({k: dict(med_subgroups_data["groups"][k]) for k in STIMULANT_SUBGROUPS})
    return {
        "dataset_totals": dict(agg_data["dataset_totals"]),
        "groups": {k: groups[k] for k in ALL_GROUPS},
    }


def build_cohort_aggregates(
    *,
    patients_metadata_csv: Path,
    removed_json: Path,
    features_parquet: Path,
    classical_config_yaml: Path,
    participants_tsv: Path | None = None,
    bids_root: Path | None = None,
) -> dict[str, Any]:
    """Compute mutually exclusive child-level cohort and exclusion aggregates (zero IDs)."""
    raw_df = read_table(Path(patients_metadata_csv).expanduser(), drop_all_empty=False)
    rem_df = pd.DataFrame(read_json(Path(removed_json).expanduser())["removed_rows"])
    if participants_tsv is None and bids_root is None:
        raise ValueError("One of participants_tsv or bids_root is required.")
    p_path = Path(participants_tsv) if participants_tsv else Path(bids_root) / "participants.tsv"  # type: ignore[arg-type]
    bids_df = read_participants(p_path)
    cls_cfg = load_yaml_config(Path(classical_config_yaml).expanduser().resolve())
    ec_s, eo_s = usable_subjects_from_features(
        Path(features_parquet),
        participants_tsv=p_path,
        classical_config=cls_cfg,
    )
    bids_df = _annotate_bids_rest_availability(bids_df, ec_s, eo_s)
    r_id, b_id = patient_id_col(raw_df), patient_id_col(bids_df)
    raw_by = {int(g): grp for g, grp in raw_df.groupby(raw_df[r_id].astype(int))}
    bids_by = {int(g): grp for g, grp in bids_df.groupby(bids_df[b_id].astype(int))}
    rem_by = {
        int(g): set(grp["drop_reason"].astype(str))
        for g, grp in ([] if rem_df.empty else rem_df.groupby(rem_df[r_id].astype(int)))
    }

    rec_cols = [
        *_REP_COLS,
        *(
            "group stim_subgroup is_analysed n_raw_rows has_ec has_eo "
            "adhd_child epilepsy_yes asm_res autism_yes"
        ).split(),
    ]
    records: list[tuple[Any, ...]] = []
    for gid, raw_rows in sorted(raw_by.items()):
        b_rows, reasons = bids_by.get(gid), rem_by.get(gid, set())
        stim_sub, h_ec, h_eo = None, False, False
        if b_rows is None or b_rows.empty:
            reason = next((r for r in DROP_REASON_TO_EXCLUSION_GROUP if r in reasons), "")
            gk, pool = DROP_REASON_TO_EXCLUSION_GROUP[reason], raw_rows
        else:
            gk, pool, h_ec, h_eo = _classify_bids_child_pool(b_rows)
        rep = select_representative_row(pool)
        if gk == "adhd_stimulant":
            stim_sub = STIMULANT_CATEGORY_TO_KEY[
                str(rep["psychostimulant_category"]).strip().lower()
            ]
        adhd_v = set(pool["adhd"].dropna().astype(int))
        adhd_c = "yes" if adhd_v == {1} else ("no" if adhd_v == {0} else "unc")
        epi_y = int(pool["epilepsy"].dropna().astype(int).eq(1).any())
        asm_r = int(pool["asm_resistant"].dropna().astype(int).eq(1).any())
        aut_y = int(pd.notna(rep["autism"]) and int(rep["autism"]) == 1)
        head = (gk, stim_sub, gk in ANALYSED_GROUPS, len(raw_rows), h_ec, h_eo)
        records.append((*(rep[c] for c in _REP_COLS), *head, adhd_c, epi_y, asm_r, aut_y))

    cdf = pd.DataFrame(records, columns=rec_cols)
    subsets = [
        *((mk, cdf["stim_subgroup"] == mk, True) for mk in STIMULANT_SUBGROUPS),
        *((ak, cdf["group"] == ak, True) for ak in ANALYSED_GROUPS),
        ("analysed", cdf["is_analysed"], True),
        *((pk, cdf["group"] == pk, False) for pk in _PRE_EXCL),
        *((sk, cdf["group"] == sk, True) for sk in _POST_EXCL),
        ("excluded", ~cdf["is_analysed"], False),
        ("all", pd.Series(True, index=cdf.index), False),
    ]
    groups: dict[str, Any] = {}
    for key, mask, inc in subsets:
        r = cdf.loc[mask]
        rc = np.array([], int) if r.empty else r["n_raw_rows"].to_numpy(int)
        med = float(np.median(rc)) if len(rc) else 0.0
        lo, hi = (int(rc.min()), int(rc.max())) if len(rc) else (0, 0)
        ac = r["adhd_child"]
        ec_n, eo_n = (int(r["has_ec"].sum()), int(r["has_eo"].sum())) if inc else (None, None)
        g = {"n_children": len(r), "n_raw_recordings_total": int(rc.sum())}
        g |= {"raw_recordings_per_child_median": med, "raw_recordings_per_child_min": lo}
        g |= {"raw_recordings_per_child_max": hi, "n_adhd_yes": int((ac == "yes").sum())}
        g |= {
            "n_adhd_no": int((ac == "no").sum()),
            "n_adhd_uncertain_missing": int((ac == "unc").sum()),
        }
        g |= {
            "n_epilepsy_yes": int(r["epilepsy_yes"].sum()),
            "n_asm_resistant": int(r["asm_res"].sum()),
        }
        g |= {"n_autism_yes": int(r["autism_yes"].sum()), "n_with_ec": ec_n, "n_with_eo": eo_n}
        groups[key] = g | summarize_demographics(r) | summarize_medications(r)
    na, nb, nr = int(cdf["is_analysed"].sum()), len(bids_by), len(raw_by)
    totals = (len(raw_df), nr, len(bids_df), nb, nr - nb, nb - na, na, nr - na)
    return normalize_cohort_aggregates(
        {"dataset_totals": dict(zip(_TOTAL_KEYS, totals, strict=True)), "groups": groups}
    )


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point registered as ``eeg-cohort-summary``."""
    p = argparse.ArgumentParser(description="Build zero-ID cohort characteristics JSON.")
    for f in (
        "--patients-metadata",
        "--removed-json",
        "--features-parquet",
        "--classical-config",
        "--output",
    ):
        p.add_argument(f, type=Path, required=True)
    for f in ("--participants-tsv", "--bids-root"):
        p.add_argument(f, type=Path, default=None)
    a = p.parse_args(argv)
    if a.participants_tsv is None and a.bids_root is None:
        p.error("One of --participants-tsv or --bids-root is required.")
    res = build_cohort_aggregates(
        patients_metadata_csv=a.patients_metadata,
        removed_json=a.removed_json,
        participants_tsv=a.participants_tsv,
        bids_root=a.bids_root,
        features_parquet=a.features_parquet,
        classical_config_yaml=a.classical_config,
    )
    return write_json(Path(a.output).expanduser().resolve(), res)


def cli() -> None:
    """Console entry point registered as ``eeg-cohort-summary``."""
    main()


if __name__ == "__main__":
    cli()
