"""Zero-identifier cohort and exclusion-pathway aggregate summary builder."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from coco_pipe.io import read_json, read_table, write_json

from eeg_adhd_epilepsy.analysis.dataset import build_dataset
from eeg_adhd_epilepsy.analysis.utils.common import apply_unit_qc
from eeg_adhd_epilepsy.analysis.utils.decoding import build_loader_args, load_condition_scope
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
    "AGE_STRATIFIED_GROUPS ALL_GROUPS ANALYSED_GROUPS EXCLUDED_GROUPS SEX_STRATIFIED_GROUPS "
    "STIMULANT_SUBGROUPS build_cohort_aggregates main normalize_cohort_aggregates "
    "select_bids_cohort_ids select_representative_row usable_subjects_from_features"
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
SEX_STRATIFIED_GROUPS = ("girls_med_adhd", "girls_non_adhd", "boys_med_adhd", "boys_non_adhd")
AGE_STRATIFIED_GROUPS = tuple(
    f"{p}_{s}" for p in ("age_5_8", "age_9_12", "age_13_18") for s in ("med_adhd", "non_adhd")
)
_REP_COLS = ("age", "age_group", "sex", "psychostimulant", "psychostimulant_category")


def _base_qc_cfg(cls_cfg: Mapping[str, Any], p_path: Path) -> dict[str, Any]:
    return {
        **cls_cfg,
        "input_mode": "descriptors",
        "metadata": str(p_path),
        "bids_root": str(p_path.parent),
        "session_col": str(cls_cfg["session_col"]),
    }


def _collect_qc_ec_eo(
    pqs: Sequence[Path], cls_cfg: Mapping[str, Any], loader_fn: Any
) -> tuple[set[str], set[str]]:
    ec_s, eo_s = set(), set()
    for fp in pqs:
        rep = "epoch" if "epoch" in pq.read_schema(fp).names else str(cls_cfg["representation"])
        for cond, tgt in (("EC_baseline", ec_s), ("EO_baseline", eo_s)):
            for container, cfg in loader_fn(fp, rep, cond):
                if container.X.shape[0] > 0:
                    kept, _ = apply_unit_qc(container, container, cfg)
                    tgt.update(
                        bids_subject(s) for s in np.asarray(kept.coords["subject"]).astype(str)
                    )
    return ec_s, eo_s


def usable_subjects_from_features(
    features_parquets: Sequence[Path],
    *,
    participants_tsv: Path,
    classical_config: Mapping[str, Any],
    cohort_configs: Sequence[Mapping[str, Any]],
) -> tuple[set[str], set[str]]:
    """Return bare BIDS subject IDs surviving cohort-scoped QC in EC and EO."""
    pqs = [Path(p).expanduser() for p in features_parquets]
    p_path = Path(participants_tsv).expanduser()
    base = _base_qc_cfg(classical_config, p_path) | {
        "group_col": patient_id_col(read_participants(p_path))
    }

    def _iter(fp: Path, rep: str, cond: str) -> Any:
        for c_cfg in cohort_configs:
            extra = {
                "descriptor_table_path": str(fp),
                "subject_col": str(c_cfg["subject_col"]),
                "representation": rep,
            }
            cfg = base | dict(c_cfg) | extra
            yield load_condition_scope(cfg, cond, dict(c_cfg["evals"][0]))[0], cfg

    return _collect_qc_ec_eo(pqs, classical_config, _iter)


def _age_excluded_usable_subjects(
    pqs: Sequence[Path],
    *,
    bids_df: pd.DataFrame,
    participants_tsv: Path,
    classical_config: Mapping[str, Any],
) -> tuple[set[str], set[str]]:
    if (
        "age_group" not in bids_df.columns
        or not bids_df["age_group"].astype(str).str.strip().eq(AGE_EXCLUDED_GROUP).any()
    ):
        return set(), set()
    extra = {
        "subject_col": str(classical_config["subject_col"]),
        "filter_col": ["age_group"],
        "filter_val": [[AGE_EXCLUDED_GROUP]],
    }
    base = _base_qc_cfg(classical_config, participants_tsv) | extra

    def _iter(fp: Path, rep: str, cond: str) -> Any:
        cfg = base | {"descriptor_table_path": str(fp), "representation": rep}
        la = build_loader_args(cfg, input_mode="descriptors", layout_mode="flat")
        yield build_dataset(la, bids_df, cond, target_col=None), cfg

    return _collect_qc_ec_eo(pqs, classical_config, _iter)


def select_representative_row(pool: pd.DataFrame) -> pd.Series:
    """Pick the child's youngest visit (tie-broken by subject/participant ID), matching decoding."""
    if len(pool) == 1:
        return pool.iloc[0]
    cols = {"_a": pd.to_numeric(pool["age"], errors="coerce")} if "age" in pool.columns else {}
    if id_col := next((c for c in ("subject", "participant_id") if c in pool.columns), None):
        cols["_s"] = pool[id_col].astype(str)
    return (
        pool.loc[pool.assign(**cols).sort_values(list(cols), na_position="last").index[0]]
        if cols
        else pool.iloc[0]
    )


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
    else:
        under5, older = bool((~age_ok).all()), bids_rows.loc[age_ok]
        gk, pool = (
            ("excl_age_0_4" if under5 else "excl_no_usable_rest"),
            (bids_rows if (under5 or older.empty) else older),
        )
    return gk, pool, bool(pool["has_ec"].any()), bool(pool["has_eo"].any())


def _annotate_bids_rest_availability(
    participants_df: pd.DataFrame, ec: Sequence[str] | set[str], eo: Sequence[str] | set[str]
) -> pd.DataFrame:
    sub = participants_df["subject"].map(bids_subject)
    h_ec, h_eo = sub.isin({bids_subject(s) for s in ec}), sub.isin({bids_subject(s) for s in eo})
    return participants_df.assign(has_ec=h_ec, has_eo=h_eo, has_rest=h_ec | h_eo)


def select_bids_cohort_ids(
    participants_df: pd.DataFrame,
    *,
    ec_subjects: Sequence[str] | set[str],
    eo_subjects: Sequence[str] | set[str],
) -> tuple[list[str], list[str]]:
    """Return unique analysed IDs and main-comparison cohort IDs using the canonical BIDS rules."""
    ann = _annotate_bids_rest_availability(participants_df, ec_subjects, eo_subjects)
    gks = [
        (str(cid), _classify_bids_child_pool(rows)[0])
        for cid, rows in ann.groupby(ann[patient_id_col(participants_df)].astype(str), sort=True)
    ]
    return [c for c, g in gks if g in ANALYSED_GROUPS], [
        c for c, g in gks if g in ("adhd_stimulant", "non_adhd")
    ]


def normalize_cohort_aggregates(
    agg_data: Mapping[str, Any], med_subgroups_data: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Normalize a zero-ID cohort aggregate dictionary."""
    groups = {str(k): dict(v) for k, v in agg_data["groups"].items()}
    if med_subgroups_data is not None:
        groups.update({k: dict(med_subgroups_data["groups"][k]) for k in STIMULANT_SUBGROUPS})
    out: dict[str, Any] = {
        "dataset_totals": dict(agg_data["dataset_totals"]),
        "groups": {k: groups[k] for k in ALL_GROUPS},
    }
    for strat_key, strat_order in (
        ("sex_stratified", SEX_STRATIFIED_GROUPS),
        ("age_stratified", AGE_STRATIFIED_GROUPS),
    ):
        if strat_key in agg_data and agg_data[strat_key] is not None:
            strat = agg_data[strat_key]
            out[strat_key] = {k: dict(strat[k]) for k in strat_order}
    return out


def _summarize_subset(r: pd.DataFrame, *, include_ec_eo: bool) -> dict[str, Any]:
    rc = np.array([], int) if r.empty else r["n_raw_rows"].to_numpy(int)
    ac = r["adhd_child"]
    ec_n, eo_n = (int(r["has_ec"].sum()), int(r["has_eo"].sum())) if include_ec_eo else (None, None)
    return (
        {
            "n_children": len(r),
            "n_raw_recordings_total": int(rc.sum()),
            "raw_recordings_per_child_median": float(np.median(rc)) if len(rc) else 0.0,
            "raw_recordings_per_child_min": int(rc.min()) if len(rc) else 0,
            "raw_recordings_per_child_max": int(rc.max()) if len(rc) else 0,
            "n_adhd_yes": int((ac == "yes").sum()),
            "n_adhd_no": int((ac == "no").sum()),
            "n_adhd_uncertain_missing": int((ac == "unc").sum()),
            "n_epilepsy_yes": int(r["epi"].sum()),
            "n_asm_resistant": int(r["asm"].sum()),
            "n_autism_yes": int(r["aut"].sum()),
            "n_with_ec": ec_n,
            "n_with_eo": eo_n,
        }
        | summarize_demographics(r)
        | summarize_medications(r)
    )


def build_cohort_aggregates(
    *,
    patients_metadata_csv: Path,
    removed_json: Path,
    participants_tsv: Path,
    features_parquets: Sequence[Path],
    classical_config_yaml: Path,
    cohort_config_yamls: Sequence[Path],
) -> dict[str, Any]:
    """Compute mutually exclusive child-level cohort and exclusion aggregates (zero IDs)."""
    raw_df = read_table(Path(patients_metadata_csv).expanduser(), drop_all_empty=False)
    rem_df = pd.DataFrame(read_json(Path(removed_json).expanduser())["removed_rows"])
    p_path = Path(participants_tsv).expanduser()
    bids_df, pqs = read_participants(p_path), [Path(p).expanduser() for p in features_parquets]
    cls_cfg = load_yaml_config(Path(classical_config_yaml).expanduser().resolve())
    coh_cfgs = [load_yaml_config(Path(cp).expanduser().resolve()) for cp in cohort_config_yamls]
    ec_s, eo_s = usable_subjects_from_features(
        pqs, participants_tsv=p_path, classical_config=cls_cfg, cohort_configs=coh_cfgs
    )
    ec_04, eo_04 = _age_excluded_usable_subjects(
        pqs, bids_df=bids_df, participants_tsv=p_path, classical_config=cls_cfg
    )
    bids_df = _annotate_bids_rest_availability(bids_df, ec_s | ec_04, eo_s | eo_04)
    r_id, b_id = patient_id_col(raw_df), patient_id_col(bids_df)
    raw_by = {int(g): grp for g, grp in raw_df.groupby(raw_df[r_id].astype(int))}
    bids_by = {int(g): grp for g, grp in bids_df.groupby(bids_df[b_id].astype(int))}
    rem_by = {
        int(g): set(grp["drop_reason"].astype(str))
        for g, grp in ([] if rem_df.empty else rem_df.groupby(rem_df[r_id].astype(int)))
    }
    rec_cols = [
        *_REP_COLS,
        *"group stim_subgroup is_analysed n_raw_rows has_ec has_eo adhd_child epi asm aut".split(),
    ]
    records: list[tuple[Any, ...]] = []
    for gid, raw_rows in sorted(raw_by.items()):
        b_rows, reasons = bids_by.get(gid), rem_by.get(gid, set())
        if b_rows is None or b_rows.empty:
            reason = next((r for r in DROP_REASON_TO_EXCLUSION_GROUP if r in reasons), "")
            gk, pool, h_ec, h_eo = DROP_REASON_TO_EXCLUSION_GROUP[reason], raw_rows, False, False
        else:
            gk, pool, h_ec, h_eo = _classify_bids_child_pool(b_rows)
        rep = select_representative_row(pool)
        stim = (
            STIMULANT_CATEGORY_TO_KEY[str(rep["psychostimulant_category"]).strip().lower()]
            if gk == "adhd_stimulant"
            else None
        )
        adhd_v = set(pool["adhd"].dropna().astype(int))
        adhd_c = "yes" if adhd_v == {1} else ("no" if adhd_v == {0} else "unc")
        epi, asm = (
            int(pool[c].dropna().astype(int).eq(1).any()) for c in ("epilepsy", "asm_resistant")
        )
        aut = int(pd.notna(rep["autism"]) and int(rep["autism"]) == 1)
        h = (gk, stim, gk in ANALYSED_GROUPS, len(raw_rows), h_ec, h_eo)
        records.append((*(rep[c] for c in _REP_COLS), *h, adhd_c, epi, asm, aut))

    cdf = pd.DataFrame(records, columns=rec_cols)
    subsets = [
        *((k, cdf["stim_subgroup"] == k, True) for k in STIMULANT_SUBGROUPS),
        *((k, cdf["group"] == k, True) for k in ANALYSED_GROUPS),
        ("analysed", cdf["is_analysed"], True),
        *((k, cdf["group"] == k, False) for k in _PRE_EXCL),
        *((k, cdf["group"] == k, True) for k in _POST_EXCL),
        ("excluded", ~cdf["is_analysed"], False),
        ("all", pd.Series(True, index=cdf.index), False),
    ]
    groups = {
        key: _summarize_subset(cdf.loc[mask], include_ec_eo=inc) for key, mask, inc in subsets
    }
    is_med, is_non = cdf["group"] == "adhd_stimulant", cdf["group"] == "non_adhd"
    sex_u = cdf["sex"].astype(str).str.strip().str.upper()
    age_g = cdf["age_group"].astype(str).str.strip()
    sex_strat = {
        f"{p}_{s}": _summarize_subset(cdf.loc[m & (sex_u == c)], include_ec_eo=True)
        for c, p in (("F", "girls"), ("M", "boys"))
        for s, m in (("med_adhd", is_med), ("non_adhd", is_non))
    }
    age_strat = {
        f"{p}_{s}": _summarize_subset(cdf.loc[m & (age_g == b)], include_ec_eo=True)
        for b, p in (("5-8", "age_5_8"), ("9-12", "age_9_12"), ("13-18", "age_13_18"))
        for s, m in (("med_adhd", is_med), ("non_adhd", is_non))
    }
    na, nb, nr = int(cdf["is_analysed"].sum()), len(bids_by), len(raw_by)
    totals = {
        "raw_metadata_rows": len(raw_df),
        "raw_unique_children": nr,
        "clean_bids_rows": len(bids_df),
        "clean_bids_unique_children": nb,
        "pre_cleaning_excluded_children": nr - nb,
        "post_cleaning_excluded_children": nb - na,
        "analysed_children": na,
        "excluded_children": nr - na,
    }
    return normalize_cohort_aggregates(
        {
            "dataset_totals": totals,
            "groups": groups,
            "sex_stratified": sex_strat,
            "age_stratified": age_strat,
        }
    )


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point registered as ``eeg-cohort-summary``."""
    p = argparse.ArgumentParser(description="Build zero-ID cohort characteristics JSON.")
    for f in (
        "--patients-metadata",
        "--removed-json",
        "--participants-tsv",
        "--classical-config",
        "--output",
    ):
        p.add_argument(f, type=Path, required=True)
    for f in ("--features-parquet", "--cohort-config"):
        p.add_argument(f, type=Path, action="extend", nargs="+", required=True)
    a = p.parse_args(argv)
    res = build_cohort_aggregates(
        patients_metadata_csv=a.patients_metadata,
        removed_json=a.removed_json,
        participants_tsv=a.participants_tsv,
        features_parquets=a.features_parquet,
        classical_config_yaml=a.classical_config,
        cohort_config_yamls=a.cohort_config,
    )
    return write_json(Path(a.output).expanduser().resolve(), res)


def cli() -> None:
    """Console entry point registered as ``eeg-cohort-summary``."""
    main()


if __name__ == "__main__":
    cli()
