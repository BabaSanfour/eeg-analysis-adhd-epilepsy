"""Render publication CSV and LaTeX tabular bodies from YAML configuration."""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.io import read_json, read_table

from eeg_adhd_epilepsy.analysis.cohort_summary import (
    ALL_GROUPS,
    ANALYSED_GROUPS,
    EXCLUDED_GROUPS,
    STIMULANT_SUBGROUPS,
    build_cohort_aggregates,
    normalize_cohort_aggregates,
)
from eeg_adhd_epilepsy.analysis.decoding_summary import assert_no_identifiers
from eeg_adhd_epilepsy.analysis.descriptor_catalog import (
    CSV_COLUMNS as DESC_CSV_COLUMNS,
)
from eeg_adhd_epilepsy.analysis.descriptor_catalog import (
    build_descriptor_catalog,
    group_headers_tex,
    load_descriptor_label_maps,
    parse_winning_analysis,
)
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = [
    "build_cohort_characteristics_table",
    "build_decoding_table",
    "build_decoding_winners_table",
    "build_descriptor_catalog_table",
    "main",
]

_FORBIDDEN_ID_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])(?:participant_id|patient_group_id|subject_id|study_id|pid_hash|"
    r"sub-[A-Za-z0-9]+)(?:$|[^A-Za-z0-9])",
    re.I,
)
_FORBIDDEN_DRUG_RE = re.compile(r"methylphenidate|lisdexamfetamine|lisdex", re.I)

_WINNERS_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "rel_",
    "log_abs",
    "agg_ratio",
    "lziv_",
    "hjorth_",
    "zero_crossings",
    "baserejected",
    "base_30hz",
    "logreg",
    "random_forest",
    "subfamily",
    "pca_0.95",
    "all_dimensions",
    "EC_baseline",
    "EO_baseline",
    "pooled_0",
    "med_adhd_vs_ctrl",
    "matched_eeg",
    "unmatched_eeg",
    "covariates_only",
    "matching_variables_only",
    "one_family",
    "one_feature",
    "one_electrode",
    "all_descriptors",
    "automatic_selection",
    "stricter",
    "epoch",
)
_WINNERS_FORBIDDEN_WORDS: tuple[str, ...] = ("flat", "sfs", "SFS")

_UPPER_KEYS: tuple[str, ...] = (*STIMULANT_SUBGROUPS, *ANALYSED_GROUPS, "analysed")
_LOWER_KEYS: tuple[str, ...] = (*EXCLUDED_GROUPS, "excluded", "all")
_COHORT_COL_KEYS: tuple[str, ...] = (*_UPPER_KEYS, *_LOWER_KEYS)


def _resolve(base: Path, raw: str | Path, *, derived_dir: Path | None = None) -> Path:
    text = str(raw)
    if derived_dir is not None and text.startswith("derived/"):
        return (derived_dir / text.removeprefix("derived/")).expanduser().resolve()
    path = Path(text).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _tex_escape(text: str) -> str:
    s = str(text)
    s = s.replace("\\", r"\textbackslash{}")
    s = s.replace("&", r"\&")
    s = s.replace("%", r"\%")
    s = s.replace("$", r"\$")
    s = s.replace("#", r"\#")
    s = s.replace("_", r"\_")
    s = s.replace("\u2013", "--")
    s = s.replace(" Hz", "~Hz")
    return s


def _assert_clean_tex_body(tex_text: str, *, allow_math_underscores: bool = False) -> None:
    if _FORBIDDEN_ID_RE.search(tex_text):
        raise ValueError("Forbidden identifier detected in LaTeX output.")
    for bad in (r"\begin{table", r"\caption", r"\label"):
        if bad in tex_text:
            raise ValueError(f"LaTeX output must contain only tabular body; found {bad!r}.")
    body = "\n".join(ln for ln in tex_text.splitlines() if not ln.lstrip().startswith("%"))
    if "|" in body:
        raise ValueError("Vertical rule token '|' detected in LaTeX tabular body.")
    if not allow_math_underscores and "_" in body:
        raise ValueError("Raw underscore detected in LaTeX tabular body.")


def _fmt_n_pct_csv(n: int, denom: int) -> str:
    pct = 100.0 * n / max(1, denom)
    return f"{n:,} ({pct:.1f}%)"


def _fmt_n_pct_tex(n: int, denom: int) -> str:
    pct = 100.0 * n / max(1, denom)
    return f"{n:,} ({pct:.1f}\\%)"


def _fmt_age(med: float | None, lo: float | None, hi: float | None, *, tex: bool) -> str:
    if med is None or lo is None or hi is None or not np.isfinite(med):
        return "--" if tex else "\u2013"
    sep = "--" if tex else "\u2013"
    return f"{float(med):.1f} ({float(lo):.1f}{sep}{float(hi):.1f})"


def _fmt_rec_per_child(med: float, lo: int, hi: int, *, tex: bool) -> str:
    med_s = f"{int(round(med))}" if abs(med - round(med)) < 1e-9 else f"{med:.1f}"
    sep = "--" if tex else "\u2013"
    return f"{med_s} ({lo}{sep}{hi})"


def _load_cohort_data(paths: Mapping[str, Any]) -> dict[str, Any]:
    if "cohort_aggregates" in paths and paths["cohort_aggregates"] is not None:
        agg = read_json(Path(paths["cohort_aggregates"]))
        med_sub = (
            read_json(Path(paths["med_subgroups"]))
            if paths.get("med_subgroups") is not None
            else None
        )
        return normalize_cohort_aggregates(agg, med_sub)
    return build_cohort_aggregates(
        patients_metadata_csv=Path(paths["patients_metadata"]),
        removed_json=Path(paths["removed_json"]),
        participants_tsv=Path(paths["participants_tsv"])
        if paths.get("participants_tsv") is not None
        else None,
        bids_root=Path(paths["bids_root"]) if paths.get("bids_root") is not None else None,
        recording_features_parquet=Path(paths["recording_features"]),
    )


def _check_baseline_table_parity(csv_rows: Sequence[Mapping[str, Any]], baseline_csv: Path) -> None:
    t1_df = read_table(baseline_csv, drop_all_empty=False)
    by_char = {str(r["characteristic"]): r for r in csv_rows}
    col_map = (
        ("adhd_stimulant", "adhd_stimulant"),
        ("adhd_no_medication", "adhd_no_medication"),
        ("non_adhd", "non_adhd"),
        ("all", "analysed"),
    )
    for _, t1_row in t1_df.iterrows():
        ch = str(t1_row["characteristic"])
        if ch not in by_char:
            raise AssertionError(f"Baseline cohort characteristic missing: {ch!r}")
        row = by_char[ch]
        for t1_c, out_c in col_map:
            t1_val = str(t1_row[t1_c])
            if t1_val == "\u2013":
                continue
            if str(row[out_c]) != t1_val:
                raise AssertionError(
                    f"Cohort baseline mismatch on ({ch!r}, {out_c}): {row[out_c]!r} != {t1_val!r}"
                )


def build_cohort_characteristics_table(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Build all-children cohort characteristics CSV DataFrame and LaTeX tabular body."""
    paths = config["paths"]
    data = _load_cohort_data(paths)
    groups = data["groups"]
    denoms = {k: int(groups[k]["n_children"]) for k in ALL_GROUPS}

    upper_lines: list[str] = []
    lower_lines: list[str] = []
    csv_rows: list[dict[str, Any]] = []
    row_order = 0

    def _add_sec_hdr(lbl_tex: str) -> None:
        upper_lines.append(f"{lbl_tex}" + " &" * len(_UPPER_KEYS) + r" \\")
        lower_lines.append(f"{lbl_tex}" + " &" * len(_LOWER_KEYS) + r" \\")

    def _add_mid() -> None:
        upper_lines.append(r"\midrule")
        lower_lines.append(r"\midrule")

    def _add_count(
        section: str,
        label_csv: str,
        label_tex: str,
        counts: Mapping[str, int | None],
        *,
        with_pct: bool = True,
        note: str = "",
    ) -> None:
        nonlocal row_order
        row_order += 1
        s_stim = sum(int(counts[k] or 0) for k in STIMULANT_SUBGROUPS)
        if s_stim != int(counts["adhd_stimulant"] or 0):
            raise AssertionError(f"Row {label_csv!r}: stimulant subgroup sum mismatch")
        s_ana = sum(int(counts[k] or 0) for k in ANALYSED_GROUPS)
        if s_ana != int(counts["analysed"] or 0):
            raise AssertionError(f"Row {label_csv!r}: analysed sum mismatch")
        if counts["excluded"] is not None:
            s_exc = sum(int(counts[k] or 0) for k in EXCLUDED_GROUPS)
            if s_exc != int(counts["excluded"]) or (
                int(counts["analysed"] or 0) + int(counts["excluded"]) != int(counts["all"] or 0)
            ):
                raise AssertionError(f"Row {label_csv!r}: excluded/all sum mismatch")

        rec: dict[str, Any] = {
            "row_order": row_order,
            "section": section,
            "characteristic": label_csv,
            "metric_type": "n_pct" if with_pct else "n",
        }
        tex_cells: dict[str, str] = {}
        for k in _COHORT_COL_KEYS:
            val = counts[k]
            if val is None:
                rec[k] = "\u2013"
                rec[f"{k}_n"] = ""
                rec[f"{k}_pct"] = ""
                tex_cells[k] = "--"
            elif with_pct:
                pct = round(100.0 * val / max(1, denoms[k]), 1)
                rec[k] = _fmt_n_pct_csv(val, denoms[k])
                rec[f"{k}_n"] = val
                rec[f"{k}_pct"] = f"{pct:.1f}"
                tex_cells[k] = _fmt_n_pct_tex(val, denoms[k])
            else:
                rec[k] = f"{val:,}"
                rec[f"{k}_n"] = val
                rec[f"{k}_pct"] = ""
                tex_cells[k] = f"{val:,}"
        rec["note"] = note
        csv_rows.append(rec)
        upper_lines.append(
            f"{label_tex} & " + " & ".join(tex_cells[k] for k in _UPPER_KEYS) + r" \\"
        )
        lower_lines.append(
            f"{label_tex} & " + " & ".join(tex_cells[k] for k in _LOWER_KEYS) + r" \\"
        )

    _add_count(
        "Cohort",
        "Number of children",
        "Number of children",
        {k: int(groups[k]["n_children"]) for k in _COHORT_COL_KEYS},
        with_pct=False,
        note=(
            "Unique children across mutually exclusive analysed and excluded groups in exact "
            "exclusion precedence order."
        ),
    )
    _add_count(
        "Cohort",
        "EEG recordings, total",
        "EEG recordings, total",
        {k: int(groups[k]["n_raw_recordings_total"]) for k in _COHORT_COL_KEYS},
        with_pct=False,
        note="Total recording-level metadata rows per child across all datasets.",
    )

    row_order += 1
    rec_pc: dict[str, Any] = {
        "row_order": row_order,
        "section": "Cohort",
        "characteristic": "EEG recordings per child, median (range)",
        "metric_type": "median_range",
    }
    rec_pc_tex: dict[str, str] = {}
    for k in _COHORT_COL_KEYS:
        g = groups[k]
        med = float(g["raw_recordings_per_child_median"])
        lo = int(g["raw_recordings_per_child_min"])
        hi = int(g["raw_recordings_per_child_max"])
        rec_pc[k] = _fmt_rec_per_child(med, lo, hi, tex=False)
        rec_pc[f"{k}_n"] = f"{med:.1f}"
        rec_pc[f"{k}_pct"] = f"{lo}-{hi}"
        rec_pc_tex[k] = _fmt_rec_per_child(med, lo, hi, tex=True)
    rec_pc["note"] = "Raw recording rows per unique child."
    csv_rows.append(rec_pc)
    upper_lines.append(
        r"\quad Per child, median (range) & "
        + " & ".join(rec_pc_tex[k] for k in _UPPER_KEYS)
        + r" \\"
    )
    lower_lines.append(
        r"\quad Per child, median (range) & "
        + " & ".join(rec_pc_tex[k] for k in _LOWER_KEYS)
        + r" \\"
    )
    _add_mid()

    row_order += 1
    age_rec: dict[str, Any] = {
        "row_order": row_order,
        "section": "Demographics",
        "characteristic": "Age in years, median (range)",
        "metric_type": "median_range",
    }
    age_tex: dict[str, str] = {}
    for k in _COHORT_COL_KEYS:
        g = groups[k]
        med, lo, hi = g["age_median"], g["age_min"], g["age_max"]
        age_rec[k] = _fmt_age(med, lo, hi, tex=False)
        age_rec[f"{k}_n"] = f"{float(med):.2f}" if med is not None else ""
        age_rec[f"{k}_pct"] = f"{float(lo):.2f}-{float(hi):.2f}" if lo is not None else ""
        age_tex[k] = _fmt_age(med, lo, hi, tex=True)
    age_rec["note"] = "Continuous age at representative visit."
    csv_rows.append(age_rec)
    upper_lines.append(
        r"Age in years, median (range) & " + " & ".join(age_tex[k] for k in _UPPER_KEYS) + r" \\"
    )
    lower_lines.append(
        r"Age in years, median (range) & " + " & ".join(age_tex[k] for k in _LOWER_KEYS) + r" \\"
    )

    _add_sec_hdr(r"Age group, \textit{n} (\%)")
    for ag_csv, ag_tex, field in (
        ("Age 0\u20134 years", r"\quad 0--4 years", "n_age_0_4"),
        ("Age 5\u20138 years", r"\quad 5--8 years", "n_age_5_8"),
        ("Age 9\u201312 years", r"\quad 9--12 years", "n_age_9_12"),
        ("Age 13\u201318 years", r"\quad 13--18 years", "n_age_13_18"),
        ("Age missing", r"\quad Missing", "n_age_missing"),
    ):
        _add_count(
            "Demographics",
            ag_csv,
            ag_tex,
            {k: int(groups[k][field]) for k in _COHORT_COL_KEYS},
        )

    _add_count(
        "Demographics",
        "Girls",
        r"Girls, \textit{n} (\%)",
        {k: int(groups[k]["n_female"]) for k in _COHORT_COL_KEYS},
    )
    _add_mid()

    _add_sec_hdr(r"ADHD diagnosis, \textit{n} (\%)")
    _add_count(
        "Diagnoses",
        "ADHD: Yes",
        r"\quad Yes",
        {k: int(groups[k]["n_adhd_yes"]) for k in _COHORT_COL_KEYS},
    )
    _add_count(
        "Diagnoses",
        "ADHD: No",
        r"\quad No",
        {k: int(groups[k]["n_adhd_no"]) for k in _COHORT_COL_KEYS},
    )
    _add_count(
        "Diagnoses",
        "ADHD: Uncertain / missing",
        r"\quad Uncertain / missing",
        {k: int(groups[k]["n_adhd_uncertain_missing"]) for k in _COHORT_COL_KEYS},
    )
    _add_count(
        "Diagnoses",
        "Epilepsy",
        r"Epilepsy, \textit{n} (\%)",
        {k: int(groups[k]["n_epilepsy_yes"]) for k in _COHORT_COL_KEYS},
    )
    _add_count(
        "Diagnoses",
        "Drug-resistant epilepsy",
        r"\quad Drug-resistant epilepsy, \textit{n} (\%)",
        {k: int(groups[k]["n_asm_resistant"]) for k in _COHORT_COL_KEYS},
    )
    _add_count(
        "Diagnoses",
        "Autism",
        r"Autism, \textit{n} (\%)",
        {k: int(groups[k]["n_autism_yes"]) for k in _COHORT_COL_KEYS},
    )
    _add_mid()

    _add_sec_hdr(r"Stimulant medication, \textit{n} (\%)")
    for med_csv, med_tex, mfield in (
        ("MPH", r"\quad MPH", "n_med_mph"),
        ("LDX", r"\quad LDX", "n_med_ldx"),
        ("Other stimulant", r"\quad Other stimulant", "n_med_other_stim"),
        ("None", r"\quad None", "n_med_none"),
    ):
        _add_count(
            "Stimulant medication",
            med_csv,
            med_tex,
            {k: int(groups[k][mfield]) for k in _COHORT_COL_KEYS},
        )
    _add_mid()

    for r_csv, r_tex, rfield in (
        (
            "Eyes-closed recording available",
            r"Eyes-closed recording available, \textit{n} (\%)",
            "n_with_ec",
        ),
        (
            "Eyes-open recording available",
            r"Eyes-open recording available, \textit{n} (\%)",
            "n_with_eo",
        ),
    ):
        _add_count(
            "Resting EEG",
            r_csv,
            r_tex,
            {
                k: (None if groups[k][rfield] is None else int(groups[k][rfield]))
                for k in _COHORT_COL_KEYS
            },
        )

    if paths.get("baseline_cohort_csv") is not None:
        _check_baseline_table_parity(csv_rows, Path(paths["baseline_cohort_csv"]))

    n_ana = int(groups["analysed"]["n_children"])
    n_stim = int(groups["adhd_stimulant"]["n_children"])
    n_exc = int(groups["excluded"]["n_children"])
    ana_hdr = (
        r"\textbf{Characteristic} & MPH & LDX & stimulant & stimulant & "
        r"Unmedicated & Non-ADHD & \textbf{Analysed} \\"
    )
    exc_hdr = (
        r"\textbf{Characteristic} & EEG & diagnosis & mismatch & years & "
        r"EEG & \textbf{Excluded} & \textbf{All} \\"
    )
    tex_lines = [
        "% Generated by eeg-decoding-table -- do not edit by hand.",
        r"\begingroup",
        r"\fontsize{7.0}{8.2}\selectfont",
        r"\setlength{\tabcolsep}{1.2pt}",
        r"\renewcommand{\arraystretch}{0.99}",
        r"\setlength{\aboverulesep}{1.6pt}",
        r"\setlength{\belowrulesep}{1.6pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}",
        r"\toprule",
        f" & \\multicolumn{{7}}{{c}}{{\\textbf{{Analysed (\\textit{{n}} = {n_ana:,})}}}} \\\\",
        r"\cmidrule(lr){2-8}",
        (
            f" & \\multicolumn{{4}}{{c}}{{\\textbf{{ADHD on a stimulant "
            f"(\\textit{{n}} = {n_stim:,})}}}} & & & \\\\"
        ),
        r"\cmidrule(lr){2-5}",
        r" & & & Other & All & & & \\",
        ana_hdr,
        r"\midrule",
        *upper_lines,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\par\vspace{2.6mm}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}",
        r"\toprule",
        f" & \\multicolumn{{6}}{{c}}{{\\textbf{{Excluded (\\textit{{n}} = {n_exc:,})}}}} & \\\\",
        r"\cmidrule(lr){2-7}",
        r" & Missing or & Uncertain or & & & No usable & & \\",
        r" & corrupt & changed & Medication & Aged 0--4 & resting & & \\",
        exc_hdr,
        r"\midrule",
        *lower_lines,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\endgroup",
    ]
    tex_body = "\n".join(tex_lines) + "\n"
    _assert_clean_tex_body(tex_body)
    if _FORBIDDEN_DRUG_RE.search(tex_body):
        raise ValueError("Full drug name detected in LaTeX cohort characteristics table.")

    fieldnames = ["row_order", "section", "characteristic", "metric_type", *_COHORT_COL_KEYS]
    for k in _COHORT_COL_KEYS:
        fieldnames.extend([f"{k}_n", f"{k}_pct"])
    fieldnames.append("note")
    out_df = pd.DataFrame(csv_rows)[fieldnames]
    assert_no_identifiers(out_df.columns, "cohort_characteristics_table")
    return out_df, tex_body


def build_descriptor_catalog_table(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Build 46-descriptor CSV DataFrame and LaTeX tabular body."""
    paths = config["paths"]
    descriptors_yaml = (
        Path(paths["descriptors_yaml"])
        if paths.get("descriptors_yaml") is not None
        else Path(__file__).resolve().parents[2] / "configs" / "descriptors.yaml"
    )
    fits_p = Path(paths["fits_parquet"]) if paths.get("fits_parquet") is not None else None
    cat_df = build_descriptor_catalog(descriptors_yaml, fits_parquet=fits_p)
    if fits_p is None and paths.get("descriptor_catalog") is not None:
        pre = read_table(Path(paths["descriptor_catalog"]), drop_all_empty=False)
        if "level" in pre.columns and set(pre["code_name"]) == set(cat_df["code_name"]):
            lvl_map = dict(zip(pre["code_name"].astype(str), pre["level"].astype(str), strict=True))
            cat_df["level"] = cat_df["code_name"].map(lvl_map)

    grp_hdrs = group_headers_tex()
    tex_lines = [
        "% Generated by eeg-decoding-table -- do not edit by hand.",
        "{%",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}%",
        r"\renewcommand{\arraystretch}{0.92}%",
        r"\setlength{\aboverulesep}{1.2pt}%",
        r"\setlength{\belowrulesep}{1.2pt}%",
        r"\begin{tabular}{@{}l p{53mm} p{57mm} l@{}}",
        r"\toprule",
        r"\textbf{Type} & \textbf{What it measures} & \textbf{Parameters} & \textbf{Level} \\",
        r"\midrule",
    ]
    seen_groups = 0
    current_sub: str | None = None
    for _, row in cat_df.iterrows():
        sub = str(row["subfamily_code"])
        if sub != current_sub:
            if seen_groups > 0:
                tex_lines.append(r"\midrule")
            tex_lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{{grp_hdrs[sub]}}} \\\\")
            current_sub = sub
            seen_groups += 1
        tex_lines.append(
            f"{row['tex_name']} & {row['tex_definition']} & "
            f"{row['tex_parameters']} & {row['level']} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}%", "}%", ""])
    tex_body = "\n".join(tex_lines)
    _assert_clean_tex_body(tex_body, allow_math_underscores=True)
    for bad in ("log_abs", "rel_", "abs_delta", "agg_ratio", "lziv_", "hjorth_", "zero_crossings"):
        if bad in tex_body:
            raise ValueError(f"Code token {bad!r} leaked into LaTeX descriptor table.")

    out_df = cat_df[list(DESC_CSV_COLUMNS)].copy()
    assert_no_identifiers(out_df.columns, "descriptor_catalog_table")
    return out_df, tex_body


def _lookup_chance_row(
    chance_df: pd.DataFrame,
    *,
    cohort: str,
    target: str,
    scope: str,
    matched: bool,
    kind: str,
) -> pd.Series:
    sub = chance_df.loc[
        (chance_df["cohort"].astype(str) == cohort)
        & (chance_df["target"].astype(str) == target)
        & (chance_df["scope"].astype(str) == scope)
        & (chance_df["matched"].astype(bool) == bool(matched))
        & (chance_df["kind"].astype(str) == kind)
    ]
    if "search_variant" in sub.columns and (sub["search_variant"] == "all").any():
        sub = sub.loc[sub["search_variant"] == "all"]
    if sub.empty:
        raise KeyError(f"Missing chance_summary row for {(cohort, target, scope, matched, kind)}.")
    return sub.iloc[0]


def build_decoding_winners_table(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Build comparison winners CSV DataFrame and 12-column LaTeX tabular body."""
    paths = config["paths"]
    chance_df = read_table(Path(paths["chance_summary"]), drop_all_empty=False)
    ba_idx: dict[tuple[str, str, str], pd.Series] | None = None
    if paths.get("balanced_accuracy") is not None:
        ba_df = read_table(Path(paths["balanced_accuracy"]), drop_all_empty=False)
        ba_idx = {
            (str(r["cohort"]), str(r["scope"]), str(r["series"])): r for _, r in ba_df.iterrows()
        }

    desc_map, subfam_map = load_descriptor_label_maps(
        feature_names_csv=Path(paths["feature_names"])
        if paths.get("feature_names") is not None
        else None,
        descriptors_yaml=Path(paths["descriptors_yaml"])
        if paths.get("descriptors_yaml") is not None
        else None,
        for_winning_analysis=True,
    )
    target = str(config.get("target", "med_adhd_vs_ctrl"))
    groups_cfg = list(config["groups"])
    scopes_cfg = list(config["scopes"])
    analyses_cfg = list(config["analyses"])

    records: list[dict[str, Any]] = []
    for g_ord, gspec in enumerate(groups_cfg, start=1):
        cohort = str(gspec["cohort"])
        g_key = str(gspec["key"])
        g_lbl = str(gspec["label"])
        g_tex = str(gspec.get("tex_label", g_lbl))
        for e_ord, espec in enumerate(scopes_cfg, start=1):
            scope = str(espec["scope"])
            e_lbl = str(espec["label"])
            e_tex = str(espec.get("tex_label", e_lbl))
            for a_ord, aspec in enumerate(analyses_cfg, start=1):
                series = str(aspec["series"])
                a_lbl = str(aspec["label"])
                is_matched = bool(aspec["matched"])
                kind = str(aspec["kind"])
                is_meta = kind == "metadata"
                row = _lookup_chance_row(
                    chance_df,
                    cohort=cohort,
                    target=target,
                    scope=scope,
                    matched=is_matched,
                    kind=kind,
                )
                n_adhd = int(round(float(row["n_pos_best"])))
                n_non = int(round(float(row["n_neg_best"])))
                n_tot = int(round(float(row["n_children_best"])))
                if n_adhd + n_non != n_tot:
                    raise AssertionError(f"Child count sum mismatch for {(cohort, scope, series)}")
                if is_matched and n_adhd != n_non:
                    raise AssertionError(
                        f"Broken matched pair counts for {(cohort, scope)}: {n_adhd}/{n_non}"
                    )

                hi_auc = float(row["highest_auc"])
                ba_src = row
                if pd.isna(row.get("bal_acc_pct")) or pd.isna(row.get("bal_acc_ci95_lo")):
                    if ba_idx is not None:
                        alt_series = "covariates_only" if is_meta else series
                        if (cohort, scope, series) in ba_idx:
                            ba_src = ba_idx[(cohort, scope, series)]
                        elif (cohort, scope, alt_series) in ba_idx:
                            ba_src = ba_idx[(cohort, scope, alt_series)]

                ba_pct = float(ba_src.get("bal_acc_pct", np.nan))
                ba_lo = float(ba_src.get("bal_acc_ci95_lo", np.nan))
                ba_hi = float(ba_src.get("bal_acc_ci95_hi", np.nan))
                sens = float(ba_src.get("sens_pct", np.nan))
                spec = float(ba_src.get("spec_pct", np.nan))
                ba_label = (
                    f"{ba_pct:.1f} [{ba_lo:.1f}\u2013{ba_hi:.1f}]"
                    if np.isfinite(ba_pct)
                    else "\u2013"
                )
                cls_label = f"{sens:.1f} / {spec:.1f}" if np.isfinite(sens) else "\u2013"

                if is_meta:
                    chance_p95 = float("nan")
                    p_val = float("nan")
                    above_chance = False
                    win_code = ""
                    win_info = {
                        "winning_descriptors": "\u2013",
                        "winning_descriptors_kind": "\u2013",
                        "winning_level": "\u2013",
                        "winning_cleaning": "\u2013",
                        "winning_level_cleaning": "\u2013",
                        "winning_kind_base": "\u2013",
                        "winning_selection": "\u2013",
                        "winning_kind": "\u2013",
                        "winning_model": "\u2013",
                        "winning_analysis_plain": "\u2013",
                        "selection_note": "",
                    }
                else:
                    chance_p95 = float(row["chance_p95"])
                    p_col = "p_highest" if "p_highest" in row else "p_value"
                    p_val = float(row[p_col])
                    above_chance = bool(row["above_chance"])
                    raw_win = row.get("best_analysis")
                    if raw_win is None or pd.isna(raw_win) or not str(raw_win).strip():
                        raw_win = row.get("highest_analysis", "")
                    win_code = str(raw_win)
                    win_info = parse_winning_analysis(win_code, desc_map, subfam_map)

                records.append(
                    {
                        "group_order": g_ord,
                        "group_label": g_lbl,
                        "group_tex": g_tex,
                        "group_key": g_key,
                        "cohort": cohort,
                        "eye_state_order": e_ord,
                        "eye_state": e_lbl,
                        "eye_tex": e_tex,
                        "scope": scope,
                        "analysis_order": a_ord,
                        "analysis_label": a_lbl,
                        "series": series,
                        "matched": is_matched,
                        "n_adhd": n_adhd,
                        "n_non_adhd": n_non,
                        "n_children": n_tot,
                        "children_label": f"{n_adhd}/{n_non}",
                        "highest_auc": hi_auc,
                        "chance_p95": chance_p95,
                        "p_value": p_val,
                        "above_chance": above_chance,
                        "bal_acc_pct": ba_pct,
                        "bal_acc_ci95_lo": ba_lo,
                        "bal_acc_ci95_hi": ba_hi,
                        "bal_acc_ci95_label": ba_label,
                        "adhd_correct_pct": sens,
                        "non_adhd_correct_pct": spec,
                        "class_correct_pct_label": cls_label,
                        **win_info,
                        "winning_analysis_code": win_code,
                        "source_file": str(paths["chance_summary"]),
                    }
                )

    out_df = pd.DataFrame(records)
    assert_no_identifiers(out_df.columns, "decoding_winners_table")
    n_per_grp = len(scopes_cfg) * len(analyses_cfg)

    lines: list[str] = [
        "% Generated by eeg-decoding-table -- do not edit by hand.",
        r"\begingroup",
        r"\fontsize{7.0}{7.0}\selectfont",
        r"\setlength{\tabcolsep}{1.15pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\setlength{\aboverulesep}{0.55pt}",
        r"\setlength{\belowrulesep}{0.55pt}",
        r"\begin{tabular}{@{}lllrrrrrr@{\hspace{4.8pt}}lll@{}}",
        r"\toprule",
        (
            r" & & & \textbf{Children} & \textbf{Highest} & \textbf{Chance} & & "
            r"\textbf{Balanced accuracy,} & \textbf{Correct, \%} &  & & \\"
        ),
        (
            r"\textbf{Group} & \textbf{Eye state} & \textbf{Analysis} & "
            r"\textbf{ADHD / non-ADHD} & \textbf{AUC} & \textbf{(95th pct.)} & "
            r"\textbf{$p$} & \textbf{\% [95\% CI]} & \textbf{ADHD / non-ADHD} & "
            r"\textbf{Winning analysis (kind)} & \textbf{Level and cleaning} & "
            r"\textbf{Model} \\"
        ),
        r"\midrule",
    ]
    n_ana = len(analyses_cfg)
    for g_idx in range(len(groups_cfg)):
        g_rows = out_df.loc[out_df["group_order"] == g_idx + 1].reset_index(drop=True)
        for i, rec in g_rows.iterrows():
            grp_cell = (
                rf"\multirow[t]{{{n_per_grp}}}{{*}}[0pt]{{\parbox[t]{{11.5mm}}{{\raggedright "
                + str(rec["group_tex"])
                + r"}}"
                if i == 0
                else ""
            )
            eye_cell = _tex_escape(str(rec["eye_state"])) if (i % n_ana == 0) else ""
            ana_cell = _tex_escape(str(rec["analysis_label"]))
            chi_cell = f"{int(rec['n_adhd'])} / {int(rec['n_non_adhd'])}"
            hi_cell = f"{float(rec['highest_auc']):.3f}"
            if np.isfinite(float(rec["bal_acc_pct"])):
                ba_cell = (
                    f"{float(rec['bal_acc_pct']):.1f} "
                    f"[{float(rec['bal_acc_ci95_lo']):.1f}--{float(rec['bal_acc_ci95_hi']):.1f}]"
                )
                cls_cell = (
                    f"{float(rec['adhd_correct_pct']):.1f} / "
                    f"{float(rec['non_adhd_correct_pct']):.1f}"
                )
            else:
                ba_cell, cls_cell = "--", "--"

            if pd.isna(rec["chance_p95"]):
                ch_cell = p_cell = win_cell = cln_cell = mod_cell = "--"
            else:
                ch_cell = f"{float(rec['chance_p95']):.3f}"
                p_cell = f"{float(rec['p_value']):.3f}"
                win_cell = _tex_escape(str(rec["winning_descriptors_kind"]))
                cln_cell = _tex_escape(str(rec["winning_level_cleaning"]))
                mod_disp = str(rec["winning_model"])
                if mod_disp == "logistic regression":
                    mod_disp = "logistic"
                mod_cell = _tex_escape(mod_disp)

            lines.append(
                " & ".join(
                    [
                        grp_cell,
                        eye_cell,
                        ana_cell,
                        chi_cell,
                        hi_cell,
                        ch_cell,
                        p_cell,
                        ba_cell,
                        cls_cell,
                        win_cell,
                        cln_cell,
                        mod_cell,
                    ]
                )
                + r" \\"
            )
            if (i + 1) % n_ana == 0 and i < n_per_grp - 1:
                lines.append(r"\addlinespace[0.8pt]")
        if g_idx < len(groups_cfg) - 1:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\endgroup", ""])
    tex_body = "\n".join(lines)
    _assert_clean_tex_body(tex_body)
    body_nc = "\n".join(ln for ln in lines if not ln.lstrip().startswith("%"))
    for tok in _WINNERS_FORBIDDEN_TOKENS:
        if tok in body_nc:
            raise AssertionError(f"Forbidden token {tok!r} found in LaTeX winners table.")
    for wd in _WINNERS_FORBIDDEN_WORDS:
        if re.search(rf"\b{re.escape(wd)}\b", body_nc):
            raise AssertionError(f"Forbidden word {wd!r} found in LaTeX winners table.")

    csv_df = out_df.drop(columns=["group_tex", "eye_tex"])
    return csv_df, tex_body


_TABLE_BUILDERS = {
    "cohort_characteristics": build_cohort_characteristics_table,
    "descriptor_catalog": build_descriptor_catalog_table,
    "decoding_winners": build_decoding_winners_table,
}


def build_decoding_table(config: Mapping[str, Any]) -> tuple[Path, Path]:
    """Build and write configured CSV and LaTeX tabular files."""
    table_type = str(config["table_type"])
    if table_type not in _TABLE_BUILDERS:
        allowed = ", ".join(sorted(_TABLE_BUILDERS))
        raise ValueError(f"Unknown table_type {table_type!r}; expected one of: {allowed}")
    csv_df, tex_body = _TABLE_BUILDERS[table_type](config)
    out = config["outputs"]
    csv_path = Path(out["csv_path"])
    tex_path = Path(out["tex_path"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    csv_df.to_csv(csv_path, index=False)
    tex_path.write_text(tex_body, encoding="utf-8")
    return csv_path, tex_path


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path]:
    """CLI entry point registered as ``eeg-decoding-table``."""
    p = argparse.ArgumentParser(description="Render a CSV/LaTeX decoding table from YAML config.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--derived-dir", type=Path, default=None)
    p.add_argument("--path", action="append", default=[], metavar="KEY=PATH")
    args = p.parse_args(argv)
    cfg_file = Path(args.config).expanduser().resolve()
    raw = load_yaml_config(cfg_file)
    base = cfg_file.parent
    derived_dir = Path(args.derived_dir).expanduser().resolve() if args.derived_dir else None
    raw_paths = dict(raw["paths"])
    for item in args.path:
        if "=" not in item:
            raise ValueError(f"Expected KEY=PATH for --path, got {item!r}.")
        k, v = item.split("=", 1)
        raw_paths[k] = None if v == "" else v
    out_raw = raw["outputs"]
    stem = str(out_raw.get("table_stem", cfg_file.stem))
    csv_name = str(
        out_raw.get("csv_name")
        or (Path(str(out_raw["csv_path"])).name if "csv_path" in out_raw else f"{stem}.csv")
    )
    tex_name = str(
        out_raw.get("tex_name")
        or (Path(str(out_raw["tex_path"])).name if "tex_path" in out_raw else f"{stem}.tex")
    )
    if args.output_dir is not None:
        out_dir = Path(args.output_dir).expanduser().resolve()
        csv_path = out_dir / Path(csv_name).name
        tex_path = out_dir / Path(tex_name).name
    else:
        out_dir = _resolve(base, out_raw["output_dir"])
        csv_path = (
            _resolve(base, out_raw["csv_path"]) if "csv_path" in out_raw else out_dir / csv_name
        )
        tex_path = (
            _resolve(base, out_raw["tex_path"]) if "tex_path" in out_raw else out_dir / tex_name
        )
    cfg = {
        **raw,
        "paths": {
            k: _resolve(base, v, derived_dir=derived_dir)
            for k, v in raw_paths.items()
            if v is not None
        },
        "outputs": {"output_dir": out_dir, "csv_path": csv_path, "tex_path": tex_path},
    }
    return build_decoding_table(cfg)


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-table``."""
    main()


if __name__ == "__main__":
    cli()
