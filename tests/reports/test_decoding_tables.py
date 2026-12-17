"""Unit tests for CSV and tabular-body LaTeX table builders."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eeg_adhd_epilepsy.analysis.cohort_summary import ALL_GROUPS, normalize_cohort_aggregates
from eeg_adhd_epilepsy.reports.decoding_tables import build_decoding_table
from eeg_adhd_epilepsy.reports.decoding_tables import main as table_cli_main

_DESCRIPTORS_YAML = Path(__file__).resolve().parents[2] / "configs" / "descriptors.yaml"
_PRECLEAN = {
    "excl_missing_corrupt_eeg",
    "excl_uncertain_diag",
    "excl_med_mismatch",
    "excluded",
    "all",
}


def _synthetic_cohort_aggregates() -> dict[str, object]:
    def _grp(
        n: int, *, stim: str = "none", adhd: str = "yes", rest: int | None = None
    ) -> dict[str, object]:
        return {
            "n_children": n,
            "n_raw_recordings_total": n,
            "raw_recordings_per_child_median": 1.0,
            "raw_recordings_per_child_min": 1,
            "raw_recordings_per_child_max": 1,
            "n_children_multi_raw_recordings": 0,
            "n_bids_children": n if rest is not None else 0,
            "n_bids_recordings_total": n if rest is not None else 0,
            "age_n_known": n,
            "age_n_missing": 0,
            "age_median": 10.0,
            "age_q25": 8.0,
            "age_q75": 12.0,
            "age_min": 6.0,
            "age_max": 16.0,
            "n_age_0_4": 0,
            "n_age_5_8": 0,
            "n_age_9_12": n,
            "n_age_13_18": 0,
            "n_age_gt_18_completed_years": 0,
            "n_age_missing": 0,
            "n_female": n,
            "n_male": 0,
            "n_sex_missing": 0,
            "n_adhd_yes": n if adhd == "yes" else 0,
            "n_adhd_no": n if adhd == "no" else 0,
            "n_adhd_uncertain_missing": n if adhd == "unc" else 0,
            "n_epilepsy_yes": n,
            "n_epilepsy_no": 0,
            "n_epilepsy_missing": 0,
            "n_asm_resistant": 0,
            "n_asm_resistant_without_epilepsy": 0,
            "n_autism_yes": 0,
            "n_autism_no": n,
            "n_autism_missing": 0,
            "n_med_mph": n if stim == "mph" else 0,
            "n_med_ldx": n if stim == "ldx" else 0,
            "n_med_other_stim": n if stim == "other" else 0,
            "n_med_none": n if stim == "none" else 0,
            "n_with_ec": rest,
            "n_with_eo": rest,
        }

    g = {k: _grp(1, rest=1 if k not in _PRECLEAN else None) for k in ALL_GROUPS}
    g["med_mph"] = _grp(1, stim="mph", rest=1)
    g["med_ldx"] = _grp(1, stim="ldx", rest=1)
    g["med_other_stim"] = _grp(1, stim="other", rest=1)
    g["adhd_stimulant"] = {
        **_grp(3, rest=3),
        "n_med_mph": 1,
        "n_med_ldx": 1,
        "n_med_other_stim": 1,
        "n_med_none": 0,
    }
    g["adhd_no_medication"] = _grp(1, rest=1)
    g["non_adhd"] = _grp(1, adhd="no", rest=1)
    g["analysed"] = {
        **_grp(5, rest=5),
        "n_adhd_yes": 4,
        "n_adhd_no": 1,
        "n_med_mph": 1,
        "n_med_ldx": 1,
        "n_med_other_stim": 1,
        "n_med_none": 2,
    }
    g["excl_no_usable_rest"] = _grp(1, rest=0)
    g["excl_age_0_4"] = {**_grp(1, rest=1), "n_age_0_4": 1, "n_age_9_12": 0}
    g["excluded"] = {
        **_grp(5, rest=None),
        "n_age_0_4": 1,
        "n_age_9_12": 4,
        "n_bids_children": 2,
        "n_bids_recordings_total": 2,
    }
    g["all"] = {
        **_grp(10, rest=None),
        "n_age_0_4": 1,
        "n_age_9_12": 9,
        "n_adhd_yes": 9,
        "n_adhd_no": 1,
        "n_med_mph": 1,
        "n_med_ldx": 1,
        "n_med_other_stim": 1,
        "n_med_none": 7,
        "n_bids_children": 7,
        "n_bids_recordings_total": 7,
    }
    raw = {
        "dataset_totals": {
            "raw_metadata_rows": 10,
            "raw_unique_children": 10,
            "clean_bids_rows": 7,
            "clean_bids_unique_children": 7,
            "pre_cleaning_excluded_children": 3,
            "post_cleaning_excluded_children": 2,
            "analysed_children": 5,
            "excluded_children": 5,
        },
        "groups": g,
    }
    return normalize_cohort_aggregates(raw)


def _assert_tabular_only(tex_text: str) -> None:
    assert r"\begin{tabular" in tex_text
    assert r"\begin{table" not in tex_text
    assert r"\caption" not in tex_text
    assert r"\label" not in tex_text


@pytest.mark.unit
def test_build_all_three_table_types_from_synthetic_inputs(tmp_path):
    agg_p = tmp_path / "agg.json"
    agg_p.write_text(json.dumps(_synthetic_cohort_aggregates()), encoding="utf-8")
    csv1, tex1 = build_decoding_table(
        {
            "table_type": "cohort_characteristics",
            "paths": {"cohort_aggregates": agg_p},
            "outputs": {"csv_path": tmp_path / "t1.csv", "tex_path": tmp_path / "t1.tex"},
        }
    )
    df1 = pd.read_csv(csv1)
    assert len(df1) >= 20 and int(df1.loc[0, "all_n"]) == 10
    _assert_tabular_only(tex1.read_text(encoding="utf-8"))

    csv2, tex2 = build_decoding_table(
        {
            "table_type": "descriptor_catalog",
            "paths": {"descriptors_yaml": _DESCRIPTORS_YAML},
            "outputs": {"csv_path": tmp_path / "t2.csv", "tex_path": tmp_path / "t2.tex"},
        }
    )
    assert len(pd.read_csv(csv2)) == 46
    _assert_tabular_only(tex2.read_text(encoding="utf-8"))

    rows = []
    for cohort in ("pooled_01_all_subjects_total", "pooled_02_no_epilepsy_total"):
        for scope in ("EC_baseline", "pooled"):
            for matched, kind, win in (
                (
                    True,
                    "descriptors",
                    "base|epoch|subfamily|aperiodic|baseline|all_dimensions|logreg",
                ),
                (
                    False,
                    "descriptors",
                    "baserejected_30hz|epoch|flat|all|baseline|pca_0.95|random_forest",
                ),
                (False, "metadata", ""),
            ):
                rows.append(
                    {
                        "cohort": cohort,
                        "target": "med_adhd_vs_ctrl",
                        "scope": scope,
                        "matched": matched,
                        "kind": kind,
                        "search_variant": "all",
                        "n_pos_best": 20,
                        "n_neg_best": 20 if matched else 25,
                        "n_children_best": 40 if matched else 45,
                        "highest_auc": 0.65,
                        "chance_p95": 0.60 if kind == "descriptors" else np.nan,
                        "p_highest": 0.01 if kind == "descriptors" else np.nan,
                        "above_chance": kind == "descriptors",
                        "bal_acc_pct": 60.0,
                        "bal_acc_ci95_lo": 54.0,
                        "bal_acc_ci95_hi": 66.0,
                        "sens_pct": 58.0,
                        "spec_pct": 62.0,
                        "best_analysis": win,
                    }
                )
    ch_p = tmp_path / "chance.parquet"
    pd.DataFrame(rows).to_parquet(ch_p, index=False)
    csv3, tex3 = build_decoding_table(
        {
            "table_type": "decoding_winners",
            "target": "med_adhd_vs_ctrl",
            "paths": {"chance_summary": ch_p, "descriptors_yaml": _DESCRIPTORS_YAML},
            "outputs": {"csv_path": tmp_path / "t3.csv", "tex_path": tmp_path / "t3.tex"},
            "groups": [
                {
                    "key": "all",
                    "cohort": "pooled_01_all_subjects_total",
                    "label": "All children",
                    "tex_label": r"All\\children",
                },
                {
                    "key": "no_epilepsy",
                    "cohort": "pooled_02_no_epilepsy_total",
                    "label": "Without epilepsy",
                    "tex_label": r"Without\\epilepsy",
                },
            ],
            "scopes": [
                {"scope": "EC_baseline", "label": "Eyes closed"},
                {"scope": "pooled", "label": "Both"},
            ],
            "analyses": [
                {
                    "series": "matched_eeg",
                    "label": "Matched",
                    "matched": True,
                    "kind": "descriptors",
                },
                {
                    "series": "unmatched_eeg",
                    "label": "Not matched",
                    "matched": False,
                    "kind": "descriptors",
                },
                {
                    "series": "matching_variables_only",
                    "label": "Matching variables only",
                    "matched": False,
                    "kind": "metadata",
                },
            ],
        }
    )
    assert len(pd.read_csv(csv3)) == 12
    t3_txt = tex3.read_text(encoding="utf-8")
    _assert_tabular_only(t3_txt)
    assert "All descriptors (all features, PCA 95\\%)" in t3_txt


@pytest.mark.unit
def test_table_cli_with_derived_dir_override(tmp_path):
    derived = tmp_path / "derived"
    derived.mkdir()
    (derived / "cohort_aggregates.json").write_text(
        json.dumps(_synthetic_cohort_aggregates()), encoding="utf-8"
    )
    out_dir = tmp_path / "out"
    reports = Path(__file__).resolve().parents[2] / "configs" / "reports"
    csv_p, tex_p = table_cli_main(
        [
            "--config",
            str(reports / "decoding_cohort_table.yaml"),
            "--derived-dir",
            str(derived),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert csv_p.is_file() and tex_p.is_file()

    cat_csv, cat_tex = table_cli_main(
        [
            "--config",
            str(reports / "descriptor_catalog_table.yaml"),
            "--output-dir",
            str(out_dir),
            "--path",
            "descriptor_catalog=",
        ]
    )
    assert cat_csv.is_file() and cat_tex.is_file()
