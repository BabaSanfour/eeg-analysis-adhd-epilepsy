"""Unit tests for public child-level decoding summary and figure-rendering contracts."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.text as mtext
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL
from eeg_adhd_epilepsy.analysis.decoding_summary import (
    assert_no_identifiers,
    build_analysis_summaries,
    build_null_curves,
    build_score_matrix,
    chance_band_for_highest_auc,
    classify_curve_position,
    drop_incomplete_pairs,
    five_part_fair_score,
    highest_score_over_analyses,
    summarize_score_matrix,
)
from eeg_adhd_epilepsy.reports.decoding_figure import (
    _build_figure_numbers,
    _draw_panel,
    load_figure_tables,
)
from eeg_adhd_epilepsy.reports.decoding_figure import main as figure_cli_main
from eeg_adhd_epilepsy.viz.decoding_style import (
    MM_PER_INCH,
    SURFACE,
    draw_bottom_legend,
    pub_style,
    resolve_font_sizes,
)

_META = {
    "cohort": "c1",
    "target": "t1",
    "scope": "EC_baseline",
    "kind": "descriptors",
    "variant": "base",
    "representation": "epoch",
    "selection_mode": "baseline",
    "reduction_mode": "all_dimensions",
    "model": "logreg",
}


@pytest.mark.unit
def test_per_analysis_whole_pair_mask_and_best_row_counts(tmp_path):
    labels = np.array([1, 0, 1, 1, 0, 0, 0, 1, 0], dtype=np.int8)
    pairs = np.array(["p1", "p1", "p2", "p3", "p3", "p4", "p4", "p5", "p5"])
    row0 = [0.6, 0.5, 0.8, 0.4, 0.7, 0.3, 0.4, 0.5, 0.6]
    row1 = [0.9, 0.1, 0.5, 0.2, np.nan, 0.1, 0.2, 0.8, 0.2]
    coords = {"y": ("child", labels), MATCH_PAIR_COL: ("child", pairs)}
    scores = xr.DataArray(np.array([row0, row1]), dims=("analysis", "child"), coords=coords)

    masked = drop_incomplete_pairs(scores)
    assert masked.shape == (2, 6)
    assert masked.coords[MATCH_PAIR_COL].values.tolist() == ["p1", "p1", "p3", "p3", "p5", "p5"]
    assert np.all(np.isfinite(masked.values[0])) and np.all(np.isnan(masked.values[1, 2:4]))

    meta = pd.DataFrame(
        [
            {**_META, "analysis_mode": "flat", "unit_name": "all", "coverage_frac": 1.0},
            {**_META, "analysis_mode": "sensor", "unit_name": "Fz", "coverage_frac": 0.9},
        ]
    )
    npz_p = tmp_path / "m.npz"
    meta.to_parquet(tmp_path / "m_meta.parquet", index=False)
    np.savez_compressed(npz_p, S=scores.to_numpy(), y=labels, **{MATCH_PAIR_COL: pairs})
    task = {"npz_path": npz_p, "n_shuffles": 50, "n_repeats": 5, "n_bootstrap": 5, "n_parts": 2}
    summary = summarize_score_matrix(task)
    assert summary["highest_auc"] == pytest.approx(1.0)
    assert (summary["n_pos_best"], summary["n_neg_best"], summary["n_children_best"]) == (2, 2, 4)


@pytest.mark.unit
def test_chance_band_p_value_and_above_band_equivalence():
    rng, n_pairs = np.random.default_rng(12), 25
    labels = np.tile([0, 1], n_pairs).astype(np.int8)
    coords = {"y": ("child", labels), MATCH_PAIR_COL: ("child", np.repeat(np.arange(n_pairs), 2))}

    arr_sig = rng.normal(0.0, 1.0, size=(5, 2 * n_pairs))
    arr_sig[0] = labels * 2.5 + rng.normal(0.0, 0.4, size=2 * n_pairs)
    res_sig = chance_band_for_highest_auc(
        xr.DataArray(arr_sig, dims=("analysis", "child"), coords=coords), n_shuffles=1000, seed=7
    )
    k_sig = int(np.sum(res_sig["null_highest"] >= res_sig["highest_auc"]))
    assert res_sig["p_value"] == pytest.approx((k_sig + 1) / 1001.0)
    assert res_sig["above_chance"] is True and res_sig["p_value"] <= 0.05

    base = np.repeat(np.linspace(0.0, 1.0, n_pairs), 2)
    arr_null = np.tile(base, (3, 1)) + rng.normal(0.0, 0.05, size=(3, 2 * n_pairs))
    res_null = chance_band_for_highest_auc(
        xr.DataArray(arr_null, dims=("analysis", "child"), coords=coords), n_shuffles=1000, seed=9
    )
    k_null = int(np.sum(res_null["null_highest"] >= res_null["highest_auc"]))
    assert res_null["p_value"] == pytest.approx((k_null + 1) / 1001.0)
    assert res_null["above_chance"] is False and res_null["p_value"] > 0.05


@pytest.mark.unit
def test_highest_score_respects_eighty_percent_coverage():
    cols = ["n_children", "n_pos", "n_neg", "child_auc", "analysis_mode", "unit_name"]
    rows = [
        (79, 40, 39, 0.99, "flat", "all"),
        (80, 40, 40, 0.72, "sensor", "Fz"),
        (100, 50, 50, 0.65, "subfamily", "aperiodic"),
        (100, 50, 50, np.nan, "descriptor", "alpha"),
    ]
    df = pd.DataFrame([{**_META, "matched": True, **dict(zip(cols, r))} for r in rows])
    res = highest_score_over_analyses(
        df, cohort="c1", target="t1", matched=True, scope="EC_baseline", kind="descriptors"
    )
    assert res is not None and (res["n_total"], res["n_kept"], res["n_children_best"]) == (4, 2, 80)
    assert res["highest_auc"] == pytest.approx(0.72)


@pytest.mark.unit
def test_five_part_fair_score_and_identifier_guard():
    rng, n_pairs = np.random.default_rng(42), 20
    labels = np.tile([0, 1], n_pairs).astype(np.int8)
    arr = rng.normal(0.0, 1.0, size=(4, 2 * n_pairs))
    arr[1] = labels * 2.0 + rng.normal(0.0, 0.5, size=2 * n_pairs)
    coords = {"y": ("child", labels), MATCH_PAIR_COL: ("child", np.repeat(np.arange(n_pairs), 2))}
    da = xr.DataArray(arr, dims=("analysis", "child"), coords=coords)
    fair = five_part_fair_score(da, n_parts=5, n_repeats=20, n_bootstrap=20, seed=3)
    assert 0.5 < fair["fair_auc"] <= 1.0 and fair["fair_ci95_low"] <= fair["fair_ci95_high"]

    with pytest.raises(ValueError, match="Identifier columns"):
        assert_no_identifiers(["panel", "participant_id"], "figure_numbers")


@pytest.mark.unit
def test_cli_smoke_render_four_row_score_panel(tmp_path):
    specs = [
        ("c1", True, "descriptors", 0.62, 0.59, 0.01, True, 40, 40),
        ("c1", False, "descriptors", 0.64, 0.58, 0.005, True, 50, 60),
        ("c1", False, "metadata", 0.61, np.nan, np.nan, False, 50, 60),
        ("c2", True, "descriptors", 0.54, 0.60, 0.40, False, 25, 25),
    ]
    cols = [
        "cohort",
        "matched",
        "kind",
        "highest_auc",
        "chance_p95",
        "p_highest",
        "above_chance",
        "n_pos_best",
        "n_neg_best",
    ]
    chance = pd.DataFrame(specs, columns=cols).assign(
        target="t1",
        scope="EC_baseline",
        n_children_best=lambda d: d["n_pos_best"] + d["n_neg_best"],
        fair_auc=0.56,
        fair_ci95_low=0.49,
        fair_ci95_high=0.63,
    )
    chance_p = tmp_path / "c.parquet"
    chance.to_parquet(chance_p, index=False)
    rows = [
        {"label": "Group 1", "cohort": "c1", "target": "t1", "color": "all"},
        {"label": "Group 2", "cohort": "c2", "target": "t1", "color": "no_autism"},
    ]
    panel = {
        "id": "c",
        "type": "score",
        "title": "c   Scores",
        "box": [0.14, 0.98, 0.88, 0.16],
        "title_left": 0.03,
        "color_dot_by_sig": True,
        "scopes": [["EC_baseline", "Eyes closed"]],
        "rows": rows,
    }
    out = {"output_dir": str(tmp_path / "out"), "figure_stem": "smoke", "write_fair_twin": True}
    cfg = {
        "paths": {"chance_summary": str(chance_p)},
        "figure": {"width_mm": 183.0, "height_mm": 90.0},
        "outputs": out,
        "panels": [panel],
    }
    cfg_p = tmp_path / "smoke.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    pdf_p, png_p, csv_p = figure_cli_main(["--config", str(cfg_p)])
    assert pdf_p.is_file() and png_p.is_file() and (tmp_path / "out" / "smoke_fair.png").is_file()
    out_df = pd.read_csv(csv_p)
    assert len(out_df) == 4 and set(out_df["panel"]) == {"c"}


@pytest.mark.unit
def test_config_driven_width_and_min_font_floor(tmp_path):
    sizes = resolve_font_sizes(
        {"min_font_pt": 7.0, "fonts": {"base": 6.0, "label": 7.2, "title": 8.5}}
    )
    assert min(sizes.values()) == pytest.approx(7.0)
    assert sizes["base"] == pytest.approx(7.0) and sizes["title"] == pytest.approx(8.5)

    chance = pd.DataFrame(
        [("c1", True, "descriptors", 0.62, 0.59, 0.01, True, 40, 40)],
        columns=[
            "cohort",
            "matched",
            "kind",
            "highest_auc",
            "chance_p95",
            "p_highest",
            "above_chance",
            "n_pos_best",
            "n_neg_best",
        ],
    ).assign(target="t1", scope="EC_baseline", n_children_best=80)
    chance_p = tmp_path / "c.parquet"
    chance.to_parquet(chance_p, index=False)
    fcfg = {
        "width_mm": 170.0,
        "height_mm": 90.0,
        "dpi": 400,
        "min_font_pt": 7.0,
        "fonts": {"base": 7.0, "label": 7.2, "value": 7.2, "subhead": 7.6, "title": 8.5},
    }
    panel = {
        "id": "c",
        "type": "score",
        "title": "c   Scores",
        "box": [0.16, 0.98, 0.88, 0.18],
        "title_left": 0.03,
        "scopes": [["EC_baseline", "Eyes closed"]],
        "rows": [{"label": "Group 1", "cohort": "c1", "target": "t1", "color": "all"}],
    }
    cfg = {
        "paths": {"chance_summary": str(chance_p)},
        "figure": fcfg,
        "outputs": {"output_dir": str(tmp_path / "out"), "figure_stem": "w170"},
        "panels": [panel],
    }
    cfg_p = tmp_path / "w170.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    pdf_p, _, _ = figure_cli_main(["--config", str(cfg_p)])
    m = re.search(
        rb"/MediaBox\s*\[\s*([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*\]",
        pdf_p.read_bytes(),
    )
    assert m is not None
    w_mm = (float(m.group(3)) - float(m.group(1))) * 25.4 / 72.0
    assert w_mm == pytest.approx(170.0, abs=0.05)

    tables = load_figure_tables(cfg)
    with pub_style(fcfg):
        fig = plt.figure(figsize=(170.0 / MM_PER_INCH, 90.0 / MM_PER_INCH), facecolor=SURFACE)
        _draw_panel(fig, panel, tables, {"c": panel})
        fig.canvas.draw()
        fonts = [
            float(t.get_fontsize())
            for t in fig.findobj(mtext.Text)
            if t.get_visible() and t.get_text().strip()
        ]
        plt.close(fig)
    assert fonts and min(fonts) >= 7.0


@pytest.mark.unit
def test_within_child_and_multiclass_matrices_and_null_curves(tmp_path):
    fits = pd.DataFrame(
        [
            {
                **_META,
                "fit": "f1",
                "target": "condition_separation",
                "analysis_mode": "flat",
                "unit_name": "all",
            },
            {
                **_META,
                "fit": "f2",
                "target": "condition_separation",
                "analysis_mode": "sensor",
                "unit_name": "Cz",
            },
            {
                **_META,
                "fit": "m1",
                "target": "condition_separation",
                "kind": "metadata",
                "analysis_mode": "flat",
                "unit_name": "all",
            },
        ]
    )
    preds_f1 = pd.DataFrame(
        {
            "Group": ["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4"],
            "Group_id": ["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4"],
            "y_true": [0, 1, 1, 0, 0, 1, 1, 0],
            "y_proba_0": [0.8, 0.2, 0.3, 0.7, 0.85, 0.15, 0.25, 0.75],
            "y_proba_1": [0.2, 0.8, 0.7, 0.3, 0.15, 0.85, 0.75, 0.25],
        }
    )
    # Fit #2 adds a new child-pair (p5/c5) with balanced EC/EO rows.
    preds_f2 = pd.DataFrame(
        {
            "Group": ["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4", "p5", "p5"],
            "Group_id": ["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4", "c5", "c5"],
            "y_true": [0, 1, 1, 0, 0, 1, 1, 0, 0, 1],
            "y_proba_0": [0.9, 0.1, 0.1, 0.9, 0.85, 0.15, 0.2, 0.8, 0.85, 0.15],
            "y_proba_1": [0.1, 0.9, 0.9, 0.1, 0.15, 0.85, 0.8, 0.2, 0.15, 0.85],
        }
    )
    preds_by_key = {
        ("f1", "logreg"): preds_f1,
        ("f2", "logreg"): preds_f2,
        ("m1", "logreg"): preds_f1,
    }

    da, _ = build_score_matrix(fits.iloc[:2], preds_by_key, matched=True)
    assert da.shape == (2, 10)
    assert len(da.coords[MATCH_PAIR_COL]) == 10
    summary_df = build_analysis_summaries(fits, preds_by_key)
    row_f2 = summary_df.loc[summary_df["analysis_mode"] == "sensor"].iloc[0]
    assert (row_f2["n_children"], row_f2["n_obs"]) == (5, 10)

    meta_only, _ = build_score_matrix(fits.iloc[2:3], preds_by_key, matched=False)
    m_df = pd.DataFrame([{**_META, "kind": "metadata", "coverage_frac": 1.0}])
    npz_m = tmp_path / "meta.npz"
    m_df.to_parquet(tmp_path / "meta_meta.parquet", index=False)
    np.savez_compressed(npz_m, S=meta_only.to_numpy(), y=np.asarray(meta_only.coords["y"]))
    meta_summary = summarize_score_matrix(
        {
            "npz_path": npz_m,
            "n_shuffles": 0,
            "n_repeats": 2,
            "n_bootstrap": 2,
            "n_parts": 2,
            "ba_n_bootstrap": 10,
        }
    )
    assert meta_summary["search_variant"] == "all"
    assert np.isfinite(meta_summary["bal_acc_pct"])

    # 3-class macro OvR summary, score matrix, and smoothed null curve.
    rng = np.random.default_rng(10)
    tri_rows = []
    for cid in range(24):
        cls_id = cid % 3
        probs = np.full(3, 0.15)
        probs[cls_id] = 0.70
        probs = probs + rng.uniform(0.0, 0.02, size=3)
        probs /= probs.sum()
        tri_rows.append(
            {
                "Group": f"g{cid // 2}",
                "Group_id": f"c{cid}",
                "y_true": cls_id,
                "y_proba_0": probs[0],
                "y_proba_1": probs[1],
                "y_proba_2": probs[2],
            }
        )
    tri_fits = pd.DataFrame(
        [
            {
                **_META,
                "fit": "age1",
                "target": "age_separation",
                "analysis_mode": "flat",
                "unit_name": "all",
            }
        ]
    )
    tri_df = pd.DataFrame(tri_rows)
    tri_da, tri_meta = build_score_matrix(tri_fits, {("age1", "logreg"): tri_df}, matched=False)
    assert tri_da.ndim == 3 and tri_da.sizes["class"] == 3
    tri_sum = build_analysis_summaries(tri_fits, {("age1", "logreg"): tri_df})
    curves = build_null_curves(tri_sum, n_points=5, n_shuffles=80, seed=11)
    assert "age_separation" in curves
    pos = classify_curve_position(
        np.array([24.0]), np.array([0.92]), curve=curves["age_separation"]
    )
    assert pos.tolist() == ["above"]

    npz_t = tmp_path / "tri.npz"
    tri_meta["coverage_frac"] = 1.0
    tri_meta.to_parquet(tmp_path / "tri_meta.parquet", index=False)
    np.savez_compressed(npz_t, S=tri_da.to_numpy(), y=np.asarray(tri_da.coords["y"]))
    s_tri = summarize_score_matrix(
        {"npz_path": npz_t, "n_shuffles": 20, "n_repeats": 2, "n_bootstrap": 2, "n_parts": 2}
    )
    assert s_tri["counts_label"] == "8/8/8" and np.isnan(s_tri["bal_acc_pct"])


@pytest.mark.unit
def test_cloud_and_variant_panels_and_missing_curve_fail_loudly(tmp_path):
    chance = pd.DataFrame(
        [
            (
                "c1",
                "t_bin",
                "EC_baseline",
                "descriptors",
                "base",
                True,
                0.65,
                0.59,
                0.01,
                True,
                30,
                30,
                60,
                "30/30",
            ),
            (
                "c1",
                "t_tri",
                "EC_baseline",
                "descriptors",
                "all",
                False,
                0.81,
                0.60,
                0.01,
                True,
                20,
                20,
                60,
                "20/20/20",
            ),
        ],
        columns=[
            "cohort",
            "target",
            "scope",
            "kind",
            "search_variant",
            "matched",
            "highest_auc",
            "chance_p95",
            "p_highest",
            "above_chance",
            "n_pos_best",
            "n_neg_best",
            "n_children_best",
            "counts_label",
        ],
    )
    summaries = pd.DataFrame(
        [
            {
                "cohort": "01_all_subjects_a",
                "target": "t_tri",
                "kind": "descriptors",
                "n_children": 30,
                "child_auc": 0.81,
            },
            {
                "cohort": "other_b",
                "target": "t_tri",
                "kind": "descriptors",
                "n_children": 60,
                "child_auc": 0.51,
            },
        ]
    )
    chance_p, sum_p = tmp_path / "chance.parquet", tmp_path / "sum.parquet"
    chance.to_parquet(chance_p, index=False)
    summaries.to_parquet(sum_p, index=False)

    cloud_panel = {
        "id": "f",
        "type": "cloud",
        "title": "f   Cloud",
        "box": [0.15, 0.95, 0.45, 0.12],
        "target": "t_tri",
        "kind": "descriptors",
        "null_curve_key": "t_tri",
        "peaks_from_panel": "a",
        "include_unmatched_peaks": True,
        "cohort_groups": {"01_all_subjects": {"key": "all", "label": "All", "color": "all"}},
    }
    score_panel = {
        "id": "a",
        "type": "score",
        "title": "a   Variants",
        "box": [0.15, 0.95, 0.92, 0.55],
        "include_metadata": False,
        "legend_not_above_chance": True,
        "color_dot_by_sig": True,
        "scopes": [["EC_baseline", "Eyes closed"]],
        "rows": [
            {
                "label": "Var A",
                "cohort": "c1",
                "variant": "base",
                "target": "t_bin",
                "color": "all",
                "skip_cov_not_run_label": True,
            },
        ],
    }
    missing_cfg = {
        "paths": {
            "chance_summary": chance_p,
            "analysis_summaries": sum_p,
            "null_curves": tmp_path / "missing.json",
        },
        "panels": [score_panel, cloud_panel],
    }
    with pytest.raises(FileNotFoundError, match="null_curves"):
        load_figure_tables(missing_cfg)

    curves_p = tmp_path / "null_curves.json"
    curves_p.write_text(
        '{"t_tri": {"shares": [0.33, 0.33, 0.34], "n_shuffles": 50, '
        '"grid_n": [12, 120], "grid_lo": [0.38, 0.44], "grid_hi": [0.62, 0.56]}}',
        encoding="utf-8",
    )
    ok_cfg = {
        "paths": {"chance_summary": chance_p, "analysis_summaries": sum_p, "null_curves": curves_p},
        "figure": {
            "width_mm": 170.0,
            "height_mm": 120.0,
            "min_font_pt": 7.0,
            "fonts": {"base": 7.0, "label": 7.2, "title": 8.5},
        },
        "outputs": {
            "output_dir": tmp_path / "out",
            "figure_stem": "checks",
            "numbers_format": "cloud_summary",
        },
        "panels": [score_panel, {**cloud_panel, "peaks_from_panel": "a"}],
    }
    tables = load_figure_tables(ok_cfg)
    nums = _build_figure_numbers(ok_cfg, tables)
    assert set(nums["row_type"]) == {"score", "cloud_summary"}
    with pub_style(ok_cfg["figure"]):
        fig = plt.figure(figsize=(170.0 / MM_PER_INCH, 120.0 / MM_PER_INCH), facecolor=SURFACE)
        _draw_panel(fig, ok_cfg["panels"][0], tables, {"a": ok_cfg["panels"][0]})
        _draw_panel(fig, ok_cfg["panels"][1], tables, {"a": ok_cfg["panels"][0]})
        right_mm = draw_bottom_legend(
            fig,
            {
                "y_fig": 0.02,
                "fontsize": 7.0,
                "title": "Legend:",
                "items": [
                    {"color": "all", "label": "All"},
                    {"color": "between_curves", "label": "Between curves"},
                ],
            },
            170.0,
        )
        plt.close(fig)
    assert 0.0 < right_mm <= 170.0


@pytest.mark.unit
def test_report_yaml_configs_schema_and_clean_names():
    root = Path(__file__).resolve().parents[2]
    reports_dir = root / "configs" / "reports"
    expected_yamls = {
        "decoding_cohort_figure.yaml",
        "decoding_checks_figure.yaml",
        "decoding_cohort_table.yaml",
        "descriptor_catalog_table.yaml",
        "decoding_winners_table.yaml",
    }
    assert expected_yamls.issubset({p.name for p in reports_dir.glob("*.yaml")})

    stage_re = re.compile(r"\b(?:stage|step)\s+\d+\b", re.I)
    rev_re = re.compile(r"\brev\d+\b", re.I)
    draft_re = re.compile(r"\bfig1_[a-z]\b|\bsupp_(?:fig|table)\d+\b", re.I)
    s_code_re = re.compile(r"\bS(?:1[0-2]|[1-9])\b")
    viz_names = (
        "child_histograms_panel.py",
        "cloud_panel.py",
        "cohort_panel.py",
        "decoding_style.py",
        "score_panel.py",
        "utils.py",
        "workflow_panel.py",
    )
    files_to_audit = list(reports_dir.glob("*.yaml")) + [
        root / "eeg_adhd_epilepsy" / "viz" / name for name in viz_names
    ]
    files_to_audit.extend(
        [
            root / "eeg_adhd_epilepsy" / "analysis" / "cohort_summary.py",
            root / "eeg_adhd_epilepsy" / "analysis" / "descriptor_catalog.py",
            root / "eeg_adhd_epilepsy" / "analysis" / "decoding_summary.py",
            root / "eeg_adhd_epilepsy" / "reports" / "decoding_figure.py",
            root / "eeg_adhd_epilepsy" / "reports" / "decoding_tables.py",
        ]
    )
    for path in files_to_audit:
        txt = path.read_text(encoding="utf-8")
        assert not stage_re.search(txt), f"Stage reference found in {path}"
        assert not rev_re.search(txt), f"Review reference found in {path}"
        assert not draft_re.search(txt), f"Draft figure/table label found in {path}"
        assert not s_code_re.search(txt), f"Paper stage/table label found in {path}"

    for fig_name in ("decoding_cohort_figure.yaml", "decoding_checks_figure.yaml"):
        cfg = yaml.safe_load((reports_dir / fig_name).read_text(encoding="utf-8"))
        assert float(cfg["figure"]["width_mm"]) == pytest.approx(170.0)
        assert float(cfg["figure"]["min_font_pt"]) >= 7.0
        assert cfg["panels"]

    for tab_name, exp_type in (
        ("decoding_cohort_table.yaml", "cohort_characteristics"),
        ("descriptor_catalog_table.yaml", "descriptor_catalog"),
        ("decoding_winners_table.yaml", "decoding_winners"),
    ):
        cfg = yaml.safe_load((reports_dir / tab_name).read_text(encoding="utf-8"))
        assert cfg["table_type"] == exp_type
