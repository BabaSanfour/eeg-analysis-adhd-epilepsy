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
    summarize_binary_cutoff_accuracy,
    summarize_score_matrix,
)
from eeg_adhd_epilepsy.reports.decoding_figure import (
    _draw_panel,
    _resolve_figure_config,
    load_figure_tables,
)
from eeg_adhd_epilepsy.reports.decoding_figure import main as figure_cli_main
from eeg_adhd_epilepsy.viz.decoding_style import (
    MM_PER_INCH,
    SURFACE,
    pub_style,
    resolve_font_sizes,
)
from eeg_adhd_epilepsy.viz.score_panel import resolve_score_panel_entries

_CFG = Path(__file__).resolve().parents[2] / "configs"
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
    task = {
        "npz_path": npz_p,
        "n_shuffles": 50,
        "n_repeats": 5,
        "n_bootstrap": 5,
        "n_parts": 2,
        "ba_n_bootstrap": 5,
        "coverage_fraction": 0.80,
        "max_dropped_rows": 0,
        "require_balanced_labels": True,
        "seed": 0,
        "search_variant": "all",
    }
    summary = summarize_score_matrix(task)
    assert summary["highest_auc"] == pytest.approx(1.0)
    assert (summary["n_pos_best"], summary["n_neg_best"], summary["n_children_best"]) == (2, 2, 4)

    with pytest.raises(KeyError):
        summarize_score_matrix({"npz_path": npz_p})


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
        df,
        cohort="c1",
        target="t1",
        matched=True,
        scope="EC_baseline",
        kind="descriptors",
        max_dropped_rows=1,
    )
    assert res is not None and (res["n_total"], res["n_kept"], res["n_children_best"]) == (4, 2, 80)
    assert res["highest_auc"] == pytest.approx(0.72)
    with pytest.raises(ValueError):
        highest_score_over_analyses(
            df, cohort="c1", target="t1", matched=True, scope="EC_baseline", kind="descriptors"
        )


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
        ("c2", False, "descriptors", 0.55, 0.59, 0.30, False, 30, 30),
        ("c2", False, "metadata", 0.52, np.nan, np.nan, False, 30, 30),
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
        search_variant="all",
        counts_label=lambda d: d["n_pos_best"].astype(str) + "/" + d["n_neg_best"].astype(str),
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
        "header_ratio": 0.088,
        "color_dot_by_sig": True,
        "scopes": [["EC_baseline", "Eyes closed"]],
        "rows": rows,
    }
    out = {
        "output_dir": str(tmp_path / "out"),
        "figure_stem": "smoke",
        "write_fair_twin": True,
        "fair_twin_stem": "smoke_fair",
    }
    cfg = {
        "paths": {
            "chance_summary": str(chance_p),
            "labels": str(_CFG / "reports/decoding_labels.yaml"),
            "style": str(_CFG / "reports/decoding_style.yaml"),
        },
        "figure": {"width_mm": 183.0, "height_mm": 90.0},
        "outputs": out,
        "panels": [panel],
    }
    cfg_p = tmp_path / "smoke.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    pdf_p, png_p, csv_p = figure_cli_main(["--config", str(cfg_p)])
    assert pdf_p.is_file() and png_p.is_file() and (tmp_path / "out" / "smoke_fair.png").is_file()
    out_df = pd.read_csv(csv_p)
    assert len(out_df) == 6 and set(out_df["panel"]) == {"c"}

    dup_chance = pd.concat([chance, chance.iloc[[0]]], ignore_index=True)
    resolved_panel = _resolve_figure_config(cfg, cfg["paths"], tmp_path / "out", _CFG, False)[
        "panels"
    ][0]
    with pytest.raises(ValueError):
        resolve_score_panel_entries(resolved_panel, dup_chance)

    with pytest.raises(KeyError):
        load_figure_tables({"paths": {}, "panels": [{"id": "c", "type": "score"}]})


@pytest.mark.unit
def test_config_driven_width_and_min_font_floor(tmp_path):
    sizes = resolve_font_sizes(
        {"min_font_pt": 7.0, "fonts": {"base": 6.0, "label": 7.2, "title": 8.5}}
    )
    assert min(sizes.values()) == pytest.approx(7.0)
    assert sizes["base"] == pytest.approx(7.0) and sizes["title"] == pytest.approx(8.5)

    chance = pd.DataFrame(
        [
            ("c1", True, "descriptors", 0.62, 0.59, 0.01, True, 40, 40),
            ("c1", False, "descriptors", 0.64, 0.58, 0.005, True, 50, 60),
            ("c1", False, "metadata", 0.61, np.nan, np.nan, False, 50, 60),
        ],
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
    ).assign(
        target="t1",
        scope="EC_baseline",
        search_variant="all",
        counts_label=lambda d: d["n_pos_best"].astype(str) + "/" + d["n_neg_best"].astype(str),
        n_children_best=lambda d: d["n_pos_best"] + d["n_neg_best"],
    )
    chance_p = tmp_path / "c.parquet"
    chance.to_parquet(chance_p, index=False)
    fcfg = {
        "width_mm": 170.0,
        "height_mm": 90.0,
        "min_font_pt": 7.0,
        "fonts": {"base": 7.0, "label": 7.2, "value": 7.2, "subhead": 7.6, "title": 8.5},
    }
    panel = {
        "id": "c",
        "type": "score",
        "title": "c   Scores",
        "box": [0.16, 0.98, 0.88, 0.18],
        "title_left": 0.03,
        "header_ratio": 0.088,
        "scopes": [["EC_baseline", "Eyes closed"]],
        "rows": [{"label": "Group 1", "cohort": "c1", "target": "t1", "color": "all"}],
    }
    paths = {
        "chance_summary": str(chance_p),
        "labels": str(_CFG / "reports/decoding_labels.yaml"),
        "style": str(_CFG / "reports/decoding_style.yaml"),
    }
    cfg = {
        "paths": paths,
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

    resolved_cfg = _resolve_figure_config(cfg, paths, tmp_path / "out", _CFG, False)
    tables = load_figure_tables(resolved_cfg)
    rpanel = resolved_cfg["panels"][0]
    with pub_style(resolved_cfg["figure"]):
        fig = plt.figure(figsize=(170.0 / MM_PER_INCH, 90.0 / MM_PER_INCH), facecolor=SURFACE)
        _draw_panel(fig, rpanel, tables, {"c": rpanel})
        fig.canvas.draw()
        fonts = [
            float(t.get_fontsize())
            for t in fig.findobj(mtext.Text)
            if t.get_visible() and t.get_text().strip()
        ]
        plt.close(fig)
    assert fonts and min(fonts) >= 7.0


@pytest.mark.unit
def test_multiclass_null_curves_and_cutoff_accuracy():
    fit_row = {
        **_META,
        "fit": "a1",
        "target": "age_separation",
        "analysis_mode": "flat",
        "unit_name": "all",
    }
    fits = pd.DataFrame([fit_row])
    cols = ("Group", "Group_id", "y_true", "y_proba_0", "y_proba_1", "y_proba_2")
    rows = [
        [f"g{i // 2}", f"c{i}", i % 3, *(0.7 if j == i % 3 else 0.15 for j in range(3))]
        for i in range(18)
    ]
    preds = pd.DataFrame(rows, columns=cols)
    da, _ = build_score_matrix(fits, {("a1", "logreg"): preds}, matched=False)
    assert da.ndim == 3 and da.sizes["class"] == 3
    summ = build_analysis_summaries(fits, {("a1", "logreg"): preds})
    curves = build_null_curves(
        summ, n_points=5, n_shuffles=40, seed=1, grid_min=12.0, grid_max=1000.0
    )
    assert classify_curve_position(
        np.array([18.0]), np.array([0.95]), curve=curves["age_separation"]
    ).tolist() == ["above"]
    ba = summarize_binary_cutoff_accuracy(
        np.array([0, 0, 1, 1]), np.array([0.2, 0.4, 0.6, 0.8]), n_bootstrap=10, seed=0
    )
    assert ba["bal_acc_pct"] == pytest.approx(100.0)
