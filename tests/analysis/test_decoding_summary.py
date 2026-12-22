"""Unit tests for public child-level decoding summary and figure-rendering contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL
from eeg_adhd_epilepsy.analysis.decoding_summary import (
    build_analysis_summaries,
    build_cohort_counts,
    build_null_curves,
    build_score_matrix,
    chance_band_for_highest_auc,
    classify_curve_position,
    drop_incomplete_pairs,
    highest_score_over_analyses,
    summarize_binary_cutoff_accuracy,
    summarize_cross_scope_chance,
    summarize_score_matrix,
)
from eeg_adhd_epilepsy.analysis.decoding_summary import (
    main as summary_cli_main,
)
from eeg_adhd_epilepsy.reports.decoding_figure import main as figure_cli_main
from eeg_adhd_epilepsy.viz.decoding_style import resolve_font_sizes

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
    pairs = np.array([1, 1, 2, 3, 3, 4, 4, 5, 5], dtype=np.int64)
    row0 = [0.6, 0.5, 0.8, 0.4, 0.7, 0.3, 0.4, 0.5, 0.6]
    row1 = [0.9, 0.1, 0.5, 0.2, np.nan, 0.1, 0.2, 0.8, 0.2]
    coords = {"y": ("child", labels), MATCH_PAIR_COL: ("child", pairs)}
    scores = xr.DataArray(np.array([row0, row1]), dims=("analysis", "child"), coords=coords)

    masked = drop_incomplete_pairs(scores)
    assert masked.shape == (2, 6)
    assert masked.coords[MATCH_PAIR_COL].values.tolist() == [1, 1, 3, 3, 5, 5]
    assert np.all(np.isfinite(masked.values[0])) and np.all(np.isnan(masked.values[1, 2:4]))

    meta = pd.DataFrame(
        [
            {
                **_META,
                "matched": True,
                "analysis_mode": "flat",
                "unit_name": "all",
                "coverage_frac": 1.0,
            },
            {
                **_META,
                "matched": True,
                "analysis_mode": "sensor",
                "unit_name": "Fz",
                "coverage_frac": 0.9,
            },
        ]
    )
    npz_p = tmp_path / "m.npz"
    meta.to_parquet(tmp_path / "m_meta.parquet", index=False)
    np.savez_compressed(
        npz_p,
        S=scores.to_numpy(),
        y=labels,
        child_id=np.arange(len(labels), dtype=np.int64),
        **{MATCH_PAIR_COL: pairs},
    )
    task = {"npz_path": npz_p, "n_shuffles": 50, "ba_n_bootstrap": 5, "coverage_fraction": 0.8}
    task |= {
        "max_dropped_rows": 0,
        "max_dropped_pairs": None,
        "require_balanced_labels": True,
        "seed": 0,
    }
    task["search_variant"] = "all"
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
        xr.DataArray(arr_sig, dims=("analysis", "child"), coords=coords),
        matched=True,
        n_shuffles=1000,
        seed=7,
    )
    k_sig = int(np.sum(res_sig["null_highest"] >= res_sig["highest_auc"]))
    assert res_sig["p_value"] == pytest.approx((k_sig + 1) / 1001.0)
    assert res_sig["above_chance"] is True and res_sig["p_value"] <= 0.05

    base = np.repeat(np.linspace(0.0, 1.0, n_pairs), 2)
    arr_null = np.tile(base, (3, 1)) + rng.normal(0.0, 0.05, size=(3, 2 * n_pairs))
    res_null = chance_band_for_highest_auc(
        xr.DataArray(arr_null, dims=("analysis", "child"), coords=coords),
        matched=True,
        n_shuffles=1000,
        seed=9,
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
    kw = dict(cohort="c1", target="t1", matched=True, scope="EC_baseline", kind="descriptors")
    res = highest_score_over_analyses(df, **kw, max_dropped_rows=1)
    assert res is not None and (res["n_total"], res["n_kept"], res["n_children_best"]) == (4, 2, 80)
    assert res["highest_auc"] == pytest.approx(0.72)


@pytest.mark.unit
def test_multiclass_null_curves_cutoff_and_med_guards():
    fits = pd.DataFrame([{**_META, "fit": "a1", "target": "age_separation", "unit_name": "all"}])
    fits["analysis_mode"] = "flat"
    cols = "Group Group_id y_true y_proba_0 y_proba_1 y_proba_2".split()
    ps = [[0.7 if j == i % 3 else 0.15 for j in range(3)] for i in range(18)]
    preds = pd.DataFrame([[f"g{i // 2}", f"c{i}", i % 3, *ps[i]] for i in range(18)], columns=cols)
    da_mc, _ = build_score_matrix(
        fits, {("a1", "logreg"): preds}, matched=False, within_child_targets=()
    )
    assert da_mc.ndim == 3 and da_mc.sizes["class"] == 3
    nc_kw = dict(n_points=5, n_shuffles=40, seed=1, grid_min=12.0, grid_max=1000.0)
    curves = build_null_curves(build_analysis_summaries(fits, {("a1", "logreg"): preds}), **nc_kw)
    assert classify_curve_position([18.0], [0.95], curve=curves["age_separation"])[0] == "above"
    ba = summarize_binary_cutoff_accuracy([0, 0, 1, 1], [0.2, 0.4, 0.6, 0.8], n_bootstrap=10)
    assert ba["bal_acc_pct"] == pytest.approx(100.0)
    bad = dict(patient_group_id="1", adhd=1, epilepsy=0, autism=0, asm_resistant=0, sex="F")
    bad |= dict(age_group="9-12", psychostimulant=1, psychostimulant_category="no psychostimulant")
    p_bad = pd.DataFrame([bad])
    with pytest.raises(ValueError, match="no psychostimulant"):
        build_cohort_counts(p_bad, raw_total=1, analysed_ids=["1"], cohort_ids=["1"])
    p_na = p_bad.assign(adhd_med=[np.nan])
    with pytest.raises(ValueError, match="adhd_med"):
        build_cohort_counts(p_na, raw_total=1, analysed_ids=["1"], cohort_ids=["1"])


@pytest.mark.unit
def test_cli_smoke_render_four_row_score_panel(tmp_path, request):
    assert resolve_font_sizes({"min_font_pt": 7.0, "fonts": {"base": 6.0}})["base"] == 7.0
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
        n_children_best=lambda d: d["n_pos_best"] + d["n_neg_best"],
        search_variant="all",
        counts_label=lambda d: d["n_pos_best"].astype(str) + "/" + d["n_neg_best"].astype(str),
    )
    chance_p = tmp_path / "c.parquet"
    chance.to_parquet(chance_p, index=False)
    rows = [
        {"label": "Group 1", "cohort": "c1", "target": "t1", "color": "all", "group_key": ""},
        {"label": "Group 2", "cohort": "c2", "target": "t1", "color": "no_autism", "group_key": ""},
    ]
    cfg_dir = request.config.rootpath / "configs/reports"
    base_panel = yaml.safe_load((cfg_dir / "decoding_cohort_figure.yaml").read_text())["panels"][2]
    panel = base_panel | {
        "id": "c",
        "title": "c   Scores",
        "box": [0.14, 0.98, 0.88, 0.16],
        "title_left": 0.03,
        "color_dot_by_sig": True,
        "scopes": ["EC_baseline"],
        "rows": rows,
    }
    lbl_p = str(cfg_dir / "decoding_labels.yaml")
    out = {
        "output_dir": str(tmp_path / "out"),
        "figure_stem": "smoke",
        "numbers_csv": None,
        "max_dropped_rows": 0,
    }
    fig_cfg = {
        "width_mm": 183.0,
        "height_mm": 90.0,
        "pdf_dpi": 400,
        "png_dpi": 300,
        "bottom_legend": None,
        "cloud_legend": None,
    }
    cfg = {
        "paths": {"chance_summary": [str(chance_p)], "labels": lbl_p},
        "figure": fig_cfg | {"min_font_pt": None, "fonts": {}},
        "outputs": {**out, "numbers_format": "standard", "reference_clouds": []},
        "panels": [panel],
    }
    cfg_p = tmp_path / "smoke.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    pdf_p, png_p, csv_p = figure_cli_main(["--config", str(cfg_p)])
    assert pdf_p.is_file() and png_p.is_file()
    out_df = pd.read_csv(csv_p)
    assert len(out_df) == 6 and set(out_df["panel"]) == {"c"}


@pytest.mark.unit
def test_cross_scope_chance_and_guards(request):
    s_cfg = yaml.safe_load(
        (request.config.rootpath / "configs/analyses/decoding/summary.yaml").read_text()
    )
    scopes = ("EC_baseline", "EO_baseline", "pooled")
    cov = float(s_cfg["coverage_fraction"])
    rng, n_p = np.random.default_rng(42), 18
    y = np.tile([0, 1], n_p).astype(np.int8)
    coords = {"y": ("child", y), MATCH_PAIR_COL: ("child", np.repeat(np.arange(n_p), 2))}
    m_row = {**_META, "analysis_mode": "flat", "unit_name": "all", "coverage_frac": 1.0}
    meta = pd.DataFrame([m_row])
    mats = {}
    for sc, b in (("EC_baseline", 0.0), ("EO_baseline", 2.2), ("pooled", 0.1)):
        s = (y * b + rng.normal(0.0, 0.5, size=2 * n_p))[None, :]
        mats[sc] = (
            xr.DataArray(s, dims=("analysis", "child"), coords=coords),
            meta.assign(scope=sc, matched=True),
        )
    kw = dict(
        required_scopes=scopes,
        coverage_fraction=cov,
        ba_n_bootstrap=5,
        seed=5,
        max_dropped_rows=int(s_cfg["max_dropped_rows"]),
        max_dropped_pairs=s_cfg["max_dropped_pairs"],
        require_balanced_labels=True,
    )
    res = summarize_cross_scope_chance(mats, n_shuffles=200, **kw)
    assert res["best_scope"] == "EO_baseline" and res["above_chance"] and res["p_highest"] <= 0.05
    assert res["n_pos_best"] == res["n_neg_best"] == n_p and np.isfinite(res["bal_acc_pct"])
    cids = ("child", np.arange(2 * n_p))
    unm = {
        sc: (da.drop_vars(MATCH_PAIR_COL), df.assign(matched=False))
        for sc, (da, df) in mats.items()
    }
    unm_c = {sc: (da.assign_coords(child_id=cids), df) for sc, (da, df) in unm.items()}
    assert not summarize_cross_scope_chance(unm_c, n_shuffles=80, **kw)["matched"]
    with pytest.raises(KeyError):
        summarize_cross_scope_chance(unm, n_shuffles=10, **kw)
    with pytest.raises(KeyError):
        summarize_cross_scope_chance({"EC_baseline": mats["EC_baseline"]}, n_shuffles=10, **kw)


@pytest.mark.unit
def test_multi_variant_matched_re_pairing_and_unmatched_nan_class_counts(tmp_path):
    """Two cleaning versions matched separately must drop 0 children and keep exact row balance."""
    # 10 pairs per variant: P0 switches partner (C0->C_alt); P1/P2 swap partners (C1<->C2).
    n_p = 10
    pos = [f"P{i}" for i in range(n_p)]
    neg_v1 = [f"C{i}" for i in range(n_p)]
    neg_v2 = ["C_alt", "C2", "C1", *[f"C{i}" for i in range(3, n_p)]]
    scores_pos_v1 = np.linspace(0.65, 0.95, n_p)
    scores_neg_v1 = np.linspace(0.10, 0.40, n_p)
    scores_pos_v2 = np.linspace(0.70, 0.98, n_p)
    scores_neg_v2 = np.linspace(0.05, 0.35, n_p)

    def _pred_df(p_ids, n_ids, sp, sn):
        rows = []
        for idx, (pid, nid, s1, s0) in enumerate(zip(p_ids, n_ids, sp, sn, strict=True)):
            rows.append([f"g{idx}", pid, 1, 1.0 - s1, s1])
            rows.append([f"g{idx}", nid, 0, 1.0 - s0, s0])
        return pd.DataFrame(rows, columns=["Group", "Group_id", "y_true", "y_proba_0", "y_proba_1"])

    preds = {
        ("f_v1", "logreg"): _pred_df(pos, neg_v1, scores_pos_v1, scores_neg_v1),
        ("f_v2", "logreg"): _pred_df(pos, neg_v2, scores_pos_v2, scores_neg_v2),
    }
    fits = pd.DataFrame(
        [
            {
                **_META,
                "fit": "f_v1",
                "variant": "base",
                "matched": True,
                "analysis_mode": "flat",
                "unit_name": "all",
            },
            {
                **_META,
                "fit": "f_v2",
                "variant": "baserejected",
                "matched": True,
                "analysis_mode": "flat",
                "unit_name": "all",
            },
        ]
    )
    da, meta = build_score_matrix(fits, preds, matched=True, within_child_targets=())
    assert da.shape == (2, 21) and da.coords[MATCH_PAIR_COL].ndim == 2
    cleaned = drop_incomplete_pairs(da)
    assert cleaned.shape == (2, 21) and cleaned.attrs["max_incomplete_pairs_per_row"] == 0

    npz_p = tmp_path / "mv.npz"
    meta.to_parquet(tmp_path / "mv_meta.parquet", index=False)
    np.savez_compressed(
        npz_p,
        S=da.to_numpy(),
        y=np.asarray(da.coords["y"], np.int8),
        child_id=np.asarray(da.coords["child_id"]),
        **{MATCH_PAIR_COL: np.asarray(da.coords[MATCH_PAIR_COL])},
    )
    task = {
        "npz_path": npz_p,
        "n_shuffles": 200,
        "ba_n_bootstrap": 20,
        "coverage_fraction": 0.80,
        "max_dropped_rows": 0,
        "max_dropped_pairs": 0,
        "require_balanced_labels": True,
        "seed": 3,
        "search_variant": "all",
    }
    summary = summarize_score_matrix(task)
    assert (summary["n_pos_best"], summary["n_neg_best"], summary["n_children_best"]) == (
        10,
        10,
        20,
    )
    assert summary["max_incomplete_pairs_per_row"] == 0
    assert summary["highest_auc"] == pytest.approx(1.0)
    assert summary["above_chance"] is True and summary["bal_acc_pct"] == pytest.approx(100.0)

    # Unmatched matrix with variant-specific NaNs: exact per-row (n_pos, n_neg) preserved.
    df_v2_unm = _pred_df(pos, neg_v1, scores_pos_v2, scores_neg_v2)
    df_v2_unm = df_v2_unm.loc[~df_v2_unm["Group_id"].isin({"C7", "C8", "C9"})].reset_index(
        drop=True
    )
    p_unm = {
        ("f_v1", "logreg"): _pred_df(pos, neg_v1, scores_pos_v1, scores_neg_v1),
        ("f_v2", "logreg"): df_v2_unm,
    }
    da_u, meta_u = build_score_matrix(
        fits.assign(matched=False), p_unm, matched=False, within_child_targets=()
    )
    assert "child_id" in da_u.coords and da_u.shape == (2, 20)
    cs = summarize_cross_scope_chance(
        {"EC_baseline": (da_u, meta_u.assign(scope="EC_baseline"))},
        required_scopes=("EC_baseline",),
        coverage_fraction=0.5,
        n_shuffles=100,
        ba_n_bootstrap=10,
        seed=5,
        max_dropped_rows=0,
        max_dropped_pairs=None,
        require_balanced_labels=True,
    )
    assert cs["highest_auc"] == pytest.approx(1.0) and cs["above_chance"] is True


@pytest.mark.unit
def test_s1_all_nan_proba2_unbalanced_matched_and_within_child():
    """Verify all-NaN y_proba_2, unbalanced matched null, and explicit within-child pairing."""
    f0 = {**_META, "matched": True, "analysis_mode": "flat", "unit_name": "all"}
    p_cols = "Group Group_id y_true y_proba_0 y_proba_1 y_proba_2".split()
    rows_s = [
        [f"p{p}", f"c{p}_{k}", p % 2, 0.15 if p % 2 else 0.85, 0.85 if p % 2 else 0.15, np.nan]
        for p in range(10)
        for k in range(2)
    ]
    da_s, _ = build_score_matrix(
        pd.DataFrame([f0 | dict(fit="fs", target="sex_separation")]),
        {("fs", "logreg"): pd.DataFrame(rows_s, columns=p_cols)},
        matched=True,
        within_child_targets=("condition_separation",),
    )
    assert da_s.ndim == 2
    assert chance_band_for_highest_auc(da_s, matched=False, n_shuffles=100, seed=1)["above_chance"]

    c_cols = "Group Group_id inference_unit y_true y_proba_0 y_proba_1 y_proba_2".split()
    rows_c = [
        [f"p{p}", f"c{p}", f"c{p}_{y}", y, 0.15 if y else 0.85, 0.85 if y else 0.15, np.nan]
        for p in range(10)
        for y in (0, 1)
    ] + [["p_s", "c_s", "c_s_1", 1, 0.2, 0.8, np.nan]]
    fc = pd.DataFrame([f0 | dict(fit="fc", target="condition_separation", scope="pooled")])
    pc = {("fc", "logreg"): pd.DataFrame(rows_c, columns=c_cols)}
    with pytest.raises(ValueError, match="Duplicated child IDs"):
        build_score_matrix(fc, pc, matched=False, within_child_targets=())
    da_c, _ = build_score_matrix(
        fc, pc, matched=False, within_child_targets=("condition_separation",)
    )
    da_c = drop_incomplete_pairs(da_c, require_balanced_labels=True, max_dropped_pairs=1)
    assert da_c.sizes["child"] == 20
    assert chance_band_for_highest_auc(da_c, matched=True, n_shuffles=100, seed=1)["above_chance"]


@pytest.mark.unit
def test_medication_inputs_cli_produces_all_three_parquets(tmp_path, request):
    cfg_root = request.config.rootpath / "configs"
    s_cfg = yaml.safe_load((cfg_root / "analyses/decoding/summary.yaml").read_text())
    s_cfg_p = tmp_path / "summary.yaml"
    s_cfg_p.write_text(yaml.safe_dump(s_cfg | {"n_shuffles": 20, "ba_n_bootstrap": 5}), "utf-8")

    f0 = {**_META, "status": "success", "cohort": "mph_01_all_subjects_total", "matched": True}
    f0 |= {"target": "med_adhd_vs_ctrl", "analysis_mode": "flat", "unit_name": "all"}
    scopes = ("EC_baseline", "EO_baseline", "pooled")
    fits = [f0 | dict(fit=f"f_{sc}", scope=sc) for sc in scopes]
    preds = [
        [f"f_{sc}", "logreg", f"g{p}", f"{tag}{p}", y, p0, p1]
        for sc in scopes
        for p in range(6)
        for y, tag, p0, p1 in ((0, "n", 0.8, 0.2), (1, "p", 0.2, 0.8))
    ]
    fits_p, preds_p, out = tmp_path / "fits.parquet", tmp_path / "preds.parquet", tmp_path / "d"
    pd.DataFrame(fits).to_parquet(fits_p, index=False)
    p_cols = "fit Model Group Group_id y_true y_proba_0 y_proba_1".split()
    pd.DataFrame(preds, columns=p_cols).to_parquet(preds_p, index=False)
    cross_p = summary_cli_main(
        [
            "medication-inputs",
            *("--config", str(s_cfg_p), "--fits-parquet", str(fits_p)),
            *("--predictions-parquet", str(preds_p), "--output-dir", str(out)),
            *("--winners-config", str(cfg_root / "reports/medication_winners_table.yaml")),
            *("--checks-config", str(cfg_root / "reports/medication_checks_figure.yaml")),
        ]
    )
    assert len(pd.read_parquet(out / "medication_analysis_summaries.parquet")) == 3
    assert len(pd.read_parquet(out / "medication_chance_summary.parquet")) == 3
    df_cr = pd.read_parquet(cross_p)
    assert len(df_cr) == 1 and df_cr["scope"].iat[0] == "best"
