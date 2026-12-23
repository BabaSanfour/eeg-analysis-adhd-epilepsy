"""Unit tests for public child-level decoding summary contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL
from eeg_adhd_epilepsy.analysis.decoding_summary import (
    build_analysis_summaries,
    build_null_curves,
    build_score_matrix,
    classify_curve_position,
    drop_incomplete_pairs,
    summarize_binary_cutoff_accuracy,
    summarize_chance,
)
from eeg_adhd_epilepsy.analysis.decoding_summary import (
    main as summary_cli_main,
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
def test_per_analysis_whole_pair_mask_coverage_and_best_row_counts():
    labels = np.array([1, 0, 1, 1, 0, 0, 0, 1, 0], dtype=np.int8)
    pairs = np.array([1, 1, 2, 3, 3, 4, 4, 5, 5], dtype=np.int64)
    row0 = [0.6, 0.5, 0.8, 0.4, 0.7, 0.3, 0.4, 0.5, 0.6]
    row1 = [0.9, 0.1, 0.5, 0.2, np.nan, 0.1, 0.2, 0.6, 0.8]
    row_low = [0.95, 0.05, 0.9, 0.95, 0.05, 0.1, 0.1, 0.95, 0.05]
    coords = {"y": ("child", labels), MATCH_PAIR_COL: ("child", pairs)}
    scores = xr.DataArray(
        np.array([row0, row1, row_low]), dims=("analysis", "child"), coords=coords
    )

    masked = drop_incomplete_pairs(scores.isel(analysis=[0, 1]), require_balanced_labels=True)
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
            {
                **_META,
                "matched": True,
                "analysis_mode": "sensor",
                "unit_name": "Cz",
                "coverage_frac": 0.7,
            },
        ]
    )
    scores_c = scores.assign_coords(child_id=("child", np.arange(len(labels), dtype=np.int64)))
    summary = summarize_chance(
        {"EC_baseline": (scores_c, meta)},
        required_scopes=("EC_baseline",),
        coverage_fraction=0.8,
        n_shuffles=50,
        ba_n_bootstrap=5,
        seed=0,
        max_dropped_rows=0,
        max_dropped_pairs=None,
        require_balanced_labels=True,
    )
    assert (summary["n_analyses_total"], summary["n_analyses_kept"]) == (3, 2)
    assert summary["highest_auc"] == pytest.approx(0.75)
    assert (summary["n_pos_best"], summary["n_neg_best"], summary["n_children_best"]) == (2, 2, 4)


@pytest.mark.unit
def test_chance_band_p_value_and_above_band_equivalence():
    rng, n_pairs = np.random.default_rng(12), 25
    labels = np.tile([0, 1], n_pairs).astype(np.int8)
    coords = {
        "y": ("child", labels),
        "child_id": ("child", np.arange(2 * n_pairs, dtype=np.int64)),
        MATCH_PAIR_COL: ("child", np.repeat(np.arange(n_pairs), 2)),
    }
    m0 = {
        **_META,
        "matched": True,
        "analysis_mode": "flat",
        "unit_name": "all",
        "coverage_frac": 1.0,
    }
    kw = dict(
        required_scopes=("EC_baseline",),
        coverage_fraction=0.8,
        n_shuffles=1000,
        ba_n_bootstrap=0,
        max_dropped_rows=0,
        max_dropped_pairs=None,
        require_balanced_labels=True,
    )

    arr_sig = rng.normal(0.0, 1.0, size=(5, 2 * n_pairs))
    arr_sig[0] = labels * 2.5 + rng.normal(0.0, 0.4, size=2 * n_pairs)
    da_sig = xr.DataArray(arr_sig, dims=("analysis", "child"), coords=coords)
    res_sig = summarize_chance({"EC_baseline": (da_sig, pd.DataFrame([m0] * 5))}, seed=7, **kw)
    assert res_sig["above_chance"] is True and res_sig["p_highest"] <= 0.05

    base = np.repeat(np.linspace(0.0, 1.0, n_pairs), 2)
    arr_null = np.tile(base, (3, 1)) + rng.normal(0.0, 0.05, size=(3, 2 * n_pairs))
    da_null = xr.DataArray(arr_null, dims=("analysis", "child"), coords=coords)
    res_null = summarize_chance({"EC_baseline": (da_null, pd.DataFrame([m0] * 3))}, seed=9, **kw)
    assert res_null["above_chance"] is False and res_null["p_highest"] > 0.05


@pytest.mark.unit
def test_multiclass_null_curves_and_cutoff():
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


@pytest.mark.unit
def test_multi_variant_matched_re_pairing():
    """Two cleaning versions matched separately must drop 0 children and keep exact row balance."""
    n_p = 10
    pos = [f"P{i}" for i in range(n_p)]
    neg_v1 = [f"C{i}" for i in range(n_p)]
    neg_v2 = ["C_alt", "C2", "C1", *[f"C{i}" for i in range(3, n_p)]]
    scores_pos_v1, scores_neg_v1 = np.linspace(0.65, 0.95, n_p), np.linspace(0.10, 0.40, n_p)
    scores_pos_v2, scores_neg_v2 = np.linspace(0.70, 0.98, n_p), np.linspace(0.05, 0.35, n_p)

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
    f0 = {**_META, "matched": True, "analysis_mode": "flat", "unit_name": "all"}
    fits = pd.DataFrame(
        [f0 | dict(fit="f_v1", variant="base"), f0 | dict(fit="f_v2", variant="baserejected")]
    )
    da, meta = build_score_matrix(fits, preds, matched=True, within_child_targets=())
    assert da.shape == (2, 21) and da.coords[MATCH_PAIR_COL].ndim == 2
    summary = summarize_chance(
        {"EC_baseline": (da, meta)},
        required_scopes=("EC_baseline",),
        coverage_fraction=0.80,
        n_shuffles=200,
        ba_n_bootstrap=20,
        seed=3,
        max_dropped_rows=0,
        max_dropped_pairs=0,
        require_balanced_labels=True,
    )
    assert (summary["n_pos_best"], summary["n_neg_best"], summary["n_children_best"]) == (
        10,
        10,
        20,
    )
    assert summary["max_incomplete_pairs_per_row"] == 0
    assert summary["highest_auc"] == pytest.approx(1.0)
    assert summary["above_chance"] is True and summary["bal_acc_pct"] == pytest.approx(100.0)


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
    da_s, meta_s = build_score_matrix(
        pd.DataFrame([f0 | dict(fit="fs", target="sex_separation")]),
        {("fs", "logreg"): pd.DataFrame(rows_s, columns=p_cols)},
        matched=True,
        within_child_targets=("condition_separation",),
    )
    assert da_s.ndim == 2
    res_s = summarize_chance(
        {"EC_baseline": (da_s, meta_s)},
        required_scopes=("EC_baseline",),
        coverage_fraction=0.8,
        n_shuffles=100,
        ba_n_bootstrap=0,
        seed=1,
        max_dropped_rows=0,
        max_dropped_pairs=0,
        require_balanced_labels=False,
    )
    assert res_s["above_chance"]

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
    da_c, meta_c = build_score_matrix(
        fc, pc, matched=False, within_child_targets=("condition_separation",)
    )
    res_c = summarize_chance(
        {"pooled": (da_c, meta_c)},
        required_scopes=("pooled",),
        coverage_fraction=0.8,
        n_shuffles=100,
        ba_n_bootstrap=0,
        seed=1,
        max_dropped_rows=0,
        max_dropped_pairs=1,
        require_balanced_labels=True,
    )
    assert res_c["n_children_best"] == 20 and res_c["above_chance"]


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
    preds = []
    for sc in scopes:
        for p in range(6):
            if sc == "EO_baseline":
                vals = ((0, "n", 0.9, 0.1), (1, "p", 0.1, 0.9))
            else:
                # Weak separation in EC/pooled so EO_baseline wins cross-scope
                vals = (
                    (0, "n", 0.4 if p < 2 else 0.7, 0.6 if p < 2 else 0.3),
                    (1, "p", 0.6 if p < 2 else 0.3, 0.4 if p < 2 else 0.7),
                )
            for y, tag, p0, p1 in vals:
                preds.append([f"f_{sc}", "logreg", f"g{p}", f"{tag}{p}", y, p0, p1])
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
    assert df_cr["best_scope"].iat[0] == "EO_baseline"
