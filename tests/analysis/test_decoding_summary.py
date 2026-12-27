"""Unit tests for public child-level decoding summary contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from eeg_adhd_epilepsy.analysis.decoding_summary import (
    build_analysis_summaries,
    build_chance_tables,
    build_histogram_data,
    build_null_curves,
    build_score_matrix,
    load_cell_score_matrix,
    merge_chance_shards,
)
from eeg_adhd_epilepsy.analysis.utils.stats import (
    MATCH_PAIR_COL,
    chance_bounds_auc,
    classify_chance_position,
    drop_incomplete_pairs,
    eval_log_interp_bounds,
    summarize_binary_cutoff_accuracy,
    summarize_chance,
)

_META = dict(
    cohort="c1",
    target="t1",
    scope="EC_baseline",
    kind="descriptors",
    variant="base",
    representation="epoch",
    matched=True,
    analysis_mode="flat",
    unit_name="all",
    selection_mode="baseline",
    reduction_mode="all_dimensions",
    model="logreg",
)
_CHANCE = dict(
    required_scopes=("EC_baseline",),
    coverage_fraction=0.8,
    n_shuffles=100,
    ba_n_bootstrap=0,
    seed=1,
    max_dropped_rows=0,
    max_dropped_pairs=None,
    require_balanced_labels=True,
)


@pytest.mark.unit
def test_per_analysis_whole_pair_mask_coverage_and_best_row_counts():
    labels = np.array([1, 0, 1, 1, 0, 0, 0, 1, 0], dtype=np.int8)
    pairs = np.array([1, 1, 2, 3, 3, 4, 4, 5, 5], dtype=np.int64)
    rows = [
        [0.6, 0.5, 0.8, 0.4, 0.7, 0.3, 0.4, 0.5, 0.6],
        [0.9, 0.1, 0.5, 0.2, np.nan, 0.1, 0.2, 0.6, 0.8],
        [0.95, 0.05, 0.9, 0.95, 0.05, 0.1, 0.1, 0.95, 0.05],
    ]
    coords = {
        "y": ("child", labels),
        "child_id": ("child", np.arange(len(labels), dtype=np.int64)),
        MATCH_PAIR_COL: ("child", pairs),
    }
    scores = xr.DataArray(np.array(rows), dims=("analysis", "child"), coords=coords)
    masked = drop_incomplete_pairs(scores.isel(analysis=[0, 1]), require_balanced_labels=True)
    assert masked.coords[MATCH_PAIR_COL].values.tolist() == [1, 1, 3, 3, 5, 5]
    assert np.all(np.isfinite(masked.values[0])) and np.all(np.isnan(masked.values[1, 2:4]))

    meta = pd.DataFrame(
        [
            _META | {"coverage_frac": 1.0},
            _META | {"analysis_mode": "sensor", "unit_name": "Fz", "coverage_frac": 0.9},
            _META | {"analysis_mode": "sensor", "unit_name": "Cz", "coverage_frac": 0.7},
        ]
    )
    kw = _CHANCE | {"n_shuffles": 50, "ba_n_bootstrap": 5, "seed": 0}
    summary = summarize_chance({"EC_baseline": (scores, meta)}, **kw)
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
    m0, kw = _META | {"coverage_frac": 1.0}, _CHANCE | {"n_shuffles": 1000}
    arr_sig = rng.normal(0.0, 1.0, size=(5, 2 * n_pairs))
    arr_sig[0] = labels * 2.5 + rng.normal(0.0, 0.4, size=2 * n_pairs)
    da_sig = xr.DataArray(arr_sig, dims=("analysis", "child"), coords=coords)
    res_sig = summarize_chance(
        {"EC_baseline": (da_sig, pd.DataFrame([m0] * 5))}, **(kw | {"seed": 7})
    )
    assert res_sig["above_chance"] is True and res_sig["p_highest"] <= 0.05
    base = np.repeat(np.linspace(0.0, 1.0, n_pairs), 2)
    arr_null = np.tile(base, (3, 1)) + rng.normal(0.0, 0.05, size=(3, 2 * n_pairs))
    da_null = xr.DataArray(arr_null, dims=("analysis", "child"), coords=coords)
    res_null = summarize_chance(
        {"EC_baseline": (da_null, pd.DataFrame([m0] * 3))}, **(kw | {"seed": 9})
    )
    assert res_null["above_chance"] is False and res_null["p_highest"] > 0.05


@pytest.mark.unit
def test_multiclass_null_curves_and_cutoff():
    fits = pd.DataFrame([_META | {"fit": "a1", "target": "age_separation", "matched": False}])
    cols = "Group Group_id y_true y_proba_0 y_proba_1 y_proba_2".split()
    ps = [[0.7 if j == i % 3 else 0.15 for j in range(3)] for i in range(18)]
    preds = pd.DataFrame([[f"g{i // 2}", f"c{i}", i % 3, *ps[i]] for i in range(18)], columns=cols)
    nc_kw = dict(n_points=5, n_shuffles=40, seed=1, grid_min=12.0, grid_max=1000.0)
    c = build_null_curves(build_analysis_summaries(fits, {("a1", "logreg"): preds}), **nc_kw)[
        "age_separation"
    ]
    b = eval_log_interp_bounds([18.0], c["grid_n"], c["grid_lo"], c["grid_hi"])
    assert classify_chance_position([0.95], *b)[0] == "above"
    assert chance_bounds_auc(415, 59)[1] == pytest.approx(0.5788, abs=1e-4)
    ba = summarize_binary_cutoff_accuracy([0, 0, 1, 1], [0.2, 0.4, 0.6, 0.8], n_bootstrap=10)
    assert ba["bal_acc_pct"] == pytest.approx(100.0)


@pytest.mark.unit
def test_multi_variant_matched_re_pairing():
    """Two cleaning versions matched separately (with a label-flipping child) drop 0 pairs."""
    cols = "Group Group_id inference_unit y_true y_proba_0 y_proba_1".split()

    def _df(pos_ids, neg_ids, p_hi):
        rows = []
        for i, (p, n) in enumerate(zip(pos_ids, neg_ids, strict=True)):
            rows += [[f"g{i}", p, f"{p}_1", 1, 1 - p_hi, p_hi], [f"g{i}", n, f"{n}_0", 0, 0.8, 0.2]]
        return pd.DataFrame(rows, columns=cols)

    pos_v1, neg_v1 = [f"P{i}" for i in range(6)], [f"C{i}" for i in range(6)]
    pos_v2, neg_v2 = ["C0", *pos_v1[1:]], ["C_alt", "C2", "C1", "C3", "C4", "C5"]
    preds = {
        ("f_v1", "logreg"): _df(pos_v1, neg_v1, 0.85),
        ("f_v2", "logreg"): _df(pos_v2, neg_v2, 0.90),
    }
    fits = pd.DataFrame(
        [_META | {"fit": "f_v1"}, _META | {"fit": "f_v2", "variant": "baserejected"}]
    )
    da, meta = build_score_matrix(fits, preds, matched=True, within_child_targets=())
    kw = _CHANCE | {"n_shuffles": 200, "ba_n_bootstrap": 20, "seed": 3, "max_dropped_pairs": 0}
    summary = summarize_chance({"EC_baseline": (da, meta)}, **kw)
    assert (summary["n_pos_best"], summary["n_neg_best"], summary["n_children_best"]) == (6, 6, 12)
    assert summary["max_incomplete_pairs_per_row"] == 0
    assert summary["highest_auc"] == pytest.approx(1.0) and summary["above_chance"] is True
    assert summary["bal_acc_pct"] == pytest.approx(100.0)


@pytest.mark.unit
def test_s1_all_nan_proba2_unbalanced_matched_and_within_child():
    """Verify all-NaN y_proba_2, unbalanced matched null, and explicit within-child pairing."""
    p_cols = "Group Group_id y_true y_proba_0 y_proba_1 y_proba_2".split()
    rows_s = [
        [f"p{p}", f"c{p}_{k}", p % 2, 0.15 if p % 2 else 0.85, 0.85 if p % 2 else 0.15, np.nan]
        for p in range(10)
        for k in range(2)
    ]
    da_s, meta_s = build_score_matrix(
        pd.DataFrame([_META | {"fit": "fs", "target": "sex_separation"}]),
        {("fs", "logreg"): pd.DataFrame(rows_s, columns=p_cols)},
        matched=True,
        within_child_targets=("condition_separation",),
    )
    kw_s = _CHANCE | {"max_dropped_pairs": 0, "require_balanced_labels": False}
    assert summarize_chance({"EC_baseline": (da_s, meta_s)}, **kw_s)["above_chance"]

    c_cols = "Group Group_id inference_unit y_true y_proba_0 y_proba_1 y_proba_2".split()
    rows_c = [
        [f"p{p}", f"c{p}", f"c{p}_{y}", y, 0.15 if y else 0.85, 0.85 if y else 0.15, np.nan]
        for p in range(10)
        for y in (0, 1)
    ] + [["p_s", "c_s", "c_s_1", 1, 0.2, 0.8, np.nan]]
    da_c, meta_c = build_score_matrix(
        pd.DataFrame([_META | {"fit": "fc", "target": "condition_separation", "scope": "pooled"}]),
        {("fc", "logreg"): pd.DataFrame(rows_c, columns=c_cols)},
        matched=False,
        within_child_targets=("condition_separation",),
    )
    res_c = summarize_chance(
        {"pooled": (da_c, meta_c)},
        **(_CHANCE | {"required_scopes": ("pooled",), "max_dropped_pairs": 1}),
    )
    assert res_c["n_children_best"] == 20 and res_c["above_chance"]


@pytest.mark.unit
def test_chance_tables_sharded_merge_and_histogram(tmp_path, request):
    cfg_f = request.config.rootpath / "configs/analyses/decoding/summary.yaml"
    cfg = yaml.safe_load(cfg_f.read_text()) | {"n_shuffles": 20, "ba_n_bootstrap": 5}
    pdir, fits = tmp_path / "predictions", []
    pdir.mkdir()
    cols = "fit Model Group Group_id inference_unit y_true y_proba_0 y_proba_1".split()
    f0 = _META | {"status": "success", "target": "med_adhd_vs_ctrl"}
    for coh in ("mph_01_all_subjects_total", "mph_05_extra_total"):
        for sc in ("EC_baseline", "EO_baseline", "pooled"):
            fk, rows = f"base__matched__{coh}__run__f_{sc}", []
            fits.append(f0 | {"cohort": coh, "fit": fk, "scope": sc})
            for p in range(6):
                a, b = (0.9, 0.1) if (sc == "EO_baseline" or p >= 2) else (0.4, 0.6)
                rows.append([fk, "logreg", f"g{p}", f"n{p}", f"n{p}", 0, a, b])
                rows.append([fk, "logreg", f"g{p}", f"p{p}", f"p{p}", 1, b, a])
            fn = f"{coh}__med_adhd_vs_ctrl__matched__{sc}__descriptors.parquet"
            pd.DataFrame(rows, columns=cols).to_parquet(pdir / fn, index=False)
    fits_df, fits_p = pd.DataFrame(fits), tmp_path / "fits.parquet"
    fits_df.to_parquet(fits_p, index=False)
    s1, m1, s2, m2 = tmp_path / "s1", tmp_path / "m1", tmp_path / "s2", tmp_path / "m2"
    kw = dict(fits_parquet=fits_p, predictions_dir=pdir, summary_cfg=cfg)
    build_chance_tables(output_dir=s1, **kw)
    o1 = merge_chance_shards(shards_dir=s1, output_dir=m1, summary_cfg=cfg, n_shards=1)
    for sh in (0, 1):
        build_chance_tables(output_dir=s2, shard_idx=sh, n_shards=2, **kw)
    o2 = merge_chance_shards(shards_dir=s2, output_dir=m2, summary_cfg=cfg, n_shards=2)
    for s in ("analysis_summaries", "chance_summary", "cross_scope_chance"):
        pd.testing.assert_frame_equal(pd.read_parquet(o2[s]), pd.read_parquet(o1[s]))
    cr = pd.read_parquet(o2["cross_scope_chance"]).iloc[0]
    assert cr["best_scope"] == "EO_baseline"
    assert (cr["n_analyses_best_scope"], cr["n_analyses_kept_total"]) == (1, 3)
    ch = pd.read_parquet(o2["chance_summary"])
    decoy = ch.loc[ch["scope"] == "EC_baseline"].assign(search_variant="base", highest_auc=1.1)
    spec = {"group_key": "mph", "cohort": "mph_01_all_subjects_total", "target": "med_adhd_vs_ctrl"}
    key = (spec["cohort"], spec["target"], True, "EO_baseline")
    cells = {
        key: load_cell_score_matrix(
            fits_df,
            pdir,
            cohort=key[0],
            target=key[1],
            matched=key[2],
            scope=key[3],
            kind="descriptors",
        )
    }
    h = build_histogram_data(pd.concat([ch, decoy]), [spec], cells)["mph"]
    assert h["scope"] == "EO_baseline" and h["auc"] == pytest.approx(1.0)
