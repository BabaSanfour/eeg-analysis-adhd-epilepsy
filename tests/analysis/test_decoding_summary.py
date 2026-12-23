"""Unit tests for public child-level decoding summary contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
from coco_pipe.descriptors import save_descriptor_table

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL
from eeg_adhd_epilepsy.analysis.decoding_summary import (
    build_analysis_summaries,
    build_histogram_data,
    build_null_curves,
    build_score_matrix,
    classify_curve_position,
    count_qc_descriptor_features,
    drop_incomplete_pairs,
    load_cell_predictions,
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
    assert summary["scopes_searched"] == "EC_baseline"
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
def test_chance_tables_sharded_merge_and_missing_shard(tmp_path, request):
    cfg_root = request.config.rootpath / "configs"
    s_cfg = yaml.safe_load((cfg_root / "analyses/decoding/summary.yaml").read_text()) | {
        "query": "status == 'success' and cohort.str.match('^mph_')",
        "cross_scope_cohorts": ["mph_01_all_subjects_total"],
        "n_shuffles": 20,
        "ba_n_bootstrap": 5,
    }
    s_cfg_p = tmp_path / "summary.yaml"
    s_cfg_p.write_text(yaml.safe_dump(s_cfg), "utf-8")

    scopes, preds_dir, fits = ("EC_baseline", "EO_baseline", "pooled"), tmp_path / "predictions", []
    preds_dir.mkdir()
    p_cols = "fit Model Group Group_id inference_unit y_true y_proba_0 y_proba_1".split()
    for coh in ("mph_01_all_subjects_total", "mph_05_extra_total"):
        f0 = _META | dict(status="success", cohort=coh, matched=True, target="med_adhd_vs_ctrl")
        f0 |= dict(analysis_mode="flat", unit_name="all")
        for sc in scopes:
            fk = f"base__matched__{coh}__run__f_{sc}"
            fits.append(f0 | {"fit": fk, "scope": sc})
            rows = [
                [fk, "logreg", f"g{p}", f"{t}{p}", f"{t}{p}", y, p0, p1]
                for p in range(6)
                for hi in (sc == "EO_baseline" or p >= 2,)
                for y, t, p0, p1 in (
                    (0, "n", 0.9 if hi else 0.4, 0.1 if hi else 0.6),
                    (1, "p", 0.1 if hi else 0.6, 0.9 if hi else 0.4),
                )
            ]
            pd.DataFrame(rows, columns=p_cols).to_parquet(
                preds_dir / f"{coh}__med_adhd_vs_ctrl__matched__{sc}__descriptors.parquet",
                index=False,
            )
    fits_p, shards, out = tmp_path / "fits.parquet", tmp_path / "shards", tmp_path / "merged"
    pd.DataFrame(fits).to_parquet(fits_p, index=False)
    for sh in (0, 1):
        summary_cli_main(
            [
                "chance-tables",
                *("--config", str(s_cfg_p), "--fits-parquet", str(fits_p)),
                *("--predictions-dir", str(preds_dir), "--output-dir", str(shards)),
                *("--shard-idx", str(sh), "--n-shards", "2"),
            ]
        )
    pd.DataFrame([{"cohort": "stale"}]).to_parquet(shards / "analysis_summaries_shard_9.parquet")
    merge_argv = [
        "merge",
        *("--config", str(s_cfg_p), "--shards-dir", str(shards)),
        *("--output-dir", str(out), "--n-shards", "2"),
    ]
    df_cr = pd.read_parquet(summary_cli_main(merge_argv))
    assert len(pd.read_parquet(out / "analysis_summaries.parquet")) == 6
    assert len(pd.read_parquet(out / "chance_summary.parquet")) == 3
    assert len(df_cr) == 1 and df_cr["best_scope"].iat[0] == "EO_baseline"
    assert df_cr["scopes_searched"].iat[0] == "EC_baseline,EO_baseline,pooled"
    assert (df_cr["n_analyses_best_scope"].iat[0], df_cr["n_analyses_kept_total"].iat[0]) == (1, 3)

    (shards / "chance_summary_shard_1.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        summary_cli_main(merge_argv)
    cell = dict(cohort="missing", target="med_adhd_vs_ctrl", matched=True, scope="EC_baseline")
    with pytest.raises(FileNotFoundError):
        load_cell_predictions(preds_dir, kind="descriptors", **cell)


@pytest.mark.unit
def test_build_histogram_data_uses_search_variant_all():
    y, cid = np.array([0, 1, 0, 1, 0, 1], np.int8), np.arange(6, dtype=np.int64)
    scores = xr.DataArray(
        np.array([[0.2, 0.8, 0.3, 0.7, 0.4, 0.9]]),
        dims=("analysis", "child"),
        coords={"y": ("child", y), "child_id": ("child", cid)},
    )
    meta = pd.DataFrame([_META | {"matched": False, "analysis_mode": "flat", "unit_name": "all"}])
    key = "base|epoch|flat|all|baseline|all_dimensions|logreg"
    row = _META | {"matched": False, "above_chance": True, "best_analysis": key}
    chance = pd.DataFrame(
        [
            row | {"search_variant": "base", "highest_auc": 0.99},
            row | {"search_variant": "all", "highest_auc": 0.80},
        ]
    )
    out = build_histogram_data(
        {("c1", "t1", False, "EC_baseline"): (scores, meta)},
        chance,
        [{"group_key": "g1", "cohort": "c1", "target": "t1"}],
    )
    assert out["g1"]["auc"] == pytest.approx(1.0) and out["g1"]["scope"] == "EC_baseline"


@pytest.mark.unit
def test_count_qc_descriptor_features_prunes_high_missingness(tmp_path, request):
    cls_cfg = yaml.safe_load(
        (request.config.rootpath / "configs/analyses/decoding/classical.yaml").read_text()
    )
    fcols = ["band_abs_alpha_ch-Fz", "band_abs_beta_ch-Fz", "band_abs_theta_ch-Fz"]
    x = np.linspace(1.0, 2.0, 10)
    cols = dict(subject=[f"sub-{i:04d}" for i in range(10)], session="01", condition="EC_baseline")
    cols |= {"location_statistic": "mean", fcols[0]: x, fcols[1]: x + 1.0}
    cols[fcols[2]] = [np.nan, np.nan, np.nan, *x[:7]]
    fp = tmp_path / "rec.parquet"
    save_descriptor_table(pd.DataFrame(cols), fp, feature_columns=fcols)
    assert count_qc_descriptor_features(fp, classical_config=cls_cfg) == 2
