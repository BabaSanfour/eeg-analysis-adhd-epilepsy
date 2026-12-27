"""Tests for split-half child disjointness, SFS-10 pick rates, and shared matched swaps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eeg_adhd_epilepsy.analysis import attribution_summary as asum
from eeg_adhd_epilepsy.analysis.utils import stats
from eeg_adhd_epilepsy.io.decoding import load_sfs10_fold_selections
from eeg_adhd_epilepsy.utils.constants import MATCH_PAIR_COL
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/analyses/decoding/attribution.yaml"
_BASE = {"cohort": "c1", "target": "t1", "kind": "descriptors", "matched": True, "variant": "base"}


def _meta(scope: str, **cols) -> pd.DataFrame:
    return pd.DataFrame({**_BASE, "scope": scope, **cols})


def _matrix(scope: str, scores: list[np.ndarray], pairs: np.ndarray):
    meta = _meta(
        scope,
        unit_name=("rel_beta", "abs_beta", "kurtosis"),
        coverage_frac=1.0,
        analysis_mode="descriptor",
    )
    y = np.tile([0, 1], len(pairs) // 2).astype(np.int8)
    coords = {
        "y": ("child", y),
        "child_id": ("child", np.arange(len(pairs))),
        MATCH_PAIR_COL: ("child", pairs),
    }
    return xr.DataArray(np.vstack(scores).astype(float), coords, ("analysis", "child")), meta


@pytest.mark.unit
def test_shared_swaps_and_split_half_disjointness(monkeypatch):
    pairs, rng = np.repeat(np.arange(1, 7), 2), np.random.default_rng(7)
    scores = [np.tile([b, 1.0 - b], 6) + rng.normal(0.0, 0.35, 12) for b in (0.2, 0.3, 0.4)]
    config = load_yaml_config(_CONFIG_PATH)
    config["scopes"], config["chance"]["n_shuffles"] = ["EC_baseline", "EO_baseline"], 10
    config["split_half"] = {"n_splits": 4, "seed": 42}
    pairs_eo = pairs.copy()
    pairs_eo[0::2] = np.roll(pairs[0::2], 1)
    matrices = {
        "EC_baseline": _matrix("EC_baseline", scores, pairs),
        "EO_baseline": _matrix("EO_baseline", scores, pairs_eo),
    }
    whole_flips = stats.draw_matched_flips([m[0] for m in matrices.values()], n_shuffles=10)
    slices = [
        ({"unit_name": "rel_beta"}, "unit_name == 'rel_beta'", config["scopes"]),
        ({"unit_name": "missing"}, "unit_name == 'missing'", config["scopes"]),
        ({"unit_name": "single_scope"}, "unit_name == 'rel_beta'", ["EC_baseline"]),
    ]
    summary = asum.summarize_slices(matrices, slices, group_id="g1", config=config, flip_cache={})
    assert [row["unit_name"] for row in summary] == ["rel_beta", "single_scope"]
    assert summary[1]["best_scope"] == "EC_baseline"
    sliced = {s: (matrices[s][0].isel(analysis=[0]), matrices[s][1].iloc[[0]]) for s in matrices}
    ref = stats.summarize_chance(
        sliced, required_scopes=config["scopes"], matched_flips=whole_flips, **config["chance"]
    )
    assert np.isclose(summary[0]["highest_auc"], ref["highest_auc"])
    assert np.isclose(summary[0]["chance_p95"], ref["chance_p95"])

    seen, orig_auc = [], asum.ranked_auc
    monkeypatch.setattr(
        asum, "ranked_auc", lambda s, y: (seen.append(set(s[np.isfinite(s)])), orig_auc(s, y))[1]
    )
    split_half = asum.compute_split_half_spearman_rho(matrices, config=config)
    assert set(split_half) == {"n_splits", "rho_median", "rho_p05", "rho_p95"}
    assert not any((seen[i] | seen[i + 2]) & (seen[i + 1] | seen[i + 3]) for i in range(0, 16, 4))


@pytest.mark.unit
def test_sfs10_pick_rates(tmp_path):
    run_dir = tmp_path / "decoding_base/c1_matched/descriptors_cfg-001"
    (run_dir / "runs").mkdir(parents=True)
    (run_dir / "_SUCCESS").write_text("")
    (run_dir / "config_used.yaml").write_text("representation: recording\n")
    (run_dir / "runs/sweep_runs.json").write_text("[]")
    names = ["band_rel_beta_ch-T6", "complexity_lziv_complexity_ch-F7", "band_abs_beta_ch-T6"]
    meta_js = [
        json.dumps({"selected_features": m, "feature_names": names}) for m in ([1, 1, 0], [1, 0, 1])
    ]
    pd.DataFrame({"fit": "f1", "Model": "logreg", "Fold": [0, 1], "metadata": meta_js}).to_parquet(
        run_dir / "folds.parquet"
    )
    fits_df = _meta(
        "EC_baseline",
        fit=["base__matched__c1__descriptors_cfg-001__f1"],
        model="logreg",
        representation="recording",
        analysis_mode="flat",
        selection_mode="sfs",
        status="success",
    )
    group = {"group_id": "g1", "cohort": "c1", "target": "t1"}
    cfg = {"variants": {"base": "decoding_base"}, "scopes": ["EC_baseline"]}
    picked, n_folds = load_sfs10_fold_selections(fits_df, tmp_path, group=group, config=cfg)
    feat_df, elec_df = asum.summarize_sfs10_selections(picked, n_folds, group_id=group["group_id"])
    feat_got = dict(zip(feat_df["unit_name"], feat_df["fold_presence_pct"], strict=True))
    elec_got = dict(zip(elec_df["unit_name"], elec_df["fold_presence_pct"], strict=True))
    assert feat_got == {"abs_beta": 50.0, "lziv_complexity": 50.0, "rel_beta": 100.0}
    assert elec_got == {"F7": 50.0, "T6": 100.0}


@pytest.mark.unit
def test_build_panel_tables():
    codes, sfs = ["f_c", "f_e1", "f_e2", "f_dec"], ["rel", "fit_quality", "entropy", "ratio"]
    uc = "group_id cohort target scope analysis_mode unit_name highest_auc above_chance".split()
    fc, sc = ["group_id", "unit_name", "fold_presence_pct"], ["cohort", "target", "above_chance"]
    rows = [
        (g, c, "t1", "best", "descriptor", u, a, u == "f_c")
        for g, c, xs in (("all", "c1", (0.8, 0.6, 0.7, 0.5)), ("other", "c2", (0.7, 0.5, 0.6, 0.8)))
        for u, a in zip(codes, xs, strict=True)
    ]
    s = ("all", "c1", "t1", "best", "sensor")
    rows += [(*s, "Fp1", 0.61, True), (*s, "T6", 0.74, True)]
    ff = [("all", "f_e2", 60), ("all", "f_e1", 40), ("all", "f_dec", 10), ("other", "f_dec", 99)]
    ef, sf = [("all", "Fp1", 80), ("all", "T6", 20)], [("c1", "t1", True), ("c2", "t1", False)]
    by_sc = [("all", "c1", "t1", "EC_baseline", "sensor", "Fp1", 0.65, True)]
    tbls = {
        "unit_cross_scope_chance": pd.DataFrame(rows, columns=uc),
        "unit_by_scope_chance": pd.DataFrame(by_sc, columns=uc),
        "sfs10_feature_freq": pd.DataFrame(ff, columns=fc),
        "sfs10_electrode_freq": pd.DataFrame(ef, columns=fc),
        "flat_sfs10_chance": pd.DataFrame(sf, columns=sc),
    }
    cat = pd.DataFrame({"code_name": codes, "plain_name": codes, "subfamily_code": sfs})
    cfg = {"consistent_cohorts": ["c1", "c2"], "extra_pick_group": "all", "extra_pick_count": 2}
    out = asum.build_panel_tables(tbls, catalog=cat, config={"feature_panel": cfg})
    fp = out["feature_panel_summary"].query("group_id == 'all'").sort_values("row_order")
    assert fp["unit_name"].tolist() == ["f_c", "f_e1", "f_e2"]
    assert fp["is_consistent"].tolist() == [True, False, False]
    assert fp["subfamily_code"].tolist() == ["rel", "fit_quality", "entropy"]
    rho = out["descriptor_spearman_rho"].set_index(["group_1", "group_2"])["spearman_rho"]
    assert np.isclose(rho.loc[("all", "all")], 1.0) and np.isclose(rho.loc[("all", "other")], -0.2)
    el = out["electrode_panel_summary"].set_index(["scope", "unit_name"])
    b = el.loc["best"]
    assert b.loc["T6", "is_highest_auc"] and not b.loc["Fp1", "is_highest_auc"]
    assert b.loc["Fp1", "is_highest_pick"] and not b.loc["T6", "is_highest_pick"]
    assert el.loc[("EC_baseline", "Fp1"), "is_highest_auc"]
