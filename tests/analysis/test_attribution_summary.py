"""Tests for split-half child disjointness, SFS-10 pick rates, and shared matched swaps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eeg_adhd_epilepsy.analysis import attribution_summary as asum
from eeg_adhd_epilepsy.analysis import decoding_summary as dsum
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/analyses/decoding/attribution.yaml"


def _make_matrix(scope: str, rows: list[tuple[str, float, np.ndarray]], pairs: np.ndarray):
    units, covs, arrays = zip(*rows, strict=True)
    meta = pd.DataFrame(
        {"unit_name": units, "coverage_frac": covs, "analysis_key": [f"base|{u}" for u in units]}
    )
    for col, val in (
        ("cohort", "c1"),
        ("target", "t1"),
        ("scope", scope),
        ("kind", "descriptors"),
        ("matched", True),
        ("variant", "base"),
        ("analysis_mode", "descriptor"),
    ):
        meta[col] = val
    coords = {
        "y": ("child", np.tile([0, 1], len(pairs) // 2).astype(np.int8)),
        "child_id": ("child", np.arange(len(pairs))),
        dsum.MATCH_PAIR_COL: ("child", pairs),
    }
    return xr.DataArray(np.vstack(arrays).astype(float), coords, ("analysis", "child")), meta


@pytest.mark.unit
def test_shared_swaps_and_split_half_disjointness(monkeypatch):
    pairs = np.repeat(np.arange(1, 9), 2)
    rng = np.random.default_rng(7)
    scores = [np.tile([b, 1.0 - b], 8) + rng.normal(0.0, 0.35, 16) for b in (0.2, 0.3, 0.4)]
    rows = [(u, 1.0, s) for u, s in zip(("rel_beta", "abs_beta", "kurtosis"), scores, strict=True)]
    rows.append(("low_cov", 0.5, scores[0]))
    config = load_yaml_config(_CONFIG_PATH)
    config["scopes"] = ["EC_baseline", "EO_baseline"]
    config["chance"]["n_shuffles"] = 20
    config["split_half"] = {"n_splits": 10, "seed": 42}
    matrices = {scope: _make_matrix(scope, rows, pairs) for scope in config["scopes"]}
    cleaned = [asum._clean_matched(*matrices[s], config["chance"])[0] for s in matrices]
    whole_flips = dsum.draw_matched_flips(cleaned, n_shuffles=20)
    rel_mask = {s: (matrices[s][1]["unit_name"] == "rel_beta").to_numpy() for s in matrices}
    low_mask = {s: (matrices[s][1]["unit_name"] == "low_cov").to_numpy() for s in matrices}
    tasks = [
        ({"unit_name": "rel_beta"}, rel_mask, config["scopes"]),
        ({"unit_name": "low_cov"}, low_mask, config["scopes"]),
        ({"unit_name": "single_scope"}, {"EC_baseline": rel_mask["EC_baseline"]}, ["EC_baseline"]),
    ]
    summary = asum.summarize_slices(matrices, tasks, group_id="g1", config=config, flip_cache={})
    assert [row["unit_name"] for row in summary] == ["rel_beta", "single_scope"]
    assert summary[1]["best_scope"] == "EC_baseline"
    sliced = {s: (matrices[s][0].isel(analysis=[0]), matrices[s][1].iloc[[0]]) for s in matrices}
    ref = dsum.summarize_chance(
        sliced, required_scopes=config["scopes"], matched_flips=whole_flips, **config["chance"]
    )
    assert np.isclose(summary[0]["highest_auc"], ref["highest_auc"])
    assert np.isclose(summary[0]["chance_p95"], ref["chance_p95"])

    pairs_eo = pairs.copy()
    pairs_eo[0::2] = np.roll(pairs[0::2], 1)
    seen: list[set[float]] = []
    orig_ranked_auc = dsum.ranked_auc

    def _spy(scores_arr, labels):
        seen.append(set(scores_arr[np.isfinite(scores_arr)]))
        return orig_ranked_auc(scores_arr, labels)

    monkeypatch.setattr(dsum, "ranked_auc", _spy)
    split_matrices = {
        "EC_baseline": _make_matrix("EC_baseline", rows[:3], pairs),
        "EO_baseline": _make_matrix("EO_baseline", rows[:3], pairs_eo),
    }
    split_half = asum.compute_split_half_spearman_rho(split_matrices, config=config)
    assert set(split_half) == {"n_splits", "rho_median", "rho_p05", "rho_p95"}
    assert not any((seen[i] | seen[i + 2]) & (seen[i + 1] | seen[i + 3]) for i in range(0, 40, 4))


@pytest.mark.unit
def test_sfs10_pick_rates(tmp_path):
    run_dir = tmp_path / "decoding_base/c1_matched/descriptors_cfg-001"
    (run_dir / "runs").mkdir(parents=True)
    (run_dir / "_SUCCESS").write_text("")
    (run_dir / "config_used.yaml").write_text("representation: recording\n")
    (run_dir / "runs/sweep_runs.json").write_text("[]")
    names = ["band_rel_beta_ch-T6", "complexity_lziv_complexity_ch-F7", "band_abs_beta_ch-T6"]
    fold_rows = []
    for idx, mask in enumerate(([1, 1, 0], [1, 0, 1])):
        meta_json = json.dumps({"selected_features": mask, "feature_names": names})
        fold_rows.append(
            {"fit": "artifacts/fits/f1", "Model": "logreg", "Fold": idx, "metadata": meta_json}
        )
    pd.DataFrame(fold_rows).to_parquet(run_dir / "folds.parquet")
    fit_id = "base__matched__c1__descriptors_cfg-001__artifacts/fits/f1"
    fits_df = pd.DataFrame([{"fit": fit_id, "model": "logreg", "cohort": "c1", "target": "t1"}])
    fits_df["scope"], fits_df["matched"], fits_df["kind"] = "EC_baseline", True, "descriptors"
    fits_df["representation"], fits_df["analysis_mode"] = "recording", "flat"
    fits_df["selection_mode"], fits_df["status"] = "sfs", "success"
    feature_df, electrode_df = asum.summarize_sfs10_selections(
        fits_df,
        tmp_path,
        group={"group_id": "g1", "cohort": "c1", "target": "t1"},
        config={"variants": {"base": "decoding_base"}, "scopes": ["EC_baseline"]},
    )
    feat_pcts = feature_df.set_index("unit_name")["fold_presence_pct"].to_dict()
    elec_pcts = electrode_df.set_index("unit_name")["fold_presence_pct"].to_dict()
    assert feat_pcts == {"abs_beta": 50.0, "lziv_complexity": 50.0, "rel_beta": 100.0}
    assert elec_pcts == {"F7": 50.0, "T6": 100.0}
