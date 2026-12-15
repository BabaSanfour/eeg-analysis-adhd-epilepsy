"""Unit tests for public child-level decoding summary contracts."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from sklearn.metrics import roc_auc_score

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL
from eeg_adhd_epilepsy.analysis.decoding_summary import (
    chance_band_for_highest_auc,
    drop_incomplete_pairs,
    five_part_fair_score,
    guessing_bounds_auc,
    highest_score_over_analyses,
)
from eeg_adhd_epilepsy.analysis.utils.ensemble import ranked_auc
from eeg_adhd_epilepsy.io.decoding_tables import write_figure_numbers
from eeg_adhd_epilepsy.reports.decoding import child_auc_from_predictions
from eeg_adhd_epilepsy.viz.decoding_style import guessing_bounds_auc as style_guessing_bounds_auc


@pytest.mark.unit
def test_whole_pairs_dropped_together():
    # Pair 1: complete (pos + neg). Pair 2: singleton pos. Pair 3: complete. Pair 4: two negs only.
    labels = np.array([1, 0, 1, 1, 0, 0, 0], dtype=np.int8)
    pair_ids = np.array(["p1", "p1", "p2", "p3", "p3", "p4", "p4"])
    arr = np.array(
        [
            [0.9, 0.1, 0.8, 0.7, 0.2, 0.3, 0.4],
            [0.6, 0.4, 0.5, 0.8, np.nan, 0.1, 0.2],
        ],
        dtype=float,
    )
    scores = xr.DataArray(
        arr,
        dims=("analysis", "child"),
        coords={"y": ("child", labels), MATCH_PAIR_COL: ("child", pair_ids)},
    )

    kept = drop_incomplete_pairs(scores)
    assert kept.shape == (2, 4)
    assert kept.coords[MATCH_PAIR_COL].values.tolist() == ["p1", "p1", "p3", "p3"]
    assert int(np.sum(kept.coords["y"].values == 1)) == 2
    assert int(np.sum(kept.coords["y"].values == 0)) == 2

    # With require_finite=True, NaN in pair p3 drops BOTH members of p3 together.
    kept_fin = drop_incomplete_pairs(scores.isel(analysis=1), require_finite=True)
    assert kept_fin.coords[MATCH_PAIR_COL].values.tolist() == ["p1", "p1"]
    assert kept_fin.values.tolist() == pytest.approx([0.6, 0.4])
    assert int(np.sum(kept_fin.coords["y"].values == 1)) == 1
    assert int(np.sum(kept_fin.coords["y"].values == 0)) == 1


@pytest.mark.unit
def test_chance_band_p_value_and_above_band_equivalence():
    rng = np.random.default_rng(12)
    n_pairs = 25
    labels = np.tile([0, 1], n_pairs).astype(np.int8)
    pair_ids = np.repeat(np.arange(n_pairs), 2)

    # Strong signal on row 0 -> strictly above 95th percentile and p <= 0.05.
    arr_sig = rng.normal(0.0, 1.0, size=(5, 2 * n_pairs))
    arr_sig[0] = labels * 2.5 + rng.normal(0.0, 0.4, size=2 * n_pairs)
    scores_sig = xr.DataArray(
        arr_sig,
        dims=("analysis", "child"),
        coords={"y": ("child", labels), MATCH_PAIR_COL: ("child", pair_ids)},
    )
    res_sig = chance_band_for_highest_auc(scores_sig, n_shuffles=1000, seed=7)
    k_sig = int(np.sum(res_sig["null_highest"] >= res_sig["highest_auc"]))
    assert res_sig["p_value"] == pytest.approx((k_sig + 1) / 1001.0)
    assert res_sig["above_chance"] is True
    assert res_sig["p_value"] <= 0.05

    # Symmetric scores within pairs (pair members share the same score -> AUC = 0.5) -> below band.
    arr_null = np.tile(np.repeat(np.linspace(0.0, 1.0, n_pairs), 2), (3, 1))
    arr_null += rng.normal(0.0, 0.05, size=arr_null.shape)
    scores_null = xr.DataArray(
        arr_null,
        dims=("analysis", "child"),
        coords={"y": ("child", labels), MATCH_PAIR_COL: ("child", pair_ids)},
    )
    res_null = chance_band_for_highest_auc(scores_null, n_shuffles=1000, seed=9)
    k_null = int(np.sum(res_null["null_highest"] >= res_null["highest_auc"]))
    assert res_null["p_value"] == pytest.approx((k_null + 1) / 1001.0)
    assert res_null["above_chance"] is False
    assert res_null["p_value"] > 0.05

    # ranked_auc matches sklearn exactly with ties and omitted NaNs.
    s_ties = np.array([0.2, 0.2, 0.5, np.nan, 0.8, 0.8], dtype=float)
    y_ties = np.array([0, 1, 0, 1, 0, 1], dtype=np.int8)
    ok = np.isfinite(s_ties)
    assert float(ranked_auc(s_ties, y_ties)) == pytest.approx(roc_auc_score(y_ties[ok], s_ties[ok]))


@pytest.mark.unit
def test_highest_score_respects_eighty_percent_coverage():
    summary = pd.DataFrame(
        [
            {
                "cohort": "c1",
                "target": "med_adhd_vs_ctrl",
                "matched": True,
                "scope": "EC_baseline",
                "kind": "descriptors",
                "n_children": 79,
                "n_pos": 40,
                "n_neg": 39,
                "child_auc": 0.99,
                "variant": "base",
                "representation": "epoch",
                "analysis_mode": "flat",
                "unit_name": "all",
                "selection_mode": "baseline",
                "reduction_mode": "all_dimensions",
                "model": "logreg",
            },
            {
                "cohort": "c1",
                "target": "med_adhd_vs_ctrl",
                "matched": True,
                "scope": "EC_baseline",
                "kind": "descriptors",
                "n_children": 80,
                "n_pos": 40,
                "n_neg": 40,
                "child_auc": 0.72,
                "variant": "base",
                "representation": "recording",
                "analysis_mode": "sensor",
                "unit_name": "Fz",
                "selection_mode": "baseline",
                "reduction_mode": "all_dimensions",
                "model": "random_forest",
            },
            {
                "cohort": "c1",
                "target": "med_adhd_vs_ctrl",
                "matched": True,
                "scope": "EC_baseline",
                "kind": "descriptors",
                "n_children": 100,
                "n_pos": 50,
                "n_neg": 50,
                "child_auc": 0.65,
                "variant": "base",
                "representation": "epoch",
                "analysis_mode": "subfamily",
                "unit_name": "aperiodic",
                "selection_mode": "baseline",
                "reduction_mode": "all_dimensions",
                "model": "logreg",
            },
            {
                "cohort": "c1",
                "target": "med_adhd_vs_ctrl",
                "matched": True,
                "scope": "EC_baseline",
                "kind": "descriptors",
                "n_children": 100,
                "n_pos": 50,
                "n_neg": 50,
                "child_auc": np.nan,
                "variant": "base",
                "representation": "epoch",
                "analysis_mode": "descriptor",
                "unit_name": "alpha",
                "selection_mode": "baseline",
                "reduction_mode": "all_dimensions",
                "model": "logreg",
            },
        ]
    )

    result = highest_score_over_analyses(
        summary,
        cohort="c1",
        target="med_adhd_vs_ctrl",
        matched=True,
        scope="EC_baseline",
        kind="descriptors",
        coverage_fraction=0.80,
    )
    assert result is not None
    assert result["n_total"] == 4
    assert result["n_kept"] == 2
    assert result["highest_auc"] == pytest.approx(0.72)
    assert result["n_children_best"] == 80


@pytest.mark.unit
def test_guessing_curve_formula_exact():
    n_vals = np.array([20.0, 100.0, 500.0])
    lo, hi = guessing_bounds_auc(n_vals)
    lo_s, hi_s = style_guessing_bounds_auc(n_vals)

    assert np.allclose(lo, lo_s)
    assert np.allclose(hi, hi_s)
    for idx, n in enumerate(n_vals):
        expected_half = 1.96 * math.sqrt((n + 1.0) / (3.0 * n * n))
        assert lo[idx] == pytest.approx(0.5 - expected_half)
        assert hi[idx] == pytest.approx(0.5 + expected_half)


@pytest.mark.unit
def test_five_part_fair_score_and_public_child_auc(tmp_path):
    rng = np.random.default_rng(42)
    n_pairs = 20
    labels = np.tile([0, 1], n_pairs).astype(np.int8)
    pair_ids = np.repeat(np.arange(n_pairs), 2)
    arr = rng.normal(0.0, 1.0, size=(4, 2 * n_pairs))
    arr[1] = labels * 2.0 + rng.normal(0.0, 0.5, size=2 * n_pairs)
    scores = xr.DataArray(
        arr,
        dims=("analysis", "child"),
        coords={"y": ("child", labels), MATCH_PAIR_COL: ("child", pair_ids)},
    )

    fair = five_part_fair_score(scores, n_parts=5, n_repeats=20, n_bootstrap=20, seed=3)
    assert 0.5 < fair["fair_auc"] <= 1.0
    assert fair["fair_ci95_low"] <= fair["fair_ci95_high"]

    preds = pd.DataFrame(
        {
            "Group": ["a", "a", "b", "b", "c", "c", "d", "d"],
            "y_true": [0, 0, 0, 0, 1, 1, 1, 1],
            "y_proba_0": [0.9, 0.7, 0.8, 0.6, 0.3, 0.1, 0.2, 0.0],
            "y_proba_1": [0.1, 0.3, 0.2, 0.4, 0.7, 0.9, 0.8, 1.0],
        }
    )
    auc, p_val = child_auc_from_predictions(preds)
    assert auc == pytest.approx(1.0)
    assert 0.0 < p_val <= 1.0

    with pytest.raises(ValueError, match="Identifier columns"):
        write_figure_numbers([{"panel": "a", "participant_id": "sub-0001"}], tmp_path / "out.csv")
