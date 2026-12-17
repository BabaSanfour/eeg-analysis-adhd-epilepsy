"""Unit tests for canonical 46-descriptor catalog and winning-analysis label parsing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from eeg_adhd_epilepsy.analysis.descriptor_catalog import (
    build_descriptor_catalog,
    load_descriptor_label_maps,
    parse_winning_analysis,
)

_DESCRIPTORS_YAML = Path(__file__).resolve().parents[2] / "configs" / "descriptors.yaml"


@pytest.mark.unit
def test_build_descriptor_catalog_matches_config_and_fits_contract(tmp_path):
    cat = build_descriptor_catalog(_DESCRIPTORS_YAML)
    assert len(cat) == 46
    assert cat["subfamily_code"].nunique() == 10
    assert cat["order"].tolist() == list(range(1, 47))
    rec_only = set(cat.loc[cat["level"] == "Recording", "code_name"])
    assert {"alpha_peak_freq", "alpha_peak_power", "agg_ratio_theta_beta"}.issubset(rec_only)
    win_only = set(cat.loc[cat["level"] == "Window", "code_name"])
    assert win_only == {"abs_delta", "abs_theta", "abs_alpha", "abs_beta", "abs_gamma"}

    reps_by_level = {
        "Both": ["epoch", "recording"],
        "Window": ["epoch"],
        "Recording": ["recording"],
    }
    fits = pd.DataFrame(
        [
            {"analysis_mode": "descriptor", "unit_name": r["code_name"], "representation": rep}
            for _, r in cat.iterrows()
            for rep in reps_by_level[r["level"]]
        ]
    )
    fits_p = tmp_path / "fits.parquet"
    fits.to_parquet(fits_p, index=False)
    verified = build_descriptor_catalog(_DESCRIPTORS_YAML, fits_parquet=fits_p)
    assert verified["level"].tolist() == cat["level"].tolist()

    incomplete_p = tmp_path / "bad_fits.parquet"
    fits.loc[fits["unit_name"] != cat.iloc[-1]["code_name"]].to_parquet(incomplete_p, index=False)
    with pytest.raises(ValueError, match="canonical 46 descriptors"):
        build_descriptor_catalog(_DESCRIPTORS_YAML, fits_parquet=incomplete_p)


@pytest.mark.unit
def test_parse_winning_analysis_all_kinds_and_overrides():
    desc_win, sub_map = load_descriptor_label_maps(
        descriptors_yaml=_DESCRIPTORS_YAML, for_winning_analysis=True
    )
    desc_cat, _ = load_descriptor_label_maps(
        descriptors_yaml=_DESCRIPTORS_YAML, for_winning_analysis=False
    )
    assert desc_win["zero_crossings"] == "Zero-crossing rate"
    assert desc_cat["zero_crossings"] == "Zero crossings"

    pca = parse_winning_analysis(
        "base_30hz|epoch|flat|all|baseline|pca_0.95|logreg",
        desc_win,
        sub_map,
        best_type="all_descriptors",
    )
    assert pca["winning_descriptors_kind"] == "All descriptors (all features, PCA 95%)"
    assert pca["winning_level_cleaning"] == "windows; all, 30 Hz"
    assert pca["winning_model"] == "logistic regression"

    sfs = parse_winning_analysis(
        "baserejected|recording|sensor|T4|sfs|all_dimensions|random_forest",
        desc_win,
        sub_map,
        best_type="automatic_selection",
    )
    assert sfs["winning_descriptors_kind"] == "Electrode T4 (one electrode, forward selection)"
    assert sfs["winning_model"] == "random forest"
