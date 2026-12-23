"""Unit test for cloud panel pandas query selection and rendering."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from eeg_adhd_epilepsy.utils.yaml import load_yaml_config
from eeg_adhd_epilepsy.viz.cloud_panel import draw_cloud_panel, select_cloud_rows
from eeg_adhd_epilepsy.viz.decoding_style import pub_style

matplotlib.use("Agg")


@pytest.mark.unit
def test_cloud_panel_query_selection_and_render(request):
    cfg = load_yaml_config(
        request.config.rootpath / "configs/reports/medication_checks_figure.yaml"
    )
    pcfg = next(p for p in cfg["panels"] if p["type"] == "cloud")
    base = {"target": "med_adhd_vs_ctrl", "kind": "descriptors", "guessing_position": "above"}
    summaries = pd.DataFrame(
        [
            base | {"cohort": "mph_01_all_subjects_total", "n_children": 60, "child_auc": 0.72},
            base | {"cohort": "mph_01_all_subjects_total", "n_children": 8, "child_auc": 0.70},
            base | {"cohort": "pooled_01_all_subjects_total", "n_children": 120, "child_auc": 0.65},
        ]
    )
    kept, n_drop = select_cloud_rows(summaries, query=pcfg["query"])
    assert (len(kept), n_drop) == (1, 0) and kept["n_children"].tolist() == [60]

    peak = base | {"cohort": "mph_01_all_subjects_total", "matched": True, "scope": "EC_baseline"}
    chance = pd.DataFrame(
        [peak | {"search_variant": "all", "n_children_best": 60, "highest_auc": 0.72}]
    )
    with pub_style():
        fig, ax = plt.subplots()
        draw_cloud_panel(ax, pcfg, summaries, chance, peaks_cfg=[cfg["panels"][0]])
        assert len(ax.collections) == 2
        plt.close(fig)
