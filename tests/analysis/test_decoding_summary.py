"""Unit tests for public child-level decoding summary and figure-input contracts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL
from eeg_adhd_epilepsy.analysis.decoding_figure_inputs import build_decoding_figure_inputs
from eeg_adhd_epilepsy.analysis.decoding_summary import (
    chance_band_for_highest_auc,
    drop_incomplete_pairs,
    five_part_fair_score,
    guessing_bounds_auc,
    highest_score_over_analyses,
    summarize_score_matrix,
)
from eeg_adhd_epilepsy.io.decoding_tables import write_figure_numbers, write_score_matrix
from eeg_adhd_epilepsy.reports.decoding_figure import main as figure_cli_main


@pytest.mark.unit
def test_per_analysis_whole_pair_mask_and_best_row_counts(tmp_path):
    # p1, p3, p5 complete pairs; p2 singleton pos; p4 two negs only.
    labels = np.array([1, 0, 1, 1, 0, 0, 0, 1, 0], dtype=np.int8)
    pair_ids = np.array(["p1", "p1", "p2", "p3", "p3", "p4", "p4", "p5", "p5"])
    # Row 0: p1, p3, p5 intact (6 children). Row 1: p3 has one NaN -> both masked in row 1 only (4).
    arr = np.array(
        [
            [0.6, 0.5, 0.8, 0.4, 0.7, 0.3, 0.4, 0.5, 0.6],
            [0.9, 0.1, 0.5, 0.2, np.nan, 0.1, 0.2, 0.8, 0.2],
        ],
        dtype=float,
    )
    scores = xr.DataArray(
        arr,
        dims=("analysis", "child"),
        coords={"y": ("child", labels), MATCH_PAIR_COL: ("child", pair_ids)},
    )

    masked = drop_incomplete_pairs(scores)
    assert masked.shape == (2, 6)
    assert masked.coords[MATCH_PAIR_COL].values.tolist() == ["p1", "p1", "p3", "p3", "p5", "p5"]
    assert np.all(np.isfinite(masked.values[0]))
    assert np.all(np.isnan(masked.values[1, 2:4]))
    assert np.all(np.isfinite(masked.values[1, [0, 1, 4, 5]]))

    base = {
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
    meta = pd.DataFrame(
        [
            {**base, "analysis_mode": "flat", "unit_name": "all", "coverage_frac": 1.0},
            {**base, "analysis_mode": "sensor", "unit_name": "Fz", "coverage_frac": 0.90},
        ]
    )
    npz_p, meta_p = write_score_matrix(
        scores, meta, tmp_path / "m.npz", tmp_path / "m_meta.parquet"
    )
    summary = summarize_score_matrix(
        {
            "npz_path": npz_p,
            "meta_path": meta_p,
            "n_shuffles": 50,
            "n_repeats": 5,
            "n_bootstrap": 5,
            "n_parts": 2,
            "seed": 0,
        }
    )
    assert summary["highest_auc"] == pytest.approx(1.0)
    assert (summary["n_pos_best"], summary["n_neg_best"], summary["n_children_best"]) == (2, 2, 4)


@pytest.mark.unit
def test_chance_band_p_value_and_above_band_equivalence():
    rng = np.random.default_rng(12)
    n_pairs = 25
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

    arr_null = np.tile(np.repeat(np.linspace(0.0, 1.0, n_pairs), 2), (3, 1)) + rng.normal(
        0.0, 0.05, size=(3, 2 * n_pairs)
    )
    res_null = chance_band_for_highest_auc(
        xr.DataArray(arr_null, dims=("analysis", "child"), coords=coords), n_shuffles=1000, seed=9
    )
    k_null = int(np.sum(res_null["null_highest"] >= res_null["highest_auc"]))
    assert res_null["p_value"] == pytest.approx((k_null + 1) / 1001.0)
    assert res_null["above_chance"] is False and res_null["p_value"] > 0.05


@pytest.mark.unit
def test_highest_score_respects_eighty_percent_coverage():
    base = {
        "cohort": "c1",
        "target": "t1",
        "matched": True,
        "scope": "EC_baseline",
        "kind": "descriptors",
        "variant": "base",
        "representation": "epoch",
        "selection_mode": "baseline",
        "reduction_mode": "all_dimensions",
        "model": "logreg",
    }
    summary = pd.DataFrame(
        [
            {
                **base,
                "n_children": 79,
                "n_pos": 40,
                "n_neg": 39,
                "child_auc": 0.99,
                "analysis_mode": "flat",
                "unit_name": "all",
            },
            {
                **base,
                "n_children": 80,
                "n_pos": 40,
                "n_neg": 40,
                "child_auc": 0.72,
                "analysis_mode": "sensor",
                "unit_name": "Fz",
            },
            {
                **base,
                "n_children": 100,
                "n_pos": 50,
                "n_neg": 50,
                "child_auc": 0.65,
                "analysis_mode": "subfamily",
                "unit_name": "aperiodic",
            },
            {
                **base,
                "n_children": 100,
                "n_pos": 50,
                "n_neg": 50,
                "child_auc": np.nan,
                "analysis_mode": "descriptor",
                "unit_name": "alpha",
            },
        ]
    )
    res = highest_score_over_analyses(
        summary, cohort="c1", target="t1", matched=True, scope="EC_baseline", kind="descriptors"
    )
    assert res is not None
    assert (res["n_total"], res["n_kept"], res["n_children_best"]) == (4, 2, 80)
    assert res["highest_auc"] == pytest.approx(0.72)


@pytest.mark.unit
def test_guessing_curve_formula_exact():
    n_vals = np.array([20.0, 100.0, 500.0])
    lo, hi = guessing_bounds_auc(n_vals)
    for idx, n in enumerate(n_vals):
        half = 1.96 * math.sqrt((n + 1.0) / (3.0 * n * n))
        assert lo[idx] == pytest.approx(0.5 - half) and hi[idx] == pytest.approx(0.5 + half)


@pytest.mark.unit
def test_five_part_fair_score_and_identifier_guard(tmp_path):
    rng = np.random.default_rng(42)
    n_pairs = 20
    labels = np.tile([0, 1], n_pairs).astype(np.int8)
    arr = rng.normal(0.0, 1.0, size=(4, 2 * n_pairs))
    arr[1] = labels * 2.0 + rng.normal(0.0, 0.5, size=2 * n_pairs)
    coords = {"y": ("child", labels), MATCH_PAIR_COL: ("child", np.repeat(np.arange(n_pairs), 2))}
    fair = five_part_fair_score(
        xr.DataArray(arr, dims=("analysis", "child"), coords=coords),
        n_parts=5,
        n_repeats=20,
        n_bootstrap=20,
        seed=3,
    )
    assert 0.5 < fair["fair_auc"] <= 1.0 and fair["fair_ci95_low"] <= fair["fair_ci95_high"]

    with pytest.raises(ValueError, match="Identifier columns"):
        write_figure_numbers(
            pd.DataFrame([{"panel": "a", "participant_id": "sub-0001"}]), tmp_path / "out.csv"
        )


def _make_synthetic_decoding_outputs(tmp_path: Path) -> tuple[Path, Path, Path, list[str]]:
    rng, n_pairs = np.random.default_rng(7), 12
    cids, adhd = [f"c{i:02d}" for i in range(2 * n_pairs)], [i % 2 for i in range(2 * n_pairs)]
    participants_tsv = tmp_path / "participants.tsv"
    pd.DataFrame(
        {
            "participant_id": [f"sub-{i + 1:04d}" for i in range(2 * n_pairs)],
            "patient_group_id": cids,
            "adhd": adhd,
            "epilepsy": [1 if i % 3 else 0 for i in range(2 * n_pairs)],
            "asm_resistant": [1 if i % 6 == 0 else 0 for i in range(2 * n_pairs)],
            "autism": [1 if i % 4 == 0 else 0 for i in range(2 * n_pairs)],
            "sex": ["F" if i % 2 == 0 else "M" for i in range(2 * n_pairs)],
            "age_group": [["5-8", "9-12", "13-18"][i % 3] for i in range(2 * n_pairs)],
            "psychostimulant": adhd,
            "psychostimulant_category": ["Methylphenidate" if a else "" for a in adhd],
        }
    ).to_csv(participants_tsv, sep="\t", index=False)

    fits_rows, pred_rows = [], []
    base = {
        "status": "success",
        "cohort": "c_01_all_subjects",
        "target": "t_demo",
        "scope": "EC_baseline",
        "variant": "base",
        "representation": "recording",
        "subfamily": "aperiodic",
        "selection_mode": "baseline",
        "reduction_mode": "all_dimensions",
        "model": "logreg",
    }
    for matched, kind, mode, unit in (
        (True, "descriptors", "sensor", "Fz"),
        (False, "descriptors", "sensor", "Fz"),
        (False, "metadata", "flat", "all"),
    ):
        fit_id = f"f_{int(matched)}_{kind}"
        fits_rows.append(
            {
                **base,
                "fit": fit_id,
                "matched": matched,
                "kind": kind,
                "analysis_mode": mode,
                "unit_name": unit,
            }
        )
        for idx, (cid, y_val) in enumerate(zip(cids, adhd, strict=True)):
            p1 = float(np.clip(0.25 + 0.5 * y_val + rng.normal(0.0, 0.1), 0.01, 0.99))
            pred_rows.append(
                {
                    "fit": fit_id,
                    "Model": "logreg",
                    "SampleID": f"{cid}_0",
                    "Group": f"pair_{idx // 2}" if matched else cid,
                    "Group_id": cid,
                    "y_true": y_val,
                    "y_proba_0": 1.0 - p1,
                    "y_proba_1": p1,
                }
            )
    fits_p, preds_p = tmp_path / "fits.parquet", tmp_path / "predictions.parquet"
    pd.DataFrame(fits_rows).to_parquet(fits_p, index=False)
    pd.DataFrame(pred_rows).to_parquet(preds_p, index=False)
    return fits_p, preds_p, participants_tsv, cids


def _write_demo_figure_config(written: dict[str, Path], tmp_path: Path) -> Path:
    row = {
        "label": "All children",
        "cohort": "c_01_all_subjects",
        "target": "t_demo",
        "color": "all",
        "group_key": "all",
    }
    cfg = {
        "paths": {k: str(v) for k, v in written.items()},
        "figure": {"width_mm": 183.0, "height_mm": 160.0},
        "outputs": {"output_dir": str(tmp_path / "out"), "figure_stem": "demo"},
        "panels": [
            {
                "id": "a",
                "type": "cohort",
                "title": "a   Cohort",
                "box": [0.03, 0.46, 0.96, 0.65],
                "min_bar_count": 1,
                "sets": [
                    {"key": "adhd", "label": "ADHD", "color": "adhd"},
                    {"key": "non_adhd", "label": "Non-ADHD", "color": "non_adhd"},
                    {"key": "epilepsy", "label": "Epilepsy", "color": "comorbidity"},
                ],
            },
            {
                "id": "b",
                "type": "workflow",
                "title": "b   Analysis",
                "box": [0.50, 0.98, 0.96, 0.65],
            },
            {
                "id": "c",
                "type": "score",
                "title": "c   Scores",
                "box": [0.14, 0.98, 0.58, 0.34],
                "title_left": 0.03,
                "scopes": [["EC_baseline", "Eyes closed"]],
                "rows": [row],
            },
            {
                "id": "d",
                "type": "histograms",
                "title": "d   Scores",
                "box": [0.08, 0.55, 0.25, 0.06],
                "title_left": 0.03,
                "groups": [row],
            },
            {
                "id": "e",
                "type": "cloud",
                "title": "e   Cloud",
                "box": [0.64, 0.98, 0.25, 0.06],
                "target": "t_demo",
                "peaks_from_panel": "c",
                "cohort_groups": {
                    "01_all_subjects": {"key": "all", "label": "All children", "color": "all"}
                },
            },
        ],
    }
    cfg_path = tmp_path / "fig.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


@pytest.mark.unit
def test_build_decoding_figure_inputs_and_cli_render(tmp_path):
    fits_p, preds_p, participants_tsv, cids = _make_synthetic_decoding_outputs(tmp_path)
    written = build_decoding_figure_inputs(
        fits_parquet=fits_p,
        predictions_parquet=preds_p,
        participants_tsv=participants_tsv,
        classical_config_yaml=Path("configs/analyses/decoding/classical.yaml").resolve(),
        output_dir=tmp_path / "derived",
        group_specs=[{"group_key": "all", "cohort": "c_01_all_subjects", "target": "t_demo"}],
        raw_total=30,
        analysed_ids=cids,
        cohort_ids=cids,
        n_window_features=646,
        n_recording_features=1336,
        n_shuffles=20,
        n_repeats=5,
        n_bootstrap=5,
        n_parts=2,
    )
    assert all(p.is_file() for p in written.values())
    cfg_path = _write_demo_figure_config(written, tmp_path)
    pdf_p, png_p, csv_p = figure_cli_main(["--config", str(cfg_path)])
    assert pdf_p.is_file() and png_p.is_file() and csv_p.is_file()
    assert set(pd.read_csv(csv_p)["panel"]) == {"a", "b", "c", "d", "e"}
