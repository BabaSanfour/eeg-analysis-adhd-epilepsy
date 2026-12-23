"""Unit test for decoding sweep extraction."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from eeg_adhd_epilepsy.analysis.decoding_extract import extract_decoding_runs


@pytest.mark.unit
def test_extract_averages_windows_and_keeps_pair_or_child(tmp_path: Path) -> None:
    cfg = tmp_path / "extract.yaml"
    cfg.write_text("variants:\n  base: decoding_base\nkinds:\n  - descriptors\n")
    keys = "fit scope target analysis_mode unit_name selection_mode reduction_mode model status"
    vals = ("f1", "EC", "adhd", "flat", "all", "baseline", "all_dimensions", "logreg", "success")
    rec = json.dumps([dict(zip(keys.split(), vals, strict=True))])
    specs = [
        ("g1_matched/descriptors_cfg-1", "Group_id", "match_pair", "p1", (0.6, 0.8)),
        ("g1/descriptors_cfg-2", "group_id", "Group", "other", (0.5, 0.7)),
    ]
    for folder, id_col, pair_col, pair_val, (p_a, p_b) in specs:
        run_dir = tmp_path / "res" / "decoding_base" / folder
        (run_dir / "runs").mkdir(parents=True)
        (run_dir / "runs" / "sweep_runs.json").write_text(rec)
        (run_dir / "config_used.yaml").write_text("representation: epoch\n")
        cols = f"fit Model {id_col} {pair_col} inference_unit y_true y_proba_0 y_proba_1".split()
        rows = [
            ["f1", "logreg", "c1", pair_val, "c1_1", 1, 1.0 - p_a, p_a],
            ["f1", "logreg", "c1", pair_val, "c1_1", 1, 1.0 - p_b, p_b],
            ["f1", "logreg", "c2", pair_val, "c2_0", 0, 0.8, 0.2],
        ]
        pd.DataFrame(rows, columns=cols).to_parquet(run_dir / "predictions.parquet", index=False)
        (run_dir / "_SUCCESS").write_text("")

    extract_decoding_runs(cfg, tmp_path / "res", tmp_path / "out")
    mat = pd.read_parquet(tmp_path / "out/predictions/g1__adhd__matched__EC__descriptors.parquet")
    unm = pd.read_parquet(tmp_path / "out/predictions/g1__adhd__unmatched__EC__descriptors.parquet")
    assert set(mat["Group"]) == {"p1"}
    assert mat.loc[mat["Group_id"] == "c1", "y_proba_1"].iat[0] == pytest.approx(0.7)
    assert list(unm["Group"]) == list(unm["Group_id"])
    assert unm.loc[unm["Group_id"] == "c1", "y_proba_1"].iat[0] == pytest.approx(0.6)
