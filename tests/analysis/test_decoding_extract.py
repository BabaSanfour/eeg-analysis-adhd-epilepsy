"""Unit tests for decoding sweep extraction."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from eeg_adhd_epilepsy.analysis.decoding_extract import extract_decoding_runs

_M_COLS = "fit Model Group_id match_pair inference_unit y_true y_proba_0 y_proba_1".split()
_U_COLS = "fit Model group_id Group inference_unit y_true y_proba_0 y_proba_1".split()
_KEYS = "target analysis_mode unit_name selection_mode reduction_mode model status".split()
_VALS = ("adhd", "flat", "all", "baseline", "all_dimensions", "logreg", "success")
_BASE = dict(zip(_KEYS, _VALS, strict=True))
_CFG_TXT = "variants:\n  base: decoding_base\nkinds:\n  - descriptors\n"


def _sweep(
    run_dir: Path, recs: list[dict], rows: list[list], cols: list[str], mark: str | None, rep: str
) -> None:
    (run_dir / "runs").mkdir(parents=True)
    (run_dir / "runs" / "sweep_runs.json").write_text(json.dumps(recs), encoding="utf-8")
    (run_dir / "config_used.yaml").write_text(f"representation: {rep}\n", encoding="utf-8")
    pd.DataFrame(rows, columns=cols).to_parquet(run_dir / "predictions.parquet", index=False)
    if mark is not None:
        (run_dir / mark).write_text("", encoding="utf-8")


@pytest.mark.unit
def test_extract_matched_unmatched_eye_states_and_failed_fit(tmp_path: Path) -> None:
    (cfg := tmp_path / "e.yaml").write_text(_CFG_TXT, encoding="utf-8")
    res, out = tmp_path / "res", tmp_path / "out"
    base = res / "decoding_base"
    m_recs = [
        _BASE | {"fit": "f_ec", "scope": "EC_baseline"},
        _BASE | {"fit": "f_eo", "scope": "EO_baseline"},
        _BASE | {"fit": "f_bad", "scope": "EC_baseline", "status": "failed", "reason": "oom"},
    ]
    m_rows = [
        ["f_ec", "logreg", "c1", "p1", "c1_1", 1, 0.4, 0.6],
        ["f_ec", "logreg", "c1", "p1", "c1_1", 1, 0.2, 0.8],
        ["f_ec", "logreg", "c2", "p1", "c2_0", 0, 0.8, 0.2],
        ["f_eo", "logreg", "c1", "p1", "c1_1", 1, 0.1, 0.9],
        ["f_eo", "logreg", "c2", "p1", "c2_0", 0, 0.9, 0.1],
    ]
    _sweep(base / "coh_matched/descriptors_cfg-1", m_recs, m_rows, _M_COLS, "_PARTIAL", "epoch")
    u_rows = [
        ["f_u", "logreg", "c1", "other", "c1_1", 1, 0.5, 0.5],
        ["f_u", "logreg", "c1", "other", "c1_1", 1, 0.3, 0.7],
        ["f_u", "logreg", "c2", "other", "c2_0", 0, 0.7, 0.3],
    ]
    u_rec = _BASE | {"fit": "f_u", "scope": "EC_baseline"}
    _sweep(base / "coh/descriptors_cfg-2", [u_rec], u_rows, _U_COLS, "_SUCCESS", "recording")

    fits = pd.read_parquet(extract_decoding_runs(cfg, res, out))
    assert len(fits) == 4 and set(fits["representation"]) == {"epoch", "recording"}
    assert fits.loc[fits["status"] == "failed", "reason"].iat[0] == "oom"
    p = out / "predictions"
    ec_m = pd.read_parquet(p / "coh__adhd__matched__EC_baseline__descriptors.parquet")
    eo_m = pd.read_parquet(p / "coh__adhd__matched__EO_baseline__descriptors.parquet")
    ec_u = pd.read_parquet(p / "coh__adhd__unmatched__EC_baseline__descriptors.parquet")
    assert len(ec_m) == 2 and set(ec_m["Group"]) == {"p1"}
    assert ec_m.loc[ec_m["Group_id"] == "c1", "y_proba_1"].iat[0] == pytest.approx(0.7)
    assert eo_m.loc[eo_m["Group_id"] == "c1", "y_proba_1"].iat[0] == pytest.approx(0.9)
    assert list(ec_u["Group"]) == list(ec_u["Group_id"])
    assert ec_u.loc[ec_u["Group_id"] == "c1", "y_proba_1"].iat[0] == pytest.approx(0.6)


@pytest.mark.unit
def test_missing_end_marker_raises(tmp_path: Path) -> None:
    (cfg := tmp_path / "e.yaml").write_text(_CFG_TXT, encoding="utf-8")
    res = tmp_path / "res"
    u_rec = _BASE | {"fit": "f_u", "scope": "EC_baseline"}
    u_row = [["f_u", "logreg", "c1", "c1", "c1_1", 1, 0.4, 0.6]]
    _sweep(res / "decoding_base/coh/descriptors_cfg-1", [u_rec], u_row, _U_COLS, None, "recording")
    with pytest.raises(FileNotFoundError):
        extract_decoding_runs(cfg, res, tmp_path / "out")
